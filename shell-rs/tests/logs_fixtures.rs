//! Shared JSON fixture, shell contract, and ratatui TestBackend tests (ADR-385 Rules 4, 5, 7).

use std::fs;
use std::path::{Path, PathBuf};

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use serde::Deserialize;
use serde_json::Value;

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{render_logs_view, LogsUiIntent, LogsViewState};
use tldw_shell::protocol::{
    canonicalize_value, decode_control_frame, decode_control_frame_body, encode_control_frame,
    ControlErrorPayload, ControlMessage, LogsChangedEvent, LogsCommandRequest, LogsCommandResponse,
    LogsSnapshotRequest, LogsSnapshotResponse, CONTROL_PROTOCOL_VERSION,
    LOGS_PROTOCOL_SCHEMA_VERSION, MAX_LOGS_FILTER_TEXT_CHARS,
};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("logs")
}

#[derive(Debug, Deserialize)]
struct InvalidCommandsFixture {
    schema_version: u32,
    max_filter_text_chars: usize,
    cases: Vec<InvalidCommandCase>,
}

#[derive(Debug, Deserialize)]
struct InvalidCommandCase {
    name: String,
    payload: Value,
    expected_error: String,
}

#[test]
fn embedded_shell_contract_matches_protocol_and_resolves_palette() {
    let contract = ShellContract::load_embedded().expect("shell_contract.json must parse");
    assert_eq!(contract.schema_version, 1);
    assert_eq!(
        contract.protocol.control_protocol_version,
        CONTROL_PROTOCOL_VERSION
    );
    assert_eq!(
        contract.protocol.logs_protocol_schema_version,
        LOGS_PROTOCOL_SCHEMA_VERSION
    );
    assert_eq!(
        contract.protocol.max_logs_filter_text_chars,
        MAX_LOGS_FILTER_TEXT_CHARS
    );

    assert_eq!(contract.routes.destinations.len(), 17);
    let logs = contract
        .destination("logs")
        .expect("logs destination must exist");
    assert_eq!(logs.label, "Logs");
    assert_eq!(logs.primary_route, "logs");
    assert_eq!(logs.shortcut, "f3");

    assert_eq!(contract.keybindings.logs.level_filters.len(), 4);
    assert!(
        contract.keybindings.logs.level_filters[0].levels.is_empty(),
        "'all' level filter represents all levels via empty vec"
    );

    let palette = contract
        .resolved_palette()
        .expect("all semantic_colors must parse into Color::Rgb");
    // Sanity check opaque RGB values exist.
    assert_ne!(palette.background, palette.text_primary);
    assert_ne!(palette.surface, palette.focus_bg);
}

#[test]
fn all_committed_logs_protocol_fixtures_decode_and_round_trip() {
    let dir = fixtures_dir();
    assert!(dir.is_dir(), "Missing fixture dir {}", dir.display());

    let mut json_files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read_dir fixtures")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    json_files.sort();
    assert_eq!(
        json_files.len(),
        28,
        "Expected all 28 committed Logs protocol fixtures"
    );

    for path in json_files {
        let filename = path.file_name().unwrap().to_string_lossy().to_string();
        let raw_text = fs::read_to_string(&path).expect("read fixture file");
        let parsed_val: Value = serde_json::from_str(&raw_text).expect("parse fixture JSON");

        if filename == "logs_invalid_commands.json" {
            let invalid: InvalidCommandsFixture =
                serde_json::from_value(parsed_val).expect("parse invalid commands fixture");
            assert_eq!(invalid.schema_version, LOGS_PROTOCOL_SCHEMA_VERSION);
            assert_eq!(invalid.max_filter_text_chars, MAX_LOGS_FILTER_TEXT_CHARS);
            assert!(invalid.cases.len() >= 6);
            for case in invalid.cases {
                let err = LogsCommandRequest::from_payload(&case.payload).expect_err(&format!(
                    "expected invalid command case '{}' to be rejected",
                    case.name
                ));
                assert_eq!(
                    err.code, case.expected_error,
                    "wrong error code for invalid command case '{}'",
                    case.name
                );
            }
            continue;
        }

        // Canonical compact JSON bytes must match Python's encode_control_frame payload.
        let canonical_val = canonicalize_value(&parsed_val);
        let compact_bytes = serde_json::to_vec(&canonical_val).expect("compact JSON");

        let decoded: ControlMessage = decode_control_frame_body(&compact_bytes)
            .unwrap_or_else(|err| panic!("decode {filename}: {err}"));
        assert_eq!(decoded.version, CONTROL_PROTOCOL_VERSION);

        let reencoded_frame =
            encode_control_frame(&decoded).unwrap_or_else(|err| panic!("encode {filename}: {err}"));
        let declared_len = u32::from_be_bytes([
            reencoded_frame[0],
            reencoded_frame[1],
            reencoded_frame[2],
            reencoded_frame[3],
        ]) as usize;
        assert_eq!(declared_len, reencoded_frame.len() - 4);
        assert_eq!(&reencoded_frame[4..], compact_bytes.as_slice());

        let round_tripped = decode_control_frame(&reencoded_frame).expect("decode full frame");
        assert_eq!(round_tripped, decoded);

        if decoded.message_type.ends_with(".request") {
            assert!(
                decoded.deadline_ms.is_some_and(|d| d > 0),
                "request fixture {filename} must carry positive deadline_ms"
            );
        } else {
            assert!(
                decoded.deadline_ms.is_none(),
                "non-request fixture {filename} must have deadline_ms = null"
            );
        }

        // Verify strongly-typed Rust model round-trips to the exact ControlMessage.
        match decoded.message_type.as_str() {
            "logs.snapshot.request" => {
                let typed = LogsSnapshotRequest::from_control_message(&decoded)
                    .unwrap_or_else(|err| panic!("typed decode {filename}: {err}"));
                let back = typed
                    .to_control_message(decoded.request_id.clone(), decoded.deadline_ms)
                    .expect("typed encode");
                assert_eq!(back, decoded);
            }
            "logs.snapshot.response" => {
                let typed = LogsSnapshotResponse::from_control_message(&decoded)
                    .unwrap_or_else(|err| panic!("typed decode {filename}: {err}"));
                let back = typed
                    .to_control_message(decoded.request_id.clone(), decoded.deadline_ms)
                    .expect("typed encode");
                assert_eq!(back, decoded);
            }
            "logs.command.request" => {
                let typed = LogsCommandRequest::from_control_message(&decoded)
                    .unwrap_or_else(|err| panic!("typed decode {filename}: {err}"));
                let back = typed
                    .to_control_message(decoded.request_id.clone(), decoded.deadline_ms)
                    .expect("typed encode");
                assert_eq!(back, decoded);
            }
            "logs.command.response" => {
                let typed = LogsCommandResponse::from_control_message(&decoded)
                    .unwrap_or_else(|err| panic!("typed decode {filename}: {err}"));
                let back = typed
                    .to_control_message(decoded.request_id.clone(), decoded.deadline_ms)
                    .expect("typed encode");
                assert_eq!(back, decoded);
            }
            "logs.changed" => {
                let typed = LogsChangedEvent::from_control_message(&decoded)
                    .unwrap_or_else(|err| panic!("typed decode {filename}: {err}"));
                let back = typed
                    .to_control_message(decoded.request_id.clone(), decoded.deadline_ms)
                    .expect("typed encode");
                assert_eq!(back, decoded);
            }
            "control.error" => {
                let err_payload: ControlErrorPayload =
                    serde_json::from_value(decoded.payload.clone())
                        .expect("decode control.error payload");
                assert_eq!(err_payload.code, "invalid_logs_action");
            }
            other => panic!("Unexpected message_type {other:?} in fixture {filename}"),
        }
    }
}

#[test]
fn non_ascii_filter_length_counts_unicode_scalar_values() {
    let ok = "é".repeat(MAX_LOGS_FILTER_TEXT_CHARS);
    assert_eq!(ok.len(), MAX_LOGS_FILTER_TEXT_CHARS * 2);
    let req = LogsCommandRequest::set_filter(ok, None);
    assert!(req.validate().is_ok());

    let too_long = "é".repeat(MAX_LOGS_FILTER_TEXT_CHARS + 1);
    let bad = LogsCommandRequest::set_filter(too_long, None);
    assert_eq!(bad.validate().unwrap_err().code, "invalid_logs_filter_text");
}

#[test]
fn logs_view_renders_populated_fixture_and_handles_generated_keybindings() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");

    let raw = fs::read_to_string(fixtures_dir().join("logs_snapshot_response_populated.json"))
        .expect("read populated fixture");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("parse envelope");
    let snap = LogsSnapshotResponse::from_control_message(&msg).expect("snapshot");

    let mut state = LogsViewState::new();
    state.apply_snapshot(snap);

    // Render into an in-memory TestBackend and verify visible content.
    let backend = TestBackend::new(110, 20);
    let mut terminal = Terminal::new(backend).expect("terminal");
    terminal
        .draw(|frame| render_logs_view(&state, &contract, &palette, frame))
        .expect("draw");

    let buffer = terminal.backend().buffer().clone();
    let rendered_text: String = (0..buffer.area.height)
        .map(|y| {
            (0..buffer.area.width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");

    assert!(rendered_text.contains("Logs"), "missing header title");
    assert!(
        rendered_text.contains("1 error in buffer"),
        "missing error badge"
    );
    assert!(
        rendered_text.contains("09:00:03 app.tts ERROR voice failed"),
        "missing rendered log line"
    );
    assert!(
        rendered_text.contains("Showing 3 of 4 lines"),
        "missing status line"
    );

    // Keybinding '4' from shell_contract.json triggers set_level("error").
    let intent = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE),
        &contract,
    );
    assert_eq!(
        intent,
        LogsUiIntent::SendCommand(LogsCommandRequest::set_level("error", None))
    );

    // Keybinding 'p' triggers toggle_pause.
    let pause_intent = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
        &contract,
    );
    assert_eq!(
        pause_intent,
        LogsUiIntent::SendCommand(LogsCommandRequest::simple("toggle_pause"))
    );

    // Keybinding 'n' jumps to the error row (client-local cursor, no RPC).
    let next_err = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
    );
    assert_eq!(next_err, LogsUiIntent::None);
    assert_eq!(state.selected_error_pos, Some(0));
    assert_eq!(state.scroll_offset, 2);

    // '/' enters filter editing, typing emits set_filter(persist=false), Enter emits flush_filter.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
            &contract
        ),
        LogsUiIntent::None
    );
    assert!(state.filter_focused);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('v'), KeyModifiers::NONE),
            &contract
        ),
        LogsUiIntent::SendCommand(LogsCommandRequest::set_filter("v", Some(false)))
    );
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract),
        LogsUiIntent::SendCommand(LogsCommandRequest::simple("flush_filter"))
    );
    assert!(!state.filter_focused);

    // Global 'ctrl+q' from shell_contract.json quits cleanly.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
            &contract
        ),
        LogsUiIntent::Quit
    );
}
