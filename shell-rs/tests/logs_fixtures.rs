//! Shared JSON fixture, shell contract, and ratatui TestBackend tests (ADR-385 Rules 4, 5, 7).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use serde::Deserialize;
use serde_json::{json, Value};

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{
    encode_osc52_clipboard, render_logs_view, sanitize_display_line, LogsUiIntent, LogsViewState,
};
use tldw_shell::protocol::{
    canonicalize_value, decode_control_frame, decode_control_frame_body, encode_control_frame,
    ControlErrorPayload, ControlMessage, LogsChangedEvent, LogsCommandRequest, LogsCommandResponse,
    LogsCopyView, LogsRenderedLine, LogsSnapshotRequest, LogsSnapshotResponse,
    CONTROL_PROTOCOL_VERSION, LOGS_PROTOCOL_SCHEMA_VERSION, MAX_LOGS_FILTER_TEXT_CHARS,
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
                let err = match LogsCommandRequest::from_payload(&case.payload) {
                    Err(err) => err,
                    Ok(_) => panic!(
                        "expected invalid command case '{}' to be rejected",
                        case.name
                    ),
                };
                assert_eq!(
                    err.code, case.expected_error,
                    "wrong error code for invalid command case '{}'",
                    case.name
                );
            }
            continue;
        }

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
fn validation_matches_python_error_codes_and_unicode_bounds() {
    // Unknown field matches Python's unknown_payload_field.
    let err = LogsCommandRequest::from_payload(&json!({
        "action": "toggle_pause",
        "extra": 1
    }))
    .expect_err("unknown field must be rejected");
    assert_eq!(err.code, "unknown_payload_field");

    // Unicode code points (not UTF-8 bytes).
    let ok = "é".repeat(MAX_LOGS_FILTER_TEXT_CHARS);
    assert_eq!(ok.len(), MAX_LOGS_FILTER_TEXT_CHARS * 2);
    assert!(LogsCommandRequest::set_filter(ok, None).validate().is_ok());

    let too_long = "é".repeat(MAX_LOGS_FILTER_TEXT_CHARS + 1);
    assert_eq!(
        LogsCommandRequest::set_filter(too_long, None)
            .validate()
            .unwrap_err()
            .code,
        "invalid_logs_filter_text"
    );

    // Snapshot also rejects NUL in filter_text.
    let raw = fs::read_to_string(fixtures_dir().join("logs_snapshot_response_empty.json"))
        .expect("read empty fixture");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("envelope");
    let mut snap = LogsSnapshotResponse::from_control_message(&msg).expect("snapshot");
    snap.filter_text = "bad\0filter".to_string();
    assert_eq!(
        snap.validate().unwrap_err().code,
        "invalid_logs_filter_text"
    );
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

    let backend = TestBackend::new(110, 20);
    let mut terminal = Terminal::new(backend).expect("terminal");
    terminal
        .draw(|frame| render_logs_view(&mut state, &contract, &palette, frame))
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
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE),
            &contract,
        ),
        LogsUiIntent::SendCommand(LogsCommandRequest::set_level("error", None))
    );

    // Keybinding 'p' triggers toggle_pause.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
            &contract,
        ),
        LogsUiIntent::SendCommand(LogsCommandRequest::simple("toggle_pause"))
    );

    // Keybinding 'n' selects the error row.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
            &contract,
        ),
        LogsUiIntent::None
    );
    assert_eq!(state.selected_error_pos, Some(0));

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

    // Copy reply queues OSC 52 clipboard text and expires its notice after TTL.
    state.apply_command_response(LogsCommandResponse {
        action: "copy_visible".to_string(),
        accepted: true,
        revision: 2,
        snapshot: None,
        copy: Some(LogsCopyView {
            ok: true,
            text: "hello logs".to_string(),
            count: 1,
            notice: "Copied 1 log entry".to_string(),
        }),
        persisted: None,
        reason: None,
    });
    let clip = state
        .take_pending_clipboard()
        .expect("clipboard text queued");
    assert_eq!(clip, "hello logs");
    assert_eq!(
        encode_osc52_clipboard(&clip),
        "\x1b]52;c;aGVsbG8gbG9ncw==\x07"
    );
    state.expire_notice_if_needed(Instant::now() + Duration::from_secs(60));
    assert!(state.notice.is_none());

    // Global 'ctrl+q' and 'ctrl+c' quit cleanly.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
            &contract
        ),
        LogsUiIntent::Quit
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract
        ),
        LogsUiIntent::Quit
    );
}

#[test]
fn scrolling_has_no_dead_zone_and_strips_terminal_escape_sequences() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");

    let mut chip_counts = BTreeMap::new();
    chip_counts.insert("all".to_string(), 100);
    chip_counts.insert("info".to_string(), 100);
    chip_counts.insert("warning".to_string(), 0);
    chip_counts.insert("error".to_string(), 0);

    let rendered: Vec<LogsRenderedLine> = (0..100)
        .map(|i| {
            let display = if i == 99 {
                "09:00:99 app INFO safe \x1b]52;c;ZXZpbA==\x07\x1b[2Jtail".to_string()
            } else {
                format!("09:00:{i:02} app INFO row-{i:03}")
            };
            LogsRenderedLine {
                level: "INFO".to_string(),
                name: "tldw.app".to_string(),
                message: display.clone(),
                display,
            }
        })
        .collect();

    assert_eq!(
        sanitize_display_line("a\x1b]52;c;ZXZpbA==\x07\x1b[2Jb\tc\nd"),
        "ab cd"
    );

    let snap = LogsSnapshotResponse {
        schema_version: LOGS_PROTOCOL_SCHEMA_VERSION,
        revision: 1,
        seeded_through: 100,
        is_empty: false,
        rendered,
        rendered_count: 100,
        visible_total: 100,
        total_buffered: 100,
        max_records: 10_000,
        level_chip: "all".to_string(),
        filter_text: String::new(),
        chip_counts,
        paused: false,
        pending_while_paused: 0,
        status_line: "Showing 100 of 100 lines".to_string(),
        error_count: 0,
        header_status: "ready".to_string(),
        header_label: "Listening".to_string(),
        error_row_indices: vec![],
    };

    let mut state = LogsViewState::new();
    state.apply_snapshot(snap);

    // Height 30 => shared nav 1 + header 3 + filter 3 + status 1 + footer 1 = 9 => viewport block 21 => inner 19 rows.
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).expect("terminal");
    terminal
        .draw(|frame| render_logs_view(&mut state, &contract, &palette, frame))
        .expect("draw");

    assert_eq!(state.viewport_height, 19);
    assert_eq!(state.scroll_offset, 81);
    assert!(state.follow_tail);

    // Verify ESC/OSC/CSI sequences were stripped from rendered output.
    let buf_text: String = (0..30)
        .map(|y| {
            (0..100)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(buf_text.contains("safe tail"));
    assert!(!buf_text.contains("ZXZpbA"));
    assert!(!buf_text.contains('\x1b'));

    // Single Up press from tail moves immediately from 81 to 80 (zero dead zone!).
    state.handle_key_event(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), &contract);
    assert_eq!(state.scroll_offset, 80);
    assert!(!state.follow_tail);

    // Single Down press immediately returns to 81 and resumes follow_tail.
    state.handle_key_event(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &contract);
    assert_eq!(state.scroll_offset, 81);
    assert!(state.follow_tail);
}

#[test]
fn protocol_envelope_validation_osc52_tail_clip_and_stale_snapshot_guard() {
    let contract = ShellContract::load_embedded().expect("contract");

    // 1. Envelope validation preserves Python wire error codes (missing_field, invalid_json, floats, null optionals).
    assert_eq!(
        decode_control_frame_body(b"not-json").unwrap_err().code,
        "invalid_json"
    );
    let missing_deadline =
        br#"{"version":3,"type":"logs.snapshot.request","request_id":"r1","payload":{}}"#;
    assert_eq!(
        decode_control_frame_body(missing_deadline)
            .unwrap_err()
            .code,
        "missing_field"
    );
    let float_payload = br#"{"version":3,"type":"logs.snapshot.request","request_id":"r1","deadline_ms":null,"payload":{"reseed":1.5}}"#;
    assert_eq!(
        decode_control_frame_body(float_payload).unwrap_err().code,
        "invalid_payload_value"
    );
    assert_eq!(
        LogsCommandRequest::from_payload(&json!({"action": "toggle_pause", "paused": null}))
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    // 2. Stale-revision snapshot never rolls back newer state, and Alt+m never mutates filter_draft.
    let raw = fs::read_to_string(fixtures_dir().join("logs_snapshot_response_populated.json"))
        .expect("read populated");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("envelope");
    let mut newer = LogsSnapshotResponse::from_control_message(&msg).expect("snap");
    newer.revision = 5;
    newer.filter_text = "newer".to_string();
    let mut older = newer.clone();
    older.revision = 4;
    older.filter_text = "older".to_string();

    let mut state = LogsViewState::new();
    state.apply_snapshot(newer);
    state.apply_snapshot(older);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 5);
    assert_eq!(state.filter_draft, "newer");

    state.filter_focused = true;
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('m'), KeyModifiers::ALT),
            &contract
        ),
        LogsUiIntent::None
    );
    assert_eq!(state.filter_draft, "newer");

    // 3. OSC 52 clipboard truncation preserves the MOST RECENT (tail) lines, not oldest.
    let mut big = String::new();
    for idx in 0..2500 {
        big.push_str(&format!("line-{idx:04}-payload-0123456789abcdef\n"));
    }
    state.apply_command_response(LogsCommandResponse {
        action: "copy_all".to_string(),
        accepted: true,
        revision: 6,
        snapshot: None,
        copy: Some(LogsCopyView {
            ok: true,
            text: big,
            count: 2500,
            notice: "Copied 2500 log entries".to_string(),
        }),
        persisted: None,
        reason: None,
    });
    let clipped = state.take_pending_clipboard().expect("clipped clipboard");
    assert!(clipped.contains("line-2499"), "tail lines must be kept");
    assert!(
        !clipped.contains("line-0000"),
        "oldest lines must be trimmed"
    );
    assert!(clipped.len() <= 74 * 1024);
}
