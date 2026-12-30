//! Ratatui ACP view and ShellRouter integration tests (TASK-51261).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use tldw_shell::acp_protocol::{
    AcpChangedEvent, AcpCommandRequest, AcpCommandResponse, AcpSnapshotResponse,
};
use tldw_shell::acp_view::{render_acp_view, AcpFocusPane, AcpUiIntent, AcpViewState};
use tldw_shell::contract::ShellContract;
use tldw_shell::protocol::{decode_control_frame, ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

fn load_acp_fixture(name: &str) -> ControlMessage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests/fixtures/protocol/acp")
        .join(name);
    let raw = fs::read(&path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let mut framed = Vec::with_capacity(4 + raw.len());
    framed.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    framed.extend_from_slice(&raw);
    decode_control_frame(&framed).unwrap_or_else(|e| panic!("failed decoding {name}: {e:?}"))
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn acp_view_renders_three_panes_at_110_80_and_60_columns_and_sanitizes_ansi() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let msg = load_acp_fixture("acp_snapshot_response.json");
    let mut snap = AcpSnapshotResponse::from_control_message(&msg).expect("snap");
    // Inject ANSI escape sequence into dynamic display copy; renderer must sanitize it.
    snap.runtime_display_name = "Local \x1b[31mEvil\x1b[0m ACP".to_string();

    let mut state = AcpViewState::new();
    state.apply_snapshot(snap);

    for (w, h) in [(110, 28), (80, 24), (60, 20)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("terminal");
        terminal
            .draw(|frame| render_acp_view(&mut state, &contract, &palette, frame))
            .expect("render");
        let text = buffer_text(&terminal);
        assert!(
            text.contains("ACP"),
            "width={w} missing ACP header:\n{text}"
        );
        assert!(
            !text.contains('\x1b'),
            "width={w} leaked raw ANSI escape into buffer:\n{text}"
        );
        if w >= 80 {
            assert!(text.contains("Agents / Sessions"), "width={w}:\n{text}");
            assert!(text.contains("Runtime Ready"), "width={w}:\n{text}");
            assert!(
                text.contains("Compatibility / Actions"),
                "width={w}:\n{text}"
            );
            assert!(text.contains("Launch ACP Agent"), "width={w}:\n{text}");
        }
    }
}

#[test]
fn acp_view_keybindings_and_revision_monotonicity() {
    let contract = ShellContract::load_embedded().expect("contract");
    let snap_msg = load_acp_fixture("acp_snapshot_response.json");
    let snap = AcpSnapshotResponse::from_control_message(&snap_msg).expect("snap");
    let mut state = AcpViewState::new();
    state.apply_snapshot(snap.clone());
    assert_eq!(state.focus, AcpFocusPane::Inspector);

    // Tab cycles Inspector -> SessionList -> Detail -> Inspector.
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract),
        AcpUiIntent::None
    );
    assert_eq!(state.focus, AcpFocusPane::SessionList);
    let _ = state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    assert_eq!(state.focus, AcpFocusPane::Detail);
    let _ = state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    assert_eq!(state.focus, AcpFocusPane::Inspector);

    // Single-letter bindings: l -> launch, s -> stop, f -> follow_in_console, r -> refresh.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE),
            &contract
        ),
        AcpUiIntent::SendCommand(AcpCommandRequest {
            action: "launch".into(),
            title: None,
        })
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
            &contract
        ),
        AcpUiIntent::SendCommand(AcpCommandRequest {
            action: "stop".into(),
            title: None,
        })
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE),
            &contract
        ),
        AcpUiIntent::SendCommand(AcpCommandRequest {
            action: "follow_in_console".into(),
            title: None,
        })
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
            &contract
        ),
        AcpUiIntent::RequestSnapshot { refresh: true }
    );

    // Running snapshot hides Launch/Restart and selects Follow ACP Session in Console.
    let cmd_msg = load_acp_fixture("acp_command_response.json");
    let cmd_resp = AcpCommandResponse::from_control_message(&cmd_msg).expect("cmd resp");
    assert!(state.apply_command_response(cmd_resp).is_none());
    let actions = state.available_actions();
    assert_eq!(actions.len(), 2);
    assert_eq!(actions[0].action, "follow_in_console");
    assert_eq!(actions[1].action, "stop");
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract),
        AcpUiIntent::SendCommand(AcpCommandRequest {
            action: "follow_in_console".into(),
            title: None,
        })
    );

    // Stale lower-revision snapshot and acp.changed event are ignored.
    let current_rev = state.snapshot.as_ref().unwrap().revision;
    assert_eq!(current_rev, 2);
    state.apply_snapshot(snap);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 2);
    assert!(!state.note_changed_event(&AcpChangedEvent {
        revision: 1,
        process_status: "configured".into(),
        runtime_configured: true,
        has_session_payload: false,
        session_id: String::new(),
    }));
    assert!(!state.pending_reconcile);

    // Advancing acp.changed marks pending_reconcile.
    assert!(state.note_changed_event(&AcpChangedEvent {
        revision: 3,
        process_status: "stopped".into(),
        runtime_configured: true,
        has_session_payload: false,
        session_id: String::new(),
    }));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 3);
}

#[test]
fn shell_router_switches_acp_routes_follow_in_console_and_respects_acp_available() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // Ctrl+0 switches natively to ACP and requests initial refresh snapshot.
    let intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('0'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Acp);
    assert_eq!(intent, ShellUiIntent::AcpSnapshot { refresh: true });

    let snap =
        AcpSnapshotResponse::from_control_message(&load_acp_fixture("acp_snapshot_response.json"))
            .expect("snap");
    app.apply_acp_snapshot_with_refresh(snap, true);

    // Render ACP through render_shell_app.
    let mut terminal = Terminal::new(TestBackend::new(100, 26)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render acp via router");
    assert!(buffer_text(&terminal).contains("Local ACP Runtime"));

    // Accepted follow_in_console routes natively to Console and records last_acp_follow_intent.
    let follow_resp = AcpCommandResponse::from_control_message(&load_acp_fixture(
        "acp_command_follow_response.json",
    ))
    .expect("follow resp");
    let follow_intent = app.apply_acp_command_response(follow_resp, &contract);
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(follow_intent, ShellUiIntent::ConsoleSnapshot(_)));
    let recorded = app
        .last_acp_follow_intent
        .as_ref()
        .expect("follow intent recorded");
    assert_eq!(recorded.session_id, "acp-session-001");
    assert_eq!(recorded.target_id, "local:acp_session:acp-session-001");

    // When acp_available == false, Ctrl+0 falls back to Textual handoff instead of native switch.
    app.acp_available = false;
    let handoff = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('0'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    assert_eq!(handoff, ShellUiIntent::UnmigratedDestination("acp".into()));

    // Handoff return to "acp" marks ACP stale and refreshes when acp_available == true.
    app.acp_available = true;
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-acp-1".into(),
            return_destination: Some("acp".into()),
            late_keys: Some(vec!["l".into()]),
            reason: None,
        },
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Acp);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::AcpSnapshot { refresh: true }));
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::AcpCommand(cmd) if cmd.action == "launch"
    )));
}
