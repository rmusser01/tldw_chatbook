//! Unit and rendering tests for the unified multi-destination Ratatui shell router
//! (ADR-385 Rule 5 Step 4: Console <-> Logs switching + global attention badge).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

use tldw_shell::console_protocol::{ConsoleChangedEvent, ConsoleSnapshot};
use tldw_shell::contract::ShellContract;
use tldw_shell::protocol::{ControlMessage, LogsChangedEvent, LogsSnapshotResponse};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

fn protocol_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
}

fn load_console_snapshot() -> ConsoleSnapshot {
    let raw = fs::read_to_string(
        protocol_fixture_dir()
            .join("console")
            .join("console_snapshot_response.json"),
    )
    .expect("read console fixture");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("parse console msg");
    ConsoleSnapshot::from_control_message(&msg).expect("console snapshot")
}

fn load_logs_snapshot() -> LogsSnapshotResponse {
    let raw = fs::read_to_string(
        protocol_fixture_dir()
            .join("logs")
            .join("logs_snapshot_response_populated.json"),
    )
    .expect("read logs fixture");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("parse logs msg");
    LogsSnapshotResponse::from_control_message(&msg).expect("logs snapshot")
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn shell_router_switches_between_console_and_logs_via_contract_hotkeys_preserving_state() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");

    let console_shortcut = contract
        .destination("console")
        .expect("console destination")
        .shortcut
        .clone();
    let logs_shortcut = contract
        .destination("logs")
        .expect("logs destination")
        .shortcut
        .clone();
    assert_eq!(console_shortcut, "ctrl+2");
    assert_eq!(logs_shortcut, "f3");

    let mut app = ShellAppState::new(NativeDestination::Console);
    app.apply_console_snapshot(load_console_snapshot());

    // Type a draft in Console composer, then switch to Logs via F3.
    for ch in "keep my draft".chars() {
        app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    assert_eq!(app.console.composer_draft, "keep my draft");

    // Switching to Logs before any Logs snapshot exists emits LogsSnapshot { reseed: true }.
    let to_logs = app.handle_key_event(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Logs);
    assert_eq!(to_logs, ShellUiIntent::LogsSnapshot { reseed: true });

    app.apply_logs_snapshot(load_logs_snapshot());

    // Background `console.changed` while viewing Logs marks Console for refresh without
    // losing Logs state.
    assert!(app.note_console_changed(&ConsoleChangedEvent {
        sequence: 99,
        reset_required: Some(true),
    }));
    assert!(app.has_immediate_work());

    // Switch back to Console via Ctrl+2 -> requests fresh Console snapshot and preserves draft.
    let to_console = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(to_console, ShellUiIntent::ConsoleSnapshot(_)));
    assert_eq!(app.console.composer_draft, "keep my draft");

    // Background `logs.changed` while viewing Console marks Logs for catch-up on next F3.
    assert!(app.note_logs_changed(&LogsChangedEvent {
        revision: 99,
        total_buffered: 20,
        error_count: 3,
        paused: false,
        pending_while_paused: 0,
    }));
    let back_to_logs =
        app.handle_key_event(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Logs);
    assert_eq!(back_to_logs, ShellUiIntent::LogsSnapshot { reseed: false });

    // Unmigrated destination (e.g. F4 Settings) stays on current view and reports handoff boundary.
    let settings_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(4), KeyModifiers::NONE), &contract);
    assert_eq!(
        settings_intent,
        ShellUiIntent::UnmigratedDestination("settings".to_string())
    );
    assert_eq!(app.active, NativeDestination::Logs);

    // Render both views cleanly via render_shell_app.
    let backend = TestBackend::new(100, 26);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render logs in router");
    assert!(buffer_text(&terminal).contains("Logs"));
}

#[test]
fn shell_router_surfaces_console_approval_attention_badge_while_viewing_logs() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");

    let mut console_snap = load_console_snapshot();
    console_snap.chats[0].pending_decision_count = Some(2);

    let mut app = ShellAppState::new(NativeDestination::Logs);
    app.apply_console_snapshot(console_snap);
    app.apply_logs_snapshot(load_logs_snapshot());

    // Console approval badge must override Logs error badge across destinations (ADR-385 Rule 3).
    assert_eq!(
        app.global_attention_badge().as_deref(),
        Some("! 2 approval")
    );

    let backend = TestBackend::new(100, 26);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render logs with global console approval badge");
    let rendered = buffer_text(&terminal);
    assert!(rendered.contains("! 2 approval"));
}
