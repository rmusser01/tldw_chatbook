//! Unit and rendering tests for the unified multi-destination Ratatui shell router
//! (ADR-385 Rule 5 Step 4: Console <-> Logs switching + global attention badge).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{
    KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use ratatui::layout::Rect;
use ratatui::Terminal;

use tldw_shell::chrome::nav_bar_tab_hitboxes;

use tldw_shell::console_protocol::{ConsoleChangedEvent, ConsoleSnapshot};
use tldw_shell::contract::ShellContract;
use tldw_shell::protocol::{
    ControlMessage, HealthResponsePayload, LogsChangedEvent, LogsSnapshotResponse,
    ShellHandoffRequest, ShellHandoffResponse, ShellHandoffReturnedEvent,
};
use tldw_shell::shell_router::{
    parse_late_key, render_shell_app, NativeDestination, ShellAppState, ShellUiIntent,
};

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

#[test]
fn shell_router_reconciles_midstream_console_changed_via_discovery_while_viewing_logs() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let mut console_snap = load_console_snapshot();
    // Seed an active streaming reply tail on Console before switching to Logs.
    if let Some(latest) = console_snap.latest_message.as_mut() {
        latest.status = "streaming".to_string();
    }

    let mut app = ShellAppState::new(NativeDestination::Console);
    app.apply_console_snapshot(console_snap);
    assert_eq!(
        app.console
            .active_reply_tail
            .as_ref()
            .map(|t| t.status.as_str()),
        Some("streaming")
    );

    // Switch to Logs and hydrate Logs.
    let _ = app.handle_key_event(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &contract);
    app.apply_logs_snapshot(load_logs_snapshot());
    assert_eq!(app.active, NativeDestination::Logs);

    // While viewing Logs, a mid-stream `console.changed` with `reset_required: None`
    // MUST still schedule a background discovery snapshot (target: None) so pending
    // approvals raised during streaming or on another live chat surface immediately.
    assert!(app.note_console_changed(&ConsoleChangedEvent {
        sequence: 500,
        reset_required: None,
    }));
    assert!(app.console.pending_snapshot_refresh);
    assert!(app.has_runnable_console_work());
    let reconcile_req = app.build_console_reconcile_request(50);
    assert!(
        reconcile_req.target.is_none(),
        "background reconcile while viewing Logs must use discovery (target: None)"
    );

    // Applying a background discovery snapshot marks Console for targeted hydration on return.
    let mut disc_snap = load_console_snapshot();
    disc_snap.sequence = 500;
    disc_snap.messages.clear();
    disc_snap.latest_message = None;
    disc_snap.chats[0].pending_decision_count = Some(1);
    app.apply_console_snapshot(disc_snap);
    assert_eq!(
        app.global_attention_badge().as_deref(),
        Some("! 1 approval")
    );
    assert!(!app.console.pending_snapshot_refresh);
    assert!(app.console_needs_hydration);

    // Switching back to Console via Ctrl+2 must immediately request a targeted snapshot.
    let back = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    match back {
        ShellUiIntent::ConsoleSnapshot(req) => {
            assert!(
                req.target.is_some(),
                "returning to Console after background discovery must re-hydrate selected chat"
            );
        }
        other => panic!("expected targeted ConsoleSnapshot on return, got {other:?}"),
    }
}

#[test]
fn shell_router_updates_logs_error_badge_live_while_viewing_console_and_clears_reset_spin() {
    let mut app = ShellAppState::new(NativeDestination::Console);
    let mut console_snap = load_console_snapshot();
    console_snap.decisions.clear();
    for c in &mut console_snap.chats {
        c.pending_decision_count = Some(0);
    }
    app.apply_console_snapshot(console_snap);
    assert_eq!(app.global_attention_badge(), None);

    // Live `logs.changed` push updates global nav bar error badge immediately while on Console.
    assert!(app.note_logs_changed(&LogsChangedEvent {
        revision: 42,
        total_buffered: 25,
        error_count: 5,
        paused: false,
        pending_while_paused: 0,
    }));
    assert_eq!(app.global_attention_badge().as_deref(), Some("5 err"));
    assert!(
        !app.has_runnable_logs_work(),
        "Logs snapshot reconcile should stay deferred while Console is active"
    );
}

#[test]
fn shell_router_nav_bar_mouse_clicks_switch_native_and_handoff_destinations() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut app = ShellAppState::new(NativeDestination::Home);
    let area = Rect::new(0, 0, 200, 30);
    let nav_area = Rect::new(0, 0, 200, 1);
    let hitboxes = nav_bar_tab_hitboxes("home", None, &contract, nav_area);

    let home_tab = hitboxes
        .iter()
        .find(|t| t.destination_id == "home")
        .expect("home tab");
    let console_tab = hitboxes
        .iter()
        .find(|t| t.destination_id == "console")
        .expect("console tab");
    let library_tab = hitboxes
        .iter()
        .find(|t| t.destination_id == "library")
        .expect("library tab");

    // Clicking the already-active tab is a no-op.
    assert_eq!(
        app.handle_mouse_event(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: home_tab.start_col + 1,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            &contract,
            area
        ),
        ShellUiIntent::None
    );

    // Right-click or click on row 1 is ignored.
    assert_eq!(
        app.handle_mouse_event(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Right),
                column: console_tab.start_col + 1,
                row: 0,
                modifiers: KeyModifiers::NONE,
            },
            &contract,
            area
        ),
        ShellUiIntent::None
    );
    assert_eq!(
        app.handle_mouse_event(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: console_tab.start_col + 1,
                row: 1,
                modifiers: KeyModifiers::NONE,
            },
            &contract,
            area
        ),
        ShellUiIntent::None
    );

    // Left-clicking Console tab switches natively to Console and emits ConsoleSnapshot.
    let intent = app.handle_mouse_event(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: console_tab.start_col + 1,
            row: 0,
            modifiers: KeyModifiers::NONE,
        },
        &contract,
        area,
    );
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(intent, ShellUiIntent::ConsoleSnapshot(_)));

    // Left-clicking an unmigrated destination (Library) requests Textual handoff.
    let hitboxes_from_console = nav_bar_tab_hitboxes("console", None, &contract, nav_area);
    let lib_tab = hitboxes_from_console
        .iter()
        .find(|t| t.destination_id == "library")
        .unwrap_or(library_tab);
    let handoff = app.handle_mouse_event(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: lib_tab.start_col + 1,
            row: 0,
            modifiers: KeyModifiers::NONE,
        },
        &contract,
        area,
    );
    assert_eq!(
        handoff,
        ShellUiIntent::UnmigratedDestination("library".to_string())
    );
}

#[test]
fn shell_router_console_reset_clears_spin() {
    let mut app = ShellAppState::new(NativeDestination::Console);
    assert!(app.note_console_changed(&ConsoleChangedEvent {
        sequence: 9_999,
        reset_required: Some(true),
    }));
    let mut reset_snap = load_console_snapshot();
    reset_snap.sequence = 12;
    reset_snap.reset_required = true;
    reset_snap.latest_message = None;
    app.apply_console_snapshot(reset_snap);
    assert!(!app.console.pending_snapshot_refresh);
    assert_eq!(app.console.latest_known_sequence, 12);
    assert!(!app.has_runnable_console_work());
}

#[test]
fn shell_handoff_protocol_fixtures_roundtrip_and_reject_invalid_fields() {
    let dir = protocol_fixture_dir().join("shell");

    let req_msg: ControlMessage = serde_json::from_str(
        &fs::read_to_string(dir.join("shell_handoff_request.json")).expect("read request"),
    )
    .expect("parse request msg");
    let req = ShellHandoffRequest::from_control_message(&req_msg).expect("valid handoff request");
    assert_eq!(req.handoff_id, "ho-1001-1");
    assert_eq!(req.destination, "settings");
    assert_eq!(
        req.late_keys.as_deref(),
        Some(&["down".to_string(), "enter".to_string()][..])
    );

    let ok_msg: ControlMessage = serde_json::from_str(
        &fs::read_to_string(dir.join("shell_handoff_response_accepted.json")).expect("read ok"),
    )
    .expect("parse ok msg");
    let ok_resp = ShellHandoffResponse::from_control_message(&ok_msg).expect("valid ok resp");
    assert_eq!(ok_resp.handoff_id, "ho-1001-1");
    assert!(ok_resp.accepted);
    assert_eq!(ok_resp.destination.as_deref(), Some("settings"));

    let ref_msg: ControlMessage = serde_json::from_str(
        &fs::read_to_string(dir.join("shell_handoff_response_refused.json")).expect("read ref"),
    )
    .expect("parse ref msg");
    let ref_resp = ShellHandoffResponse::from_control_message(&ref_msg).expect("valid ref resp");
    assert_eq!(ref_resp.handoff_id, "ho-1001-2");
    assert!(!ref_resp.accepted);
    assert_eq!(ref_resp.reason.as_deref(), Some("driver_cannot_suspend"));

    let ret_msg: ControlMessage = serde_json::from_str(
        &fs::read_to_string(dir.join("shell_handoff_returned.json")).expect("read returned"),
    )
    .expect("parse returned msg");
    let ret = ShellHandoffReturnedEvent::from_control_message(&ret_msg).expect("valid returned");
    assert_eq!(ret.handoff_id, "ho-1001-1");
    assert_eq!(ret.return_destination.as_deref(), Some("logs"));
    assert_eq!(
        ret.late_keys.as_deref(),
        Some(&["4".to_string(), "n".to_string()][..])
    );

    // Invalid destination, control chars in late_keys, accepted/destination mismatch,
    // and health.response with `handoff_supported: null` must all be rejected.
    let bad_dest = ShellHandoffRequest {
        handoff_id: "ho-1".to_string(),
        destination: "Settings!".to_string(),
        late_keys: None,
    };
    assert_eq!(
        bad_dest.validate().unwrap_err().code,
        "invalid_payload_field"
    );
    let bad_key = ShellHandoffRequest {
        handoff_id: "ho-1".to_string(),
        destination: "settings".to_string(),
        late_keys: Some(vec!["\x1b[31m".to_string()]),
    };
    assert_eq!(
        bad_key.validate().unwrap_err().code,
        "invalid_payload_field"
    );
    let accepted_without_dest = ShellHandoffResponse {
        handoff_id: "ho-1".to_string(),
        accepted: true,
        destination: None,
        reason: None,
    };
    assert_eq!(
        accepted_without_dest.validate().unwrap_err().code,
        "invalid_payload_field"
    );
    let refused_with_dest = ShellHandoffResponse {
        handoff_id: "ho-1".to_string(),
        accepted: false,
        destination: Some("settings".to_string()),
        reason: Some("no".to_string()),
    };
    assert_eq!(
        refused_with_dest.validate().unwrap_err().code,
        "invalid_payload_field"
    );
    let null_health = ControlMessage::new(
        "health.response",
        "h-1",
        None,
        serde_json::json!({"status": "ok", "handoff_supported": null}),
    )
    .expect("envelope");
    assert_eq!(
        HealthResponsePayload::from_control_message(&null_health)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );
}

#[test]
fn shell_router_apply_handoff_return_replays_late_keys_and_forwards_re_handoff() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let mut app = ShellAppState::new(NativeDestination::Console);
    app.apply_console_snapshot(load_console_snapshot());
    app.apply_logs_snapshot(load_logs_snapshot());

    // Parse common late-key formats including single space, modified `+`, and modified keys.
    assert_eq!(
        parse_late_key(" "),
        Some(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE))
    );
    assert_eq!(
        parse_late_key("ctrl++"),
        Some(KeyEvent::new(KeyCode::Char('+'), KeyModifiers::CONTROL))
    );
    assert_eq!(
        parse_late_key("ctrl+2"),
        Some(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL))
    );
    assert_eq!(
        parse_late_key("f4"),
        Some(KeyEvent::new(KeyCode::F(4), KeyModifiers::NONE))
    );
    assert_eq!(parse_late_key("\x1b"), None);

    // Returning to Logs with late key "4" switches to Logs, requests refresh, and sets error filter.
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-1".to_string(),
            return_destination: Some("logs".to_string()),
            late_keys: Some(vec!["4".to_string()]),
            reason: Some("user_switched_destination".to_string()),
        },
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Logs);
    assert!(outcome.forwarded_late_keys.is_empty());
    assert!(outcome
        .intents
        .iter()
        .any(|i| matches!(i, ShellUiIntent::LogsSnapshot { .. })));
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::LogsCommand(cmd) if cmd.action == "set_level" && cmd.level_chip.as_deref() == Some("error")
    )));

    // Non-native return_destination must NOT feed late_keys into the wrong active view.
    let non_native = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-2".to_string(),
            return_destination: Some("settings".to_string()),
            late_keys: Some(vec!["q".to_string()]),
            reason: None,
        },
        &contract,
    );
    assert!(!non_native
        .intents
        .iter()
        .any(|i| matches!(i, ShellUiIntent::Quit)));

    // ADR-385 Rule 3 Q3: a late key asking for Textual again (F4 Settings) stops shell replay
    // and forwards the remaining keys behind it back to the host.
    let re_handoff = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-3".to_string(),
            return_destination: Some("logs".to_string()),
            late_keys: Some(vec![
                "f4".to_string(),
                "down".to_string(),
                "enter".to_string(),
            ]),
            reason: None,
        },
        &contract,
    );
    assert!(re_handoff
        .intents
        .iter()
        .any(|i| *i == ShellUiIntent::UnmigratedDestination("settings".to_string())));
    assert_eq!(
        re_handoff.forwarded_late_keys,
        vec!["down".to_string(), "enter".to_string()]
    );
}
