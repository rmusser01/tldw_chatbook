//! Unit, TestBackend render, and ShellRouter integration tests for the Ratatui Home view
//! (ADR-385 Rule 5 Step 3 / TASK-51257).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Terminal;
use serde_json::{Map, Value};

use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{
    HomeChangedEvent, HomeCommandRequest, HomeCommandResponse, HomeNavigationPayload,
    HomeSnapshotResponse,
};
use tldw_shell::home_view::{render_home_view, HomeFocusPane, HomeUiIntent, HomeViewState};
use tldw_shell::protocol::{ControlMessage, LogsChangedEvent, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("shell-rs sits under repo root")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("home")
}

fn load_home_snapshot_fixture() -> HomeSnapshotResponse {
    let raw = fs::read_to_string(fixture_dir().join("home_snapshot_response.json"))
        .expect("read home_snapshot_response.json");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("parse ControlMessage");
    HomeSnapshotResponse::from_control_message(&msg).expect("validate HomeSnapshotResponse")
}

fn buffer_to_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut lines = Vec::new();
    for y in 0..buf.area.height {
        let mut row = String::new();
        for x in 0..buf.area.width {
            row.push_str(buf[(x, y)].symbol());
        }
        lines.push(row);
    }
    lines.join("\n")
}

#[test]
fn home_view_renders_populated_fixture_wide_and_narrow() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("palette");
    let snap = load_home_snapshot_fixture();

    let mut state = HomeViewState::new();
    state.apply_snapshot(snap);

    for (width, height) in [(120, 30), (54, 24)] {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal
            .draw(|frame| render_home_view(&mut state, &contract, &palette, frame))
            .expect("render home view");
        let text = buffer_to_text(&terminal);
        assert!(
            text.contains("Home | Ready"),
            "missing header at {width}x{height}:\n{text}"
        );
        assert!(
            text.contains("Needs Attention"),
            "missing attention section:\n{text}"
        );
        assert!(
            text.contains("Approve repo patch"),
            "missing selected row:\n{text}"
        );
        assert!(
            text.contains("Index documentation"),
            "missing running row:\n{text}"
        );
        assert!(
            text.contains("Focus Canvas"),
            "missing focus canvas:\n{text}"
        );
        assert!(text.contains("Approve"), "missing primary action:\n{text}");
        if width >= 60 {
            assert!(
                text.contains("Review pending approvals"),
                "missing next action on wide layout:\n{text}"
            );
        }
        assert!(
            text.contains("Tab pane"),
            "missing ADR-299 footer hints:\n{text}"
        );
        assert!(
            text.contains("ctrl+q quit"),
            "global quit hint clipped at {width}x{height}:\n{text}"
        );
    }

    // Verify 80x24 fits EVERY Home footer hint plus ctrl+q quit with zero clipping.
    let backend80 = TestBackend::new(80, 24);
    let mut terminal80 = Terminal::new(backend80).expect("80x24 terminal");
    terminal80
        .draw(|frame| render_home_view(&mut state, &contract, &palette, frame))
        .expect("render 80x24 home");
    let text80 = buffer_to_text(&terminal80);
    for expected in [
        "Tab pane",
        "j/k move",
        "1-4 sec",
        "Enter run",
        "p next",
        "r refresh",
        "ctrl+q quit",
    ] {
        assert!(
            text80.contains(expected),
            "missing '{expected}' at 80x24:\n{text80}"
        );
    }

    // On narrow stacked layout, scrolling the canvas down reveals wrapped bottom lines.
    if let Some(snap) = state.snapshot.as_mut() {
        snap.canvas.next_action.reason =
            "Agent work is waiting for a human decision across multiple wrapped lines in narrow view."
                .to_string();
    }
    state.focus = HomeFocusPane::Canvas;
    for _ in 0..4 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE),
            &contract,
        );
    }
    let backend = TestBackend::new(54, 24);
    let mut terminal = Terminal::new(backend).expect("narrow terminal");
    terminal
        .draw(|frame| render_home_view(&mut state, &contract, &palette, frame))
        .expect("render scrolled narrow home view");
    let scrolled_text = buffer_to_text(&terminal);
    assert!(
        scrolled_text.contains("narrow view."),
        "expected wrapped bottom line after scrolling narrow canvas:\n{scrolled_text}"
    );

    // Rail PageDown stays scrolled (does NOT snap back to top selected row) to reach System Details.
    if let Some(snap) = state.snapshot.as_mut() {
        snap.rail_preferences.details_open = true;
    }
    state.focus = HomeFocusPane::Rail;
    state.rail_scroll = 0;
    for _ in 0..3 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE),
            &contract,
        );
    }
    let rail_backend = TestBackend::new(54, 24);
    let mut rail_term = Terminal::new(rail_backend).expect("rail terminal");
    rail_term
        .draw(|frame| render_home_view(&mut state, &contract, &palette, frame))
        .expect("render scrolled rail");
    let rail_text = buffer_to_text(&rail_term);
    assert!(
        state.rail_scroll > 0 && rail_text.contains("Work: 2 active"),
        "expected rail PageDown to stay scrolled to System Details (scroll={}):\n{rail_text}",
        state.rail_scroll
    );
}

#[test]
fn home_view_sanitizes_ansi_and_osc_escape_sequences_on_render() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut snap = load_home_snapshot_fixture();
    snap.header_line = "Home \x1b[31mRED\x1b[0m \x1b]52;c;QUJD\x07\x1bP1+q\x1b\\Safe".to_string();
    snap.rail_sections[0].rows[0].title =
        "\x1b[2JEvil\x07\x1b_kitty_payload\x1b\\Title".to_string();
    snap.rail_sections[0].rows[0].source = "Src\x1b^pm\x1b\\OK".to_string();
    snap.canvas.title = "Canvas\x1b[1mBold\x1b[0m".to_string();
    snap.canvas.lines = vec!["Line\x1bXsos\x1b\\Clean".to_string()];
    snap.rail_preferences.details_open = true;
    snap.details_lines = vec!["Detail\x1b]0;pwn\x07OK".to_string()];

    let mut state = HomeViewState::new();
    state.apply_snapshot(snap);
    let _ = state.apply_command_response(HomeCommandResponse {
        action: "select_row".to_string(),
        accepted: false,
        revision: 1,
        snapshot: None,
        navigation: None,
        persisted: None,
        reason: Some("bad\x1b[31m_row".to_string()),
    });

    let backend = TestBackend::new(110, 28);
    let mut terminal = Terminal::new(backend).expect("terminal");
    terminal
        .draw(|frame| render_home_view(&mut state, &contract, &palette, frame))
        .expect("render");
    let text = buffer_to_text(&terminal);
    assert!(!text.contains('\x1b'), "ESC leaked into buffer:\n{text}");
    assert!(!text.contains('\x07'), "BEL leaked into buffer:\n{text}");
    assert!(
        !text.contains("kitty_payload"),
        "APC payload leaked:\n{text}"
    );
    assert!(!text.contains("1+q"), "DCS payload leaked:\n{text}");
    assert!(
        text.contains("EvilTitle"),
        "sanitized row title missing:\n{text}"
    );
    assert!(
        text.contains("LineClean"),
        "sanitized canvas line missing:\n{text}"
    );
    assert!(
        text.contains("DetailOK"),
        "sanitized details line missing:\n{text}"
    );
    assert!(
        text.contains("bad_row"),
        "sanitized error notice missing:\n{text}"
    );
}

#[test]
fn home_view_keyboard_navigation_sections_actions_and_modifiers() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let snap = load_home_snapshot_fixture();
    let mut state = HomeViewState::new();
    state.apply_snapshot(snap);
    assert_eq!(state.focus, HomeFocusPane::Rail);

    // Release events are ignored.
    let mut rel = KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE);
    rel.kind = KeyEventKind::Release;
    assert_eq!(state.handle_key_event(rel, &contract), HomeUiIntent::None);

    // Plain 'r' refreshes; Ctrl+r is NOT captured as refresh (ADR-299).
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
            &contract
        ),
        HomeUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
            &contract
        ),
        HomeUiIntent::RequestSnapshot { refresh: true }
    );

    // Rail 'j' moves selection to next visible row ("run-active-2").
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
            &contract
        ),
        HomeUiIntent::SendCommand(HomeCommandRequest {
            action: "select_row".to_string(),
            row_id: Some("run-active-2".to_string()),
            section_id: None,
            open: None,
            control_id: None,
            persist: None,
        })
    );

    // Section toggles 1..4 send toggle_rail_section with persist: Some(true).
    for (ch, sec) in [
        ('1', "attention"),
        ('2', "running"),
        ('3', "recent"),
        ('4', "details"),
    ] {
        assert_eq!(
            state.handle_key_event(
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &contract
            ),
            HomeUiIntent::SendCommand(HomeCommandRequest {
                action: "toggle_rail_section".to_string(),
                row_id: None,
                section_id: Some(sec.to_string()),
                open: None,
                control_id: None,
                persist: Some(true),
            })
        );
    }

    // Rail Enter activates canvas primary_control_id ("home-approve").
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract),
        HomeUiIntent::SendCommand(HomeCommandRequest {
            action: "activate_control".to_string(),
            row_id: None,
            section_id: None,
            open: None,
            control_id: Some("home-approve".to_string()),
            persist: None,
        })
    );

    // Tab switches to Canvas; 'j' selects second action ("home-reject"), Enter runs it.
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract),
        HomeUiIntent::None
    );
    assert_eq!(state.focus, HomeFocusPane::Canvas);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
            &contract
        ),
        HomeUiIntent::None
    );
    assert_eq!(state.selected_action_index, 1);
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract),
        HomeUiIntent::SendCommand(HomeCommandRequest {
            action: "activate_control".to_string(),
            row_id: None,
            section_id: None,
            open: None,
            control_id: Some("home-reject".to_string()),
            persist: None,
        })
    );

    // 'p' always activates the primary action.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
            &contract
        ),
        HomeUiIntent::SendCommand(HomeCommandRequest {
            action: "activate_primary".to_string(),
            row_id: None,
            section_id: None,
            open: None,
            control_id: None,
            persist: None,
        })
    );

    // Ctrl+Q quits.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
            &contract
        ),
        HomeUiIntent::Quit
    );
}

#[test]
fn home_view_enforces_revision_monotonicity_and_changed_coalescing() {
    let mut snap_v3 = load_home_snapshot_fixture();
    snap_v3.revision = 3;
    let mut snap_v2 = load_home_snapshot_fixture();
    snap_v2.revision = 2;
    snap_v2.header_line = "Stale Header".to_string();

    let mut state = HomeViewState::new();
    state.apply_snapshot(snap_v3);
    state.apply_snapshot(snap_v2);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 3);
    assert!(!state.pending_reconcile);

    // Stale changed event is ignored.
    assert!(!state.note_changed_event(&HomeChangedEvent {
        revision: 2,
        pending_approvals: 9,
        active_work_count: 9,
        selected_row_id: String::new(),
    }));
    assert_eq!(state.latest_pending_approvals, 1);

    // Advancing changed event updates badge counts and arms reconcile.
    assert!(state.note_changed_event(&HomeChangedEvent {
        revision: 4,
        pending_approvals: 3,
        active_work_count: 5,
        selected_row_id: "run-approval-1".to_string(),
    }));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_pending_approvals, 3);
    assert_eq!(state.latest_active_work_count, 5);

    // Out-of-order initial snapshot (rev=4) arriving AFTER home.changed(rev=5)
    // must NOT regress latest_pending_approvals / latest_active_work_count.
    let mut fresh = HomeViewState::new();
    assert!(fresh.note_changed_event(&HomeChangedEvent {
        revision: 5,
        pending_approvals: 3,
        active_work_count: 4,
        selected_row_id: "run-approval-1".to_string(),
    }));
    let mut snap_v4 = load_home_snapshot_fixture();
    snap_v4.revision = 4;
    snap_v4.pending_approvals = 1;
    snap_v4.active_work_count = 1;
    fresh.apply_snapshot(snap_v4);
    assert_eq!(fresh.latest_known_revision, 5);
    assert_eq!(fresh.latest_pending_approvals, 3);
    assert_eq!(fresh.latest_active_work_count, 4);
    assert!(fresh.pending_reconcile);

    // Non-navigation activate_control sets needs_host_refresh=true so reconcile uses refresh=true.
    let _ = fresh.apply_command_response(HomeCommandResponse {
        action: "activate_control".to_string(),
        accepted: true,
        revision: 5,
        snapshot: None,
        navigation: None,
        persisted: None,
        reason: None,
    });
    assert!(fresh.needs_host_refresh);
    assert!(fresh.pending_reconcile);
    let mut snap_v5 = load_home_snapshot_fixture();
    snap_v5.revision = 5;
    fresh.apply_snapshot_with_refresh(snap_v5.clone(), false);
    assert!(fresh.needs_host_refresh);
    assert!(fresh.pending_reconcile);
    fresh.apply_snapshot_with_refresh(snap_v5, true);
    assert!(!fresh.needs_host_refresh);
    assert!(!fresh.pending_reconcile);
}

#[test]
fn shell_router_switches_home_console_logs_routes_navigation_and_badges() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("palette");
    let snap = load_home_snapshot_fixture();

    let mut app = ShellAppState::new(NativeDestination::Console);
    // Switch Console -> Home via Ctrl+1: triggers initial HomeSnapshot.
    let to_home = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Home);
    assert_eq!(to_home, ShellUiIntent::HomeSnapshot { refresh: true });

    app.apply_home_snapshot(snap);
    // Global attention badge falls back to Home pending approvals when Console has none.
    assert_eq!(app.global_attention_badge().as_deref(), Some("1 attn"));

    // Logs error count stays subordinate to Home pending approvals.
    app.note_logs_changed(&LogsChangedEvent {
        revision: 2,
        total_buffered: 5,
        error_count: 4,
        paused: false,
        pending_while_paused: 0,
    });
    assert_eq!(app.global_attention_badge().as_deref(), Some("1 attn"));

    // Navigation payload targeting native "chat" with resume_local_conversation_id preserves
    // screen_context and stages pending_console_resume_conversation_id before Console hydrates.
    let mut ctx = Map::new();
    ctx.insert(
        "resume_local_conversation_id".to_string(),
        Value::String("conv-42".to_string()),
    );
    let nav_to_chat = HomeCommandResponse {
        action: "activate_primary".to_string(),
        accepted: true,
        revision: 2,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "chat".to_string(),
            screen_context: ctx,
        }),
        persisted: None,
        reason: None,
    };
    let intent = app.apply_home_command_response(nav_to_chat, &contract);
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(intent, ShellUiIntent::ConsoleSnapshot(_)));
    assert_eq!(
        app.pending_console_resume_conversation_id.as_deref(),
        Some("conv-42")
    );
    assert_eq!(
        app.last_navigation_context
            .as_ref()
            .and_then(|n| n.screen_context.get("resume_local_conversation_id"))
            .and_then(Value::as_str),
        Some("conv-42")
    );

    // Switch back to Home, test invalid target_route rejection, then unmigrated "settings".
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Home);
    let nav_invalid = HomeCommandResponse {
        action: "activate_primary".to_string(),
        accepted: true,
        revision: 2,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "library/notes!".to_string(),
            screen_context: Map::new(),
        }),
        persisted: None,
        reason: None,
    };
    assert_eq!(
        app.apply_home_command_response(nav_invalid, &contract),
        ShellUiIntent::None
    );
    assert!(app.home.notice.as_ref().is_some_and(|n| n.is_error));

    let nav_to_settings = HomeCommandResponse {
        action: "activate_primary".to_string(),
        accepted: true,
        revision: 3,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "settings".to_string(),
            screen_context: Map::new(),
        }),
        persisted: None,
        reason: None,
    };
    assert_eq!(
        app.apply_home_command_response(nav_to_settings, &contract),
        ShellUiIntent::UnmigratedDestination("settings".to_string())
    );

    // Handoff return from Console -> Home MUST request refresh: true (not stale cached snapshot!).
    app.active = NativeDestination::Console;
    let ret = ShellHandoffReturnedEvent {
        handoff_id: "ho-home-1".to_string(),
        return_destination: Some("home".to_string()),
        late_keys: Some(vec!["4".to_string()]),
        reason: Some("user_switched_destination".to_string()),
    };
    let outcome = app.apply_handoff_return(&ret, &contract);
    assert_eq!(app.active, NativeDestination::Home);
    assert!(app.home.needs_host_refresh);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::HomeSnapshot { refresh: true }));
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::HomeCommand(cmd)
            if cmd.action == "toggle_rail_section" && cmd.section_id.as_deref() == Some("details")
    )));

    // Render Home through unified render_shell_app and assert rendered content.
    let backend = TestBackend::new(110, 26);
    let mut terminal = Terminal::new(backend).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render shell app on home");
    let rendered = buffer_to_text(&terminal);
    assert!(
        rendered.contains("Approve repo patch"),
        "missing Home content:\n{rendered}"
    );
    assert!(
        rendered.contains("1 attn"),
        "missing global attention badge:\n{rendered}"
    );

    // When home_available=false (host has no HomeViewService), Ctrl+1 falls back to Textual handoff.
    app.active = NativeDestination::Console;
    app.home_available = false;
    assert_eq!(
        app.handle_key_event(
            KeyEvent::new(KeyCode::Char('1'), KeyModifiers::CONTROL),
            &contract,
        ),
        ShellUiIntent::UnmigratedDestination("home".to_string())
    );
    assert_eq!(app.active, NativeDestination::Console);
}
