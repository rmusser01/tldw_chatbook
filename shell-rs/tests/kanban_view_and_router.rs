use std::fs;
use std::path::PathBuf;

use ratatui::{
    backend::TestBackend,
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers},
    Terminal,
};
use serde_json::{json, Map};
use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{HomeCommandResponse, HomeNavigationPayload};
use tldw_shell::kanban_protocol::{
    KanbanCardSummaryPayload, KanbanChangedEvent, KanbanChecklistItemPayload, KanbanCommandRequest,
    KanbanCommandResponse, KanbanSnapshotResponse,
};
use tldw_shell::kanban_view::{
    kanban_layout_mode, render_kanban_view, KanbanInputMode, KanbanLayoutMode, KanbanPaneFocus,
    KanbanUiIntent, KanbanViewState,
};
use tldw_shell::logs_view::TransientNotice;
use tldw_shell::protocol::{ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

fn load_kanban_fixture() -> KanbanSnapshotResponse {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests/fixtures/protocol/kanban/kanban_snapshot_response.json");
    let raw = fs::read_to_string(path).expect("read kanban snapshot fixture");
    let msg: ControlMessage = serde_json::from_str(&raw).expect("parse fixture");
    KanbanSnapshotResponse::from_control_message(&msg).expect("valid fixture snapshot")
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

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn shift_key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::SHIFT)
}

fn ctrl_key(ch: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(ch), KeyModifiers::CONTROL)
}

#[test]
fn kanban_view_navigation_filter_board_switch_create_checklist_and_monotonicity() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut state = KanbanViewState::new();
    let snap = load_kanban_fixture();
    let base_rev = snap.revision;
    state.apply_snapshot(snap.clone());
    assert_eq!(state.latest_known_revision, base_rev);

    // Stale snapshot is ignored
    let mut stale = snap.clone();
    stale.revision = base_rev.saturating_sub(1);
    stale.board_name = "STALE".into();
    state.apply_snapshot(stale);
    assert_eq!(state.snapshot.as_ref().unwrap().board_name, "Personal");

    // Advancing kanban.changed marks pending_reconcile; stale changed is ignored
    assert!(!state.note_changed_event(&KanbanChangedEvent {
        revision: base_rev,
        active_board_key: "local:1".into(),
        board_count: 2,
        column_count: 3,
        visible_card_count: 3,
        read_only: false,
    }));
    assert!(!state.pending_reconcile);
    assert!(state.note_changed_event(&KanbanChangedEvent {
        revision: base_rev + 1,
        active_board_key: "local:1".into(),
        board_count: 2,
        column_count: 3,
        visible_card_count: 3,
        read_only: false,
    }));
    assert!(state.pending_reconcile);

    // h/l/j/k emit move_selection
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('h')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection("left")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('l')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection("right")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('j')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection("down")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('k')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection("up")))
    );

    // Shift+H / Shift+L / Shift+K / Shift+J emit move/reorder
    assert_eq!(
        state.handle_key_event(shift_key(KeyCode::Char('L')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_card_relative("101", 1)))
    );
    assert_eq!(
        state.handle_key_event(shift_key(KeyCode::Char('H')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_card_relative(
            "101", -1
        )))
    );
    assert_eq!(
        state.handle_key_event(shift_key(KeyCode::Char('K')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::reorder_card("101", -1)))
    );
    assert_eq!(
        state.handle_key_event(shift_key(KeyCode::Char('J')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::reorder_card("101", 1)))
    );

    // x toggles checklist item 0 (checked=true -> false)
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('x')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::toggle_checklist_item(
            "101", "cl-1", "item-1", false
        )))
    );

    // `/` filter edit does NOT shadow Ctrl+2 global shell hotkey (ADR-299)
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('/')), &contract),
        KanbanUiIntent::None
    );
    assert_eq!(state.mode, KanbanInputMode::FilterEdit);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('a')), &contract),
        KanbanUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(ctrl_key('2'), &contract),
        KanbanUiIntent::SwitchDestination("console".into())
    );
    assert_eq!(state.mode, KanbanInputMode::Normal);

    // `/` filter submit sends set_filter
    state.handle_key_event(key(KeyCode::Char('/')), &contract);
    for ch in "bug".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::set_filter(
            Some("bug".into()),
            None,
            None
        )))
    );

    // `b` board switcher cycles to board 1 and submits select_board
    state.handle_key_event(key(KeyCode::Char('b')), &contract);
    assert_eq!(
        state.mode,
        KanbanInputMode::BoardSwitch { selected_index: 0 }
    );
    state.handle_key_event(key(KeyCode::Char('j')), &contract);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::select_board(
            "backlog_md:/projects/chatbook"
        )))
    );

    // `n` inline card creation submits create_card in selected column ("Doing")
    state.handle_key_event(key(KeyCode::Char('n')), &contract);
    for ch in "Ship F9".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::create_card(
            "Ship F9",
            Some("Doing".into())
        )))
    );

    // `a` confirm archive -> `y` sends archive_card; `d` confirm delete -> `n` cancels
    state.handle_key_event(key(KeyCode::Char('a')), &contract);
    assert!(matches!(state.mode, KanbanInputMode::ConfirmArchive { .. }));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::archive_card("101")))
    );
    state.handle_key_event(key(KeyCode::Char('d')), &contract);
    assert!(matches!(state.mode, KanbanInputMode::ConfirmDelete { .. }));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('n')), &contract),
        KanbanUiIntent::None
    );
    assert_eq!(state.mode, KanbanInputMode::Normal);
}

#[test]
fn kanban_view_renders_across_sizes_sanitizes_ansi_and_tracks_column_scroll() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut snap = load_kanban_fixture();

    // Populate 25 cards in "Doing" and select the last card to verify column_scroll follows selection.
    let mut doing_cards = Vec::new();
    for i in 0..25 {
        doing_cards.push(KanbanCardSummaryPayload {
            card_id: format!("c-{i}"),
            display_id: format!("#{i}"),
            title: format!("Card {i} title"),
            status: "Doing".into(),
            priority: "high".into(),
            due_date: String::new(),
            labels: vec!["ratatui".into()],
            assignees: vec![],
            milestone: String::new(),
            checklist_done: 0,
            checklist_total: 0,
            details_loaded: true,
        });
    }
    // Inject real CSI, OSC 52, and C1 escape payloads into every rendered text surface.
    snap.board_name = "Personal\x1b[31mRED\x1b[0m".into();
    snap.status_line = "Ready \x1b]52;c;ZGF0YQ==\x07 status".into();
    snap.columns[1].cards = doing_cards;
    snap.columns[1].cards[24].title = "Card 24 \x1b[31mCSI\x1b[0m \u{009b}32mC1".into();
    snap.columns[1].cards[24].labels = vec!["ratatui\x1b[1m".into()];
    snap.columns[1].visible_count = 25;
    snap.columns[1].total_count = 25;
    snap.selected_column = "Doing".into();
    snap.selected_card_id = "c-24".into();
    if let Some(detail) = snap.selected_card.as_mut() {
        detail.card_id = "c-24".into();
        detail.display_id = "#24".into();
        detail.title = "Card 24 \x1b[31mCSI\x1b[0m".into();
        detail.labels = vec!["lbl\x1b]52;c;YWJj\x07ok".into()];
        detail.description =
            "Safe line 1 \x1b[33mWARN\x1b[0m\nSafe line 2 \x1b]0;pwn\x07\n\u{009b}31mC1Desc".into();
        detail.checklists = vec![KanbanChecklistItemPayload {
            checklist_id: "cl-1".into(),
            checklist_name: "AC".into(),
            item_id: "it-1".into(),
            text: "Check \x1b[32mOK\x1b[0m".into(),
            checked: false,
        }];
        detail.checklist_total = 1;
        detail.checklist_done = 0;
    }

    let mut state = KanbanViewState::new();
    state.apply_snapshot(snap);
    state.notice = Some(TransientNotice::info("Notice \x1b[31mALERT\x1b[0m"));
    // Unapplied filter_draft must NOT appear in toolbar when not editing
    state.filter_draft = "UNAPPLIED_DRAFT".into();

    for (w, h, expected_mode) in [
        (110, 28, KanbanLayoutMode::BoardAndInspector),
        (80, 24, KanbanLayoutMode::Stacked),
        (60, 14, KanbanLayoutMode::BoardOnly),
        (10, 4, KanbanLayoutMode::BoardOnly),
    ] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("terminal");
        terminal
            .draw(|frame| render_kanban_view(&mut state, &contract, &palette, frame))
            .expect("draw");
        let rendered = buffer_text(&terminal);
        assert!(!rendered.contains('\x1b'), "no raw ESC at {w}x{h}");
        assert!(!rendered.contains('\x07'), "no raw BEL at {w}x{h}");
        assert!(!rendered.contains('\u{009b}'), "no raw C1 CSI at {w}x{h}");
        if w >= 60 {
            assert_eq!(state.last_layout_mode, expected_mode);
            assert!(
                !rendered.contains("UNAPPLIED_DRAFT"),
                "toolbar must show authoritative snapshot.filter_text when not editing"
            );
            assert!(
                rendered.contains("PersonalRED"),
                "sanitized printable board_name must survive at {w}x{h}:\n{rendered}"
            );
            assert!(
                rendered.contains("#24"),
                "selected bottom card #24 must scroll into view at {w}x{h}"
            );
            assert!(
                state.column_scroll.get("Doing").copied().unwrap_or(0) > 0,
                "column_scroll must advance to follow bottom card at {w}x{h}"
            );
        }
    }
    assert_eq!(kanban_layout_mode(60, 14), KanbanLayoutMode::BoardOnly);
    // Shrinking into BoardOnly snaps Inspector focus back to Board
    state.focus = KanbanPaneFocus::Inspector;
    state.snap_focus_for_layout(KanbanLayoutMode::BoardOnly);
    assert_eq!(state.focus, KanbanPaneFocus::Board);
}

#[test]
fn shell_router_switches_kanban_via_f9_routes_home_deep_link_and_handles_availability() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);
    app.apply_kanban_snapshot(load_kanban_fixture());

    // F9 switches natively to Kanban when kanban_available == true
    let intent = app.handle_key_event(key(KeyCode::F(9)), &contract);
    assert_eq!(app.active, NativeDestination::Kanban);
    assert_eq!(intent, ShellUiIntent::None);

    // Render unified shell on Kanban
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("draw shell on Kanban");
    assert!(buffer_text(&terminal).contains("Personal"));

    // Home -> Kanban deep-link with screen_context routes natively via apply_nav_context
    app.active = NativeDestination::Home;
    let mut ctx = Map::new();
    ctx.insert("kanban_board_key".into(), json!("local:1"));
    ctx.insert("kanban_column".into(), json!("Doing"));
    ctx.insert("kanban_card_id".into(), json!("101"));
    let home_resp = HomeCommandResponse {
        action: "activate_control".into(),
        accepted: true,
        persisted: None,
        revision: 2,
        reason: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "kanban".into(),
            screen_context: ctx,
        }),
        snapshot: None,
    };
    let nav_intent = app.apply_home_command_response(home_resp, &contract);
    assert_eq!(app.active, NativeDestination::Kanban);
    assert_eq!(
        nav_intent,
        ShellUiIntent::KanbanCommand(Box::new(KanbanCommandRequest::apply_nav_context(
            Some("local:1".into()),
            Some("Doing".into()),
            Some("101".into()),
        )))
    );

    // When kanban_available == false, F9 falls back to Textual handoff
    app.active = NativeDestination::Console;
    app.kanban_available = false;
    let fallback = app.handle_key_event(key(KeyCode::F(9)), &contract);
    assert_eq!(
        fallback,
        ShellUiIntent::UnmigratedDestination("kanban".into())
    );
    assert_eq!(app.active, NativeDestination::Console);

    // apply_handoff_return targeting kanban refreshes Kanban when available
    app.kanban_available = true;
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-1".into(),
            return_destination: Some("kanban".into()),
            late_keys: None,
            reason: None,
        },
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Kanban);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::KanbanSnapshot { refresh: true }));
}

#[test]
fn kanban_view_handles_release_ctrl_c_reconcile_monotonicity_and_stale_modes() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut state = KanbanViewState::new();
    let snap = load_kanban_fixture();
    let base_rev = snap.revision;
    state.apply_snapshot(snap.clone());

    // 1. KeyEventKind::Release is ignored even in ConfirmDelete mode.
    state.handle_key_event(key(KeyCode::Char('d')), &contract);
    assert!(matches!(state.mode, KanbanInputMode::ConfirmDelete { .. }));
    let release_d = KeyEvent {
        code: KeyCode::Char('d'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: KeyEventState::NONE,
    };
    assert_eq!(
        state.handle_key_event(release_d, &contract),
        KanbanUiIntent::None
    );
    assert!(
        matches!(state.mode, KanbanInputMode::ConfirmDelete { .. }),
        "KeyEventKind::Release must not cancel confirmation"
    );

    // 2. Ctrl+Y does NOT confirm permanent deletion.
    assert_eq!(
        state.handle_key_event(ctrl_key('y'), &contract),
        KanbanUiIntent::None
    );
    assert_eq!(state.mode, KanbanInputMode::Normal);

    // 3. Ctrl+C quits; F9 while already on Kanban returns None (no redundant SwitchDestination).
    assert_eq!(
        state.handle_key_event(ctrl_key('c'), &contract),
        KanbanUiIntent::Quit
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::F(9)), &contract),
        KanbanUiIntent::None
    );

    // 4. Higher-revision kanban.changed survives an in-flight older snapshot.
    assert!(state.note_changed_event(&KanbanChangedEvent {
        revision: base_rev + 2,
        active_board_key: "local:1".into(),
        board_count: 2,
        column_count: 3,
        visible_card_count: 3,
        read_only: false,
    }));
    let mut mid_snap = snap.clone();
    mid_snap.revision = base_rev + 1;
    state.apply_snapshot(mid_snap);
    assert!(
        state.pending_reconcile,
        "older in-flight snapshot must not clear pending_reconcile for rev+2"
    );

    // 5. needs_host_refresh survives a non-refresh snapshot and clears on refresh=true.
    state.needs_host_refresh = true;
    let mut rev2_snap = snap.clone();
    rev2_snap.revision = base_rev + 2;
    state.apply_snapshot_with_refresh(rev2_snap.clone(), false);
    assert!(state.needs_host_refresh);
    assert!(state.pending_reconcile);
    state.apply_snapshot_with_refresh(rev2_snap.clone(), true);
    assert!(!state.needs_host_refresh);
    assert!(!state.pending_reconcile);

    // 6. Snapshot-less higher-revision command response sets pending_reconcile;
    // declined command response surfaces reason as an error notice.
    state.apply_command_response(KanbanCommandResponse {
        action: "move_card_relative".into(),
        status: "declined".into(),
        accepted: false,
        revision: base_rev + 3,
        message: String::new(),
        severity: "warning".into(),
        reason: Some("board_read_only".into()),
        snapshot: None,
    });
    assert!(state.pending_reconcile);
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| n.is_error && n.text == "board_read_only"));

    // 7. Background snapshot shrinking boards / flipping read_only clamps & resets modes,
    // and read-only footer omits mutation hints (ADR-299).
    state.mode = KanbanInputMode::BoardSwitch { selected_index: 5 };
    let mut ro_snap = snap.clone();
    ro_snap.revision = base_rev + 4;
    ro_snap.boards.truncate(1);
    ro_snap.capabilities.read_only = true;
    state.apply_snapshot(ro_snap.clone());
    assert_eq!(
        state.mode,
        KanbanInputMode::BoardSwitch { selected_index: 0 }
    );
    state.mode = KanbanInputMode::ConfirmArchive {
        card_id: "101".into(),
        display_id: "#101".into(),
    };
    state.apply_snapshot(ro_snap);
    assert_eq!(state.mode, KanbanInputMode::Normal);

    let mut terminal = Terminal::new(TestBackend::new(110, 24)).expect("terminal");
    terminal
        .draw(|frame| render_kanban_view(&mut state, &contract, &palette, frame))
        .expect("draw read-only");
    let ro_rendered = buffer_text(&terminal);
    assert!(
        !ro_rendered.contains("H/L Move") && !ro_rendered.contains("n New"),
        "read-only footer must not advertise disabled mutations:\n{ro_rendered}"
    );
}
