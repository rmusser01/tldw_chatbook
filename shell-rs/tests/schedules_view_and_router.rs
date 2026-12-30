use ratatui::{
    backend::TestBackend,
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers},
    Terminal,
};
use serde_json::json;

use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{HomeCommandResponse, HomeNavigationPayload};
use tldw_shell::protocol::{ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::schedules_protocol::{
    ScheduleConflictDetailPayload, ScheduleConflictRowPayload, ScheduleResultDetailPayload,
    ScheduleResultRowPayload, SchedulesChangedEvent, SchedulesCommandRequest,
    SchedulesSnapshotResponse,
};
use tldw_shell::schedules_view::{
    render_schedules_view, SchedulesInputMode, SchedulesLayoutMode, SchedulesPaneFocus,
    SchedulesUiIntent, SchedulesViewState,
};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

const POPULATED_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/schedules/schedules_snapshot_response.json");

fn load_populated_snapshot() -> SchedulesSnapshotResponse {
    let msg: ControlMessage =
        serde_json::from_str(POPULATED_SNAPSHOT_JSON).expect("valid fixture json");
    SchedulesSnapshotResponse::from_control_message(&msg).expect("valid schedules snapshot")
}

fn buffer_to_string(terminal: &Terminal<TestBackend>) -> String {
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

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

#[test]
fn schedules_view_renders_across_sizes_and_sanitizes_ansi_osc_c1() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");

    let mut snap = load_populated_snapshot();
    // Inject ANSI CSI, OSC52, and C1 escape sequences into untrusted display fields.
    snap.queue_rows[0].title =
        "\x1b[31mMorning\x1b[0m \x1b]52;c;YWJj\x07\u{009B}32mBriefing".to_string();
    if let Some(detail) = snap.selected_queue_detail.as_mut() {
        detail.title = snap.queue_rows[0].title.clone();
        detail.body_text = "Line 1 \x1b[33mwarn\x1b[0m\nLine 2 \x1b]52;c;ZGVm\x07ok".to_string();
    }

    let mut state = SchedulesViewState::new();
    state.apply_snapshot(snap.clone());

    // 1. Wide Split layout (120x32)
    let mut wide = Terminal::new(TestBackend::new(120, 32)).expect("wide");
    wide.draw(|frame| render_schedules_view(&mut state, &contract, &palette, frame))
        .expect("draw wide");
    assert_eq!(state.last_layout_mode, SchedulesLayoutMode::Split);
    let wide_text = buffer_to_string(&wide);
    assert!(wide_text.contains("Morning"));
    assert!(wide_text.contains("Briefing"));
    assert!(wide_text.contains("Line 1 warn"));
    assert!(wide_text.contains("Line 2 ok"));
    assert!(!wide_text.contains('\x1b'));
    assert!(!wide_text.contains('\u{009B}'));
    assert!(!wide_text.contains("52;c;"));

    // 2. Medium Stacked layout (80x24)
    let mut medium = Terminal::new(TestBackend::new(80, 24)).expect("medium");
    medium
        .draw(|frame| render_schedules_view(&mut state, &contract, &palette, frame))
        .expect("draw medium");
    assert_eq!(state.last_layout_mode, SchedulesLayoutMode::Stacked);

    // 3. Narrow/Short ListOnly layout (64x14) snaps focus from Inspector -> List.
    state.focus = SchedulesPaneFocus::Inspector;
    let mut narrow = Terminal::new(TestBackend::new(64, 14)).expect("narrow");
    narrow
        .draw(|frame| render_schedules_view(&mut state, &contract, &palette, frame))
        .expect("draw narrow");
    assert_eq!(state.last_layout_mode, SchedulesLayoutMode::ListOnly);
    assert_eq!(state.focus, SchedulesPaneFocus::List);

    // 4. Render Results and Conflicts views cleanly as well.
    let mut res_snap = load_populated_snapshot();
    res_snap.view = "results".to_string();
    res_snap.selected_row_id = "res-1".to_string();
    res_snap.selected_queue_detail = None;
    res_snap.total_results_count = 1;
    res_snap.unread_results_count = 1;
    res_snap.result_rows = vec![ScheduleResultRowPayload {
        result_id: "res-1".to_string(),
        definition_id: "def-1".to_string(),
        definition_name: "Weekly Digest".to_string(),
        kind: "finding".to_string(),
        title: "Digest \x1b[31mReady\x1b[0m".to_string(),
        summary: "Summary text".to_string(),
        review_state: "unread".to_string(),
        owner_label: "Local".to_string(),
        created_at: "2026-12-30 10:00".to_string(),
        source_ref_count: 1,
    }];
    res_snap.selected_result_detail = Some(ScheduleResultDetailPayload {
        result_id: "res-1".to_string(),
        definition_id: "def-1".to_string(),
        definition_name: "Weekly Digest".to_string(),
        run_id: "run-1".to_string(),
        kind: "finding".to_string(),
        title: "Digest Ready".to_string(),
        summary: "Summary text".to_string(),
        answer_text: "Detailed synthesis \x1b[35mans\x1b[0m".to_string(),
        review_state: "unread".to_string(),
        review_note: String::new(),
        owner_label: "Local".to_string(),
        created_at: "2026-12-30 10:00".to_string(),
        source_refs: vec!["Paper A".to_string()],
    });
    res_snap.revision += 1;
    state.apply_snapshot(res_snap);
    wide.draw(|frame| render_schedules_view(&mut state, &contract, &palette, frame))
        .expect("draw results");
    let res_text = buffer_to_string(&wide);
    assert!(res_text.contains("Digest Ready"));
    assert!(res_text.contains("Detailed synthesis ans"));
    assert!(!res_text.contains('\x1b'));

    let mut conf_snap = load_populated_snapshot();
    conf_snap.view = "conflicts".to_string();
    conf_snap.selected_row_id = "conf-1".to_string();
    conf_snap.selected_queue_detail = None;
    conf_snap.open_conflicts_count = 1;
    conf_snap.conflict_rows = vec![ScheduleConflictRowPayload {
        conflict_id: "conf-1".to_string(),
        entity_kind: "reminder".to_string(),
        entity_id: "rem-1".to_string(),
        title: "Conflict item".to_string(),
        owner_label: "Server srv-1".to_string(),
        local_updated_at: "2026-12-30 10:01".to_string(),
        server_updated_at: "2026-12-30 10:02".to_string(),
        summary: "Both modified".to_string(),
        retry_count: 1,
    }];
    conf_snap.selected_conflict_detail = Some(ScheduleConflictDetailPayload {
        conflict_id: "conf-1".to_string(),
        entity_kind: "reminder".to_string(),
        entity_id: "rem-1".to_string(),
        title: "Conflict item".to_string(),
        owner_label: "Server srv-1".to_string(),
        local_updated_at: "2026-12-30 10:01".to_string(),
        server_updated_at: "2026-12-30 10:02".to_string(),
        summary: "Both modified".to_string(),
        local_excerpt: "local_title: Morning".to_string(),
        server_excerpt: "server_title: Evening".to_string(),
        retry_count: 1,
    });
    conf_snap.revision += 2;
    state.apply_snapshot(conf_snap);
    wide.draw(|frame| render_schedules_view(&mut state, &contract, &palette, frame))
        .expect("draw conflicts");
    let conf_text = buffer_to_string(&wide);
    assert!(conf_text.contains("Conflict item"));
    assert!(conf_text.contains("local_title: Morning"));
    assert!(conf_text.contains("server_title: Evening"));
}

#[test]
fn schedules_view_navigation_chips_filter_create_delete_and_actions() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut snap = load_populated_snapshot();
    // Ensure all actions are enabled for command emission testing.
    if let Some(detail) = snap.selected_queue_detail.as_mut() {
        detail.can_toggle = true;
        detail.can_run_now = true;
        detail.can_delete = true;
        detail.can_duplicate = true;
    }
    snap.capabilities.can_create_reminder = true;
    snap.capabilities.can_sync = true;

    let mut state = SchedulesViewState::new();
    state.apply_snapshot(snap.clone());

    // View switching 1/2/3
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('2')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_view("results")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('3')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_view("conflicts")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('1')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_view("queue")))
    );

    // Chip cycling
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('c')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_chip("active")))
    );

    // Move selection j/k
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('j')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::move_selection("down")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('k')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::move_selection("up")))
    );

    // Filter edit flow
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('/')), &contract),
        SchedulesUiIntent::None
    );
    assert_eq!(state.mode, SchedulesInputMode::FilterEdit);
    for ch in "brief".chars() {
        let _ = state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_filter("brief")))
    );
    assert_eq!(state.mode, SchedulesInputMode::Normal);

    // Inline quick-create reminder with Title | cron
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('n')), &contract),
        SchedulesUiIntent::None
    );
    for ch in "Standup | 0 10 * * *".chars() {
        let _ = state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::create_reminder(
            "Standup",
            Some("recurring".to_string()),
            Some("0 10 * * *".to_string()),
            None,
        )))
    );

    // Queue actions: toggle, run_now, duplicate, sync_now, delete confirm
    let sel_id = snap.selected_row_id.clone();
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('p')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::toggle_enabled(
            sel_id.clone()
        )))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('g')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::run_now(sel_id.clone())))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('d')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::duplicate_row(
            sel_id.clone()
        )))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('s')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::simple("sync_now")))
    );

    // Delete confirmation prompt -> confirm 'y'
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('x')), &contract),
        SchedulesUiIntent::None
    );
    assert!(matches!(
        state.mode,
        SchedulesInputMode::ConfirmDelete { .. }
    ));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::delete_reminder(sel_id)))
    );
    assert_eq!(state.mode, SchedulesInputMode::Normal);

    // Tab switches to Inspector and j/k scrolls inspector locally without RPC.
    let _ = state.handle_key_event(key(KeyCode::Tab), &contract);
    assert_eq!(state.focus, SchedulesPaneFocus::Inspector);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('j')), &contract),
        SchedulesUiIntent::None
    );
    assert_eq!(state.inspector_scroll, 1);
}

#[test]
fn schedules_view_handles_release_ctrl_c_reconcile_monotonicity_and_stale_modes() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut snap = load_populated_snapshot();
    snap.revision = 10;
    let mut state = SchedulesViewState::new();
    state.apply_snapshot(snap.clone());

    // KeyEventKind::Release is ignored.
    let release_q = KeyEvent {
        code: KeyCode::Char('q'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: KeyEventState::NONE,
    };
    assert_eq!(
        state.handle_key_event(release_q, &contract),
        SchedulesUiIntent::None
    );

    // Ctrl+C quits even during FilterEdit.
    let _ = state.handle_key_event(key(KeyCode::Char('/')), &contract);
    assert_eq!(state.mode, SchedulesInputMode::FilterEdit);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract
        ),
        SchedulesUiIntent::Quit
    );

    // Background schedules.changed ahead of rendered snapshot keeps pending_reconcile true
    // even when an older snapshot arrives.
    let evt = SchedulesChangedEvent {
        revision: 15,
        view: "queue".to_string(),
        active_count: 2,
        unread_results_count: 1,
        open_conflicts_count: 0,
        liveness_state: "live".to_string(),
    };
    assert!(state.note_changed_event(&evt));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 15);

    let mut stale = snap.clone();
    stale.revision = 9;
    state.apply_snapshot(stale);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 10);
    assert!(state.pending_reconcile);

    // Entering ConfirmDelete on row 0 is auto-cleared if a newer snapshot removes that row.
    state.mode = SchedulesInputMode::ConfirmDelete {
        row_id: snap.selected_row_id.clone(),
        title: "Old".to_string(),
        action_label: "Delete".to_string(),
    };
    let mut newer = snap;
    newer.revision = 15;
    newer.queue_rows.clear();
    newer.selected_row_id.clear();
    newer.selected_queue_detail = None;
    newer.total_queue_count = 0;
    newer.active_count = 0;
    newer.paused_count = 0;
    newer.completed_count = 0;
    state.apply_snapshot(newer);
    assert_eq!(state.mode, SchedulesInputMode::Normal);
    assert!(!state.pending_reconcile);
}

#[test]
fn shell_router_switches_schedules_via_ctrl_7_routes_home_deep_link_and_handles_availability() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Ctrl+7 switches Console -> Schedules and requests initial refresh snapshot.
    let intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('7'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Schedules);
    assert_eq!(intent, ShellUiIntent::SchedulesSnapshot { refresh: true });

    let snap = load_populated_snapshot();
    app.apply_schedules_snapshot_with_refresh(snap, true);
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render shell app on schedules");
    let rendered = buffer_to_string(&terminal);
    assert!(rendered.contains("Schedules"));

    // 2. Home deep-link with task_id routes to Schedules via apply_nav_context command.
    app.active = NativeDestination::Home;
    let mut screen_context = serde_json::Map::new();
    screen_context.insert("task_id".to_string(), json!("rem-42"));
    screen_context.insert("view".to_string(), json!("queue"));
    let home_resp = HomeCommandResponse {
        action: "open_item".to_string(),
        accepted: true,
        revision: 2,
        persisted: Some(false),
        reason: None,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "schedules".to_string(),
            screen_context,
        }),
    };
    let follow = app.apply_home_command_response(home_resp, &contract);
    assert_eq!(app.active, NativeDestination::Schedules);
    assert_eq!(
        follow,
        ShellUiIntent::SchedulesCommand(Box::new(SchedulesCommandRequest::apply_nav_context(
            Some("rem-42".to_string()),
            Some("queue".to_string()),
        )))
    );

    // 3. When schedules_available == false, Ctrl+7 falls back to Textual handoff.
    app.active = NativeDestination::Console;
    app.schedules_available = false;
    let fallback = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('7'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    assert_eq!(
        fallback,
        ShellUiIntent::UnmigratedDestination("schedules".to_string())
    );

    // 4. apply_handoff_return marks schedules stale and honors return_destination when available.
    app.schedules_available = true;
    let ret = ShellHandoffReturnedEvent {
        handoff_id: "ho-1".to_string(),
        return_destination: Some("schedules".to_string()),
        late_keys: None,
        reason: Some("user_switched_destination".to_string()),
    };
    let outcome = app.apply_handoff_return(&ret, &contract);
    assert_eq!(app.active, NativeDestination::Schedules);
    assert!(app.schedules.pending_reconcile);
    assert!(app.schedules.needs_host_refresh);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::SchedulesSnapshot { refresh: true }));
}

#[test]
fn schedules_view_r1_regressions_validation_reconcile_footer_focus_and_unicode() {
    use tldw_shell::logs_view::TransientNotice;
    use tldw_shell::schedules_protocol::{
        ScheduleIncidentSummaryPayload, SchedulesCommandResponse,
    };

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");

    // 1. Notice renders even when snapshot is None (Important #4) + tiny terminal render (Minor #6)
    let mut empty_state = SchedulesViewState::new();
    empty_state.notice = Some(TransientNotice::error("Initial snapshot failed: timeout"));
    let mut term = Terminal::new(TestBackend::new(110, 24)).expect("term");
    term.draw(|f| render_schedules_view(&mut empty_state, &contract, &palette, f))
        .expect("draw none snapshot with notice");
    let empty_buf = buffer_to_string(&term);
    assert!(empty_buf.contains("Initial snapshot failed: timeout"));

    let mut tiny = Terminal::new(TestBackend::new(11, 4)).expect("tiny");
    tiny.draw(|f| render_schedules_view(&mut empty_state, &contract, &palette, f))
        .expect("draw tiny");

    // 2. NewReminder > 128-byte cron preserves draft and refuses wire-invalid command (Important #1)
    let mut snap = load_populated_snapshot();
    snap.capabilities.can_create_reminder = true;
    snap.capabilities.can_sync = false;
    snap.filter_text = "daily".to_string();
    if let Some(detail) = snap.selected_queue_detail.as_mut() {
        detail.can_run_now = false;
        detail.can_toggle = true;
        detail.can_delete = true;
        detail.open_incidents = vec![ScheduleIncidentSummaryPayload {
            incident_id: 77,
            severity: "error".to_string(),
            summary: "Cron timeout".to_string(),
            created_at: "2026-12-30 11:00".to_string(),
            acknowledged: false,
        }];
    }
    let mut state = SchedulesViewState::new();
    state.apply_snapshot(snap.clone());

    let _ = state.handle_key_event(key(KeyCode::Char('n')), &contract);
    let oversized = format!("Check | {}", "x".repeat(129));
    state.mode = SchedulesInputMode::NewReminder {
        draft: oversized.clone(),
    };
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        SchedulesUiIntent::None
    );
    // Draft is preserved and error notice surfaced.
    assert_eq!(
        state.mode,
        SchedulesInputMode::NewReminder { draft: oversized }
    );
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| n.is_error && n.text.contains("128-byte")));

    // NewReminder cancels if can_create_reminder flips false on background snapshot.
    let mut no_create = snap.clone();
    no_create.revision += 1;
    no_create.capabilities.can_create_reminder = false;
    state.apply_snapshot(no_create.clone());
    assert_eq!(state.mode, SchedulesInputMode::Normal);

    // 3. apply_nav_context clears needs_host_refresh; declined snapshot-less response with
    // advancing revision marks pending_reconcile = true (Important #2).
    state.needs_host_refresh = true;
    let mut nav_snap = no_create.clone();
    nav_snap.revision += 1;
    state.apply_command_response(SchedulesCommandResponse {
        action: "apply_nav_context".to_string(),
        accepted: true,
        revision: nav_snap.revision,
        status: "ok".to_string(),
        message: "Focused.".to_string(),
        severity: "information".to_string(),
        reason: None,
        snapshot: Some(nav_snap.clone()),
    });
    assert!(!state.needs_host_refresh);
    assert!(!state.pending_reconcile);

    state.apply_command_response(SchedulesCommandResponse {
        action: "run_now".to_string(),
        accepted: false,
        revision: nav_snap.revision + 5,
        status: "declined".to_string(),
        message: "Run refused".to_string(),
        severity: "warning".to_string(),
        reason: Some("run_refused".to_string()),
        snapshot: None,
    });
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, nav_snap.revision + 5);

    // 4. Modifier guards + Esc returns Inspector -> List before clearing filters (Important #5).
    state.focus = SchedulesPaneFocus::Inspector;
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Esc, KeyModifiers::ALT), &contract),
        SchedulesUiIntent::None
    );
    assert_eq!(state.focus, SchedulesPaneFocus::Inspector);
    assert_eq!(
        state.handle_key_event(KeyEvent::new(KeyCode::Up, KeyModifiers::CONTROL), &contract),
        SchedulesUiIntent::None
    );
    // Plain Esc in Inspector returns focus to List without clearing filters!
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc), &contract),
        SchedulesUiIntent::None
    );
    assert_eq!(state.focus, SchedulesPaneFocus::List);
    // Plain Esc in List with active filter emits clear_filters.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::simple("clear_filters")))
    );

    // Acknowledge incident ('i') emits acknowledge_incident(77).
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('i')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::acknowledge_incident(77)))
    );

    // 5. ADR-299 dynamic footer truthfulness (Important #3):
    // In Queue with can_run_now=false and can_create_reminder=false, footer omits "g Run" and "n New",
    // includes "i Ack", and does not duplicate "q Quit".
    term.draw(|f| render_schedules_view(&mut state, &contract, &palette, f))
        .expect("draw queue footer");
    let queue_buf = buffer_to_string(&term);
    let queue_footer = queue_buf.lines().last().unwrap_or("");
    assert!(!queue_footer.contains("g Run"), "footer: {queue_footer}");
    assert!(!queue_footer.contains("n New"), "footer: {queue_footer}");
    assert!(queue_footer.contains("i Ack"), "footer: {queue_footer}");
    assert!(!queue_footer.contains("q Quit"), "footer: {queue_footer}");

    // In Conflicts with can_sync=false, footer omits "s Sync" and "/ Filter", and '/' shows notice.
    let mut conf_snap = nav_snap.clone();
    conf_snap.revision = state.latest_known_revision + 1;
    conf_snap.view = "conflicts".to_string();
    conf_snap.selected_row_id.clear();
    conf_snap.selected_queue_detail = None;
    conf_snap.capabilities.can_sync = false;
    state.apply_snapshot(conf_snap);
    term.draw(|f| render_schedules_view(&mut state, &contract, &palette, f))
        .expect("draw conflicts footer");
    let conf_footer = buffer_to_string(&term)
        .lines()
        .last()
        .unwrap_or("")
        .to_string();
    assert!(!conf_footer.contains("s Sync"), "footer: {conf_footer}");
    assert!(!conf_footer.contains("/ Filter"), "footer: {conf_footer}");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('/')), &contract),
        SchedulesUiIntent::None
    );
    assert_eq!(state.mode, SchedulesInputMode::Normal);

    // 6. Results actions ('m', Enter, 'x') + wide-Unicode CJK/emoji rendering (Minor #2/#6).
    let mut res_snap = load_populated_snapshot();
    res_snap.revision = state.latest_known_revision + 2;
    res_snap.view = "results".to_string();
    res_snap.selected_row_id = "res-uni".to_string();
    res_snap.selected_queue_detail = None;
    res_snap.total_results_count = 1;
    res_snap.unread_results_count = 1;
    res_snap.result_rows = vec![ScheduleResultRowPayload {
        result_id: "res-uni".to_string(),
        definition_id: "def-1".to_string(),
        definition_name: "週次レポート 🌍".to_string(),
        kind: "finding".to_string(),
        title: "日本語タイトル 🚀 結果確認".to_string(),
        summary: "Summary".to_string(),
        review_state: "unread".to_string(),
        owner_label: "Local".to_string(),
        created_at: "2026-12-30 10:00".to_string(),
        source_ref_count: 0,
    }];
    res_snap.selected_result_detail = Some(ScheduleResultDetailPayload {
        result_id: "res-uni".to_string(),
        definition_id: "def-1".to_string(),
        definition_name: "週次レポート 🌍".to_string(),
        run_id: "run-1".to_string(),
        kind: "finding".to_string(),
        title: "日本語タイトル 🚀 結果確認".to_string(),
        summary: "Summary".to_string(),
        answer_text: "長文テスト日本語テキストが折り返されることを確認します。".to_string(),
        review_state: "unread".to_string(),
        review_note: "First line\nSecond line".to_string(),
        owner_label: "Local".to_string(),
        created_at: "2026-12-30 10:00".to_string(),
        source_refs: vec![],
    });
    state.apply_snapshot(res_snap);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('m')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::review_result(
            "res-uni", "read"
        )))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::review_result(
            "res-uni", "read"
        )))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('x')), &contract),
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::review_result(
            "res-uni",
            "dismissed"
        )))
    );
    let mut narrow_uni = Terminal::new(TestBackend::new(40, 32)).expect("narrow uni");
    narrow_uni
        .draw(|f| render_schedules_view(&mut state, &contract, &palette, f))
        .expect("draw wide unicode narrow");
    let uni_buf = buffer_to_string(&narrow_uni);
    assert!(uni_buf.contains("First line"));
    assert!(uni_buf.contains("Second line"));
}
