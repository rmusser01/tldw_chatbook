use std::collections::BTreeMap;
use std::time::Instant;

use ratatui::{
    backend::TestBackend,
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers},
    Terminal,
};

use tldw_shell::calendar_protocol::{
    CalendarChangedEvent, CalendarCommandRequest, CalendarCommandResponse,
    CalendarDayBucketPayload, CalendarExternalAccountRowPayload, CalendarExternalBindingRowPayload,
    CalendarNavigationTargetPayload, CalendarSnapshotResponse,
};
use tldw_shell::calendar_view::{
    render_calendar_view, CalendarInputMode, CalendarLayoutMode, CalendarUiIntent,
    CalendarViewState,
};
use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{HomeCommandResponse, HomeNavigationPayload};
use tldw_shell::protocol::ControlMessage;
use tldw_shell::schedules_protocol::SchedulesCommandRequest;
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

const CALENDAR_SNAP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_snapshot_response.json");

fn load_fixture_snapshot() -> CalendarSnapshotResponse {
    let msg: ControlMessage = serde_json::from_str(CALENDAR_SNAP_JSON).expect("parse fixture");
    CalendarSnapshotResponse::from_control_message(&msg).expect("validate fixture")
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

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

#[test]
fn calendar_view_switches_all_six_views_steps_windows_and_gates_month_enter() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = CalendarViewState::new();
    let mut snap = load_fixture_snapshot();
    state.apply_snapshot(snap.clone());

    // View tabs 1..6 (already on agenda, so '1' is a no-op; 2..6 emit set_view)
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('1')), &contract, now),
        CalendarUiIntent::None
    );
    for (ch, expected) in [
        ('2', "week"),
        ('3', "sync"),
        ('4', "month"),
        ('5', "day"),
        ('6', "free_busy"),
    ] {
        assert_eq!(
            state.handle_key_event(key(KeyCode::Char(ch)), &contract, now),
            CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                action: "set_view".into(),
                view_mode: Some(expected.into()),
                ..CalendarCommandRequest::default()
            }))
        );
    }

    // Window & day stepping + jump_today + refresh
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('[')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "step_window".into(),
            delta: Some("prev".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char(']')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "step_window".into(),
            delta: Some("next".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('h')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "step_day".into(),
            delta: Some("prev".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('l')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "step_day".into(),
            delta: Some("next".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('g')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "jump_today".into(),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('r')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "refresh".into(),
            ..CalendarCommandRequest::default()
        }))
    );

    // Enter must NOT drill into day in agenda view
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract, now),
        CalendarUiIntent::None
    );

    // Filter modal ('/') + clear filters ('x')
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('/')), &contract, now),
        CalendarUiIntent::None
    );
    assert_eq!(state.mode, CalendarInputMode::FilterEdit);
    for ch in "Review".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "set_filter".into(),
            query: Some("Review".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(state.mode, CalendarInputMode::Normal);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('x')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "clear_filters".into(),
            ..CalendarCommandRequest::default()
        }))
    );

    // Switch snapshot to month view: Enter drills into anchor day
    snap.view_mode = "month".into();
    snap.revision += 1;
    state.apply_snapshot(snap);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "drill_into_day".into(),
            day: Some("2026-12-30".into()),
            ..CalendarCommandRequest::default()
        }))
    );
}

#[test]
fn calendar_view_temporal_crud_sync_gating_and_ctrl_alt_guards() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = CalendarViewState::new();
    let mut snap = load_fixture_snapshot();
    // Make fixture recurring so edit/delete scope cycling is exercised
    snap.items[0].is_recurring = true;
    snap.items[0].occurrence_index = Some(2);
    if let Some(ref mut det) = snap.selected_item {
        det.is_recurring = true;
        det.occurrence_index = Some(2);
    }
    snap.sync.accounts.push(CalendarExternalAccountRowPayload {
        account_id: 10,
        provider: "caldav".into(),
        display_name: "Fastmail".into(),
        status: "connected".into(),
        server_url: "https://caldav.example.test".into(),
        username: "dev@example.test".into(),
        revoked: false,
        updated_at: "2026-12-30T08:00:00+00:00".into(),
    });
    snap.sync.selected_account_id = Some(10);
    snap.sync.bindings.push(CalendarExternalBindingRowPayload {
        binding_id: 20,
        account_id: 10,
        calendar_id: 1,
        remote_calendar_id: "remote-work".into(),
        remote_display_name: "Remote Work".into(),
        sync_enabled: true,
        sync_interval_minutes: Some(15),
        last_sync_at: "2026-12-30T08:30:00+00:00".into(),
        last_error: String::new(),
    });
    snap.sync.selected_binding_id = Some(20);
    state.apply_snapshot(snap.clone());

    // Sync-only keys ('v', 'w', 'z') must be no-ops in temporal (agenda) view
    for ch in ['v', 'w', 'z'] {
        assert_eq!(
            state.handle_key_event(key(KeyCode::Char(ch)), &contract, now),
            CalendarUiIntent::None,
            "sync key '{ch}' must be gated in agenda view"
        );
    }

    // New item modal ('n') + Ctrl/Alt guard
    state.handle_key_event(key(KeyCode::Char('n')), &contract, now);
    assert!(matches!(state.mode, CalendarInputMode::NewItem { .. }));
    state.handle_key_event(
        KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL),
        &contract,
        now,
    );
    state.handle_key_event(
        KeyEvent::new(KeyCode::Char('w'), KeyModifiers::ALT),
        &contract,
        now,
    );
    for ch in "Sprint Demo".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    let create_intent = state.handle_key_event(key(KeyCode::Enter), &contract, now);
    match create_intent {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "create_item");
            assert_eq!(cmd.kind.as_deref(), Some("event"));
            assert_eq!(cmd.title.as_deref(), Some("Sprint Demo"));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected create_item command, got {other:?}"),
    }

    // Edit recurring title modal ('e') with Tab scope cycle (series -> single)
    state.handle_key_event(key(KeyCode::Char('e')), &contract, now);
    assert!(matches!(state.mode, CalendarInputMode::EditItem { .. }));
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    state.handle_key_event(key(KeyCode::Char('!')), &contract, now);
    let edit_intent = state.handle_key_event(key(KeyCode::Enter), &contract, now);
    assert_eq!(
        edit_intent,
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "update_item".into(),
            calendar_item_id: Some(101),
            scope: Some("single".into()),
            occurrence_start: Some("2026-12-30T10:00:00+00:00".into()),
            title: Some("Architecture Review!".into()),
            ..CalendarCommandRequest::default()
        }))
    );

    // Delete recurring item modal ('d') with Tab scope cycle (series -> single) + 'y'
    state.handle_key_event(key(KeyCode::Char('d')), &contract, now);
    assert!(matches!(
        state.mode,
        CalendarInputMode::ConfirmDeleteItem { .. }
    ));
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    let del_intent = state.handle_key_event(key(KeyCode::Char('y')), &contract, now);
    assert_eq!(
        del_intent,
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "delete_item".into(),
            calendar_item_id: Some(101),
            scope: Some("single".into()),
            occurrence_start: Some("2026-12-30T10:00:00+00:00".into()),
            ..CalendarCommandRequest::default()
        }))
    );

    // Open linked item ('o') & copy local ('y')
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('o')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "open_linked".into(),
            item_id: Some("calendar_item:101".into()),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "copy_item".into(),
            calendar_item_id: Some(101),
            ..CalendarCommandRequest::default()
        }))
    );

    // Switch to Sync view: temporal-only keys must be no-ops, sync keys must fire
    snap.view_mode = "sync".into();
    snap.revision += 1;
    state.apply_snapshot(snap);

    for ch in ['n', 'd', 'y', 't', 'u', 'm', 'o', '/', '[', ']', 'g'] {
        assert_eq!(
            state.handle_key_event(key(KeyCode::Char(ch)), &contract, now),
            CalendarUiIntent::None,
            "temporal key '{ch}' must be gated in sync view"
        );
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('z')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("trigger_sync".into()),
            binding_id: Some(20),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('v')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("verify_account".into()),
            account_id: Some(10),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('w')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("discover_account".into()),
            account_id: Some(10),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('e')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("disable_binding".into()),
            binding_id: Some(20),
            ..CalendarCommandRequest::default()
        }))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('a')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("toggle_auto_sync".into()),
            enabled: Some(true),
            ..CalendarCommandRequest::default()
        }))
    );

    // Sync view 'x' opens ConfirmDeleteBinding and 'y' emits delete_binding
    state.handle_key_event(key(KeyCode::Char('x')), &contract, now);
    assert!(matches!(
        state.mode,
        CalendarInputMode::ConfirmDeleteBinding { binding_id: 20, .. }
    ));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("delete_binding".into()),
            binding_id: Some(20),
            ..CalendarCommandRequest::default()
        }))
    );
}

#[test]
fn calendar_view_handles_release_monotonicity_stale_modals_and_page_scroll() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = CalendarViewState::new();
    let mut snap = load_fixture_snapshot();
    snap.revision = 10;
    state.apply_snapshot(snap.clone());

    // Release key ignored
    let rel = KeyEvent {
        code: KeyCode::Char('q'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: KeyEventState::NONE,
    };
    assert_eq!(
        state.handle_key_event(rel, &contract, now),
        CalendarUiIntent::None
    );

    // Ctrl+C exits in normal mode
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        CalendarUiIntent::Quit
    );

    // Revision monotonicity: stale snapshot rev 5 must be ignored
    let mut stale = snap.clone();
    stale.revision = 5;
    stale.view_mode = "week".into();
    assert!(!state.apply_snapshot(stale));
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 10);
    assert_eq!(state.snapshot.as_ref().unwrap().view_mode, "agenda");

    // note_changed_event flags pending_reconcile only when strictly newer
    assert!(!state.note_changed_event(CalendarChangedEvent {
        revision: 10,
        view_mode: "agenda".into(),
        source_mode: "local".into(),
        visible_item_count: 1,
    }));
    assert!(!state.pending_reconcile);
    assert!(state.note_changed_event(CalendarChangedEvent {
        revision: 11,
        view_mode: "agenda".into(),
        source_mode: "local".into(),
        visible_item_count: 2,
    }));
    assert!(state.pending_reconcile);

    // Open item-bound ConfirmDeleteItem modal ('d'), then apply a newer snapshot removing the item
    state.handle_key_event(key(KeyCode::Char('d')), &contract, now);
    assert!(matches!(
        state.mode,
        CalendarInputMode::ConfirmDeleteItem { .. }
    ));
    let mut cleared = snap.clone();
    cleared.revision = 12;
    cleared.items.clear();
    cleared.selected_item_id.clear();
    cleared.selected_item = None;
    cleared.visible_item_count = 0;
    assert!(state.apply_snapshot(cleared));
    assert_eq!(state.mode, CalendarInputMode::Normal);

    // PageDown / PageUp scroll & follow-selection toggle
    state.apply_snapshot(CalendarSnapshotResponse {
        revision: 13,
        ..snap
    });
    assert!(state.list_follow_selection);
    assert_eq!(
        state.handle_key_event(key(KeyCode::PageDown), &contract, now),
        CalendarUiIntent::None
    );
    assert!(!state.list_follow_selection);
    assert!(state.list_scroll > 0);
    assert_eq!(
        state.handle_key_event(key(KeyCode::PageUp), &contract, now),
        CalendarUiIntent::None
    );
    assert_eq!(state.list_scroll, 0);
    let _ = state.handle_key_event(key(KeyCode::Char('j')), &contract, now);
    assert!(state.list_follow_selection);
}

#[test]
fn calendar_view_renders_all_views_adaptive_layouts_and_sanitizes_ansi_c1() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut snap = load_fixture_snapshot();
    // Inject ANSI CSI, OSC, and 8-bit C1 sequences into untrusted strings
    snap.items[0].title = "\x1b[31mEvil\x1b[0m \u{009b}2JReview\x1b]0;spoof\x07".into();
    if let Some(ref mut det) = snap.selected_item {
        det.title = snap.items[0].title.clone();
        det.description = "Line 1 \x1b[1mbold\x1b[0m\nLine 2 \u{009d}osc\u{009c}".into();
    }
    snap.day_buckets.push(CalendarDayBucketPayload {
        day: "2026-12-31".into(),
        in_month: true,
        is_today: false,
        is_anchor: false,
        item_ids: vec![],
        busy_minutes: 0,
        free_minutes: 720,
        all_day_count: 0,
        free_slots: vec!["08:00-20:00 (720m)".into()],
    });

    for (w, h, expected_layout) in [
        (120, 36, CalendarLayoutMode::Split),
        (80, 24, CalendarLayoutMode::Stacked),
        (60, 20, CalendarLayoutMode::MainOnly),
    ] {
        for view_mode in ["agenda", "week", "sync", "month", "day", "free_busy"] {
            let mut state = CalendarViewState::new();
            let mut s = snap.clone();
            s.view_mode = view_mode.into();
            state.apply_snapshot(s);

            let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("terminal");
            terminal
                .draw(|frame| render_calendar_view(&mut state, &contract, &palette, frame))
                .expect("draw");
            let want_layout = if view_mode == "sync" {
                CalendarLayoutMode::MainOnly
            } else {
                expected_layout
            };
            assert_eq!(state.last_layout_mode, want_layout);
            let text = buffer_text(&terminal);
            assert!(
                !text.contains('\x1b') && !text.contains('\u{009b}') && !text.contains('\u{009d}'),
                "control sequence leaked in {view_mode} ({w}x{h}):\n{text}"
            );
            assert!(
                text.contains("Calendar"),
                "expected header in {view_mode} ({w}x{h}):\n{text}"
            );
        }
    }
}

#[test]
fn shell_router_calendar_f11_fallback_home_deeplink_and_open_linked_routing() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. F11 switches to Calendar and requests refresh snapshot
    let f11_intent = app.handle_key_event(key(KeyCode::F(11)), &contract);
    assert_eq!(app.active, NativeDestination::Calendar);
    assert_eq!(
        f11_intent,
        ShellUiIntent::CalendarSnapshot { refresh: true }
    );

    // 2. When calendar_available is false, F11 hands off to Textual "calendar"
    app.switch_to(NativeDestination::Console);
    app.calendar_available = false;
    let handoff_intent = app.handle_key_event(key(KeyCode::F(11)), &contract);
    assert_eq!(
        handoff_intent,
        ShellUiIntent::UnmigratedDestination("calendar".to_string())
    );
    app.calendar_available = true;

    // 3. Home -> Calendar deep-link routes natively and emits apply_nav_context
    let mut home_ctx = serde_json::Map::new();
    home_ctx.insert("view_mode".into(), serde_json::json!("month"));
    home_ctx.insert("anchor_date".into(), serde_json::json!("2026-12-30"));
    home_ctx.insert("item_id".into(), serde_json::json!("calendar_item:101"));
    let home_nav = HomeCommandResponse {
        action: "open_route".into(),
        accepted: true,
        persisted: Some(false),
        revision: 2,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "calendar".into(),
            screen_context: home_ctx,
        }),
        reason: None,
    };
    let follow = app.apply_home_command_response(home_nav, &contract);
    assert_eq!(app.active, NativeDestination::Calendar);
    assert_eq!(
        follow,
        ShellUiIntent::CalendarCommand(Box::new(CalendarCommandRequest {
            action: "apply_nav_context".into(),
            view_mode: Some("month".into()),
            anchor_date: Some("2026-12-30".into()),
            item_id: Some("calendar_item:101".into()),
            ..CalendarCommandRequest::default()
        }))
    );

    // 4. Calendar open_linked -> native Schedules routes natively with apply_nav_context
    let snap = load_fixture_snapshot();
    app.apply_calendar_snapshot(snap.clone());
    let mut sched_ctx = BTreeMap::new();
    sched_ctx.insert("task_id".into(), "task-99".into());
    let open_sched = CalendarCommandResponse {
        action: "open_linked".into(),
        accepted: true,
        revision: snap.revision + 1,
        status: "ok".into(),
        message: "Opening Schedules".into(),
        severity: "information".into(),
        snapshot: Some(CalendarSnapshotResponse {
            revision: snap.revision + 1,
            ..snap.clone()
        }),
        navigation: Some(CalendarNavigationTargetPayload {
            target_route: "schedules".into(),
            screen_context: sched_ctx,
        }),
        reason: None,
    };
    let sched_follow = app.apply_calendar_command_response(open_sched, &contract);
    assert_eq!(app.active, NativeDestination::Schedules);
    assert_eq!(
        sched_follow,
        ShellUiIntent::SchedulesCommand(Box::new(SchedulesCommandRequest::apply_nav_context(
            Some("task-99".into()),
            None,
        )))
    );

    // 5. Calendar open_linked -> unmigrated Library hands off cleanly
    app.switch_to(NativeDestination::Calendar);
    let mut lib_ctx = BTreeMap::new();
    lib_ctx.insert("mode".into(), "notes".into());
    lib_ctx.insert("note_id".into(), "note-42".into());
    let open_lib = CalendarCommandResponse {
        action: "open_linked".into(),
        accepted: true,
        revision: snap.revision + 2,
        status: "ok".into(),
        message: "Opening Library".into(),
        severity: "information".into(),
        snapshot: Some(CalendarSnapshotResponse {
            revision: snap.revision + 2,
            ..snap
        }),
        navigation: Some(CalendarNavigationTargetPayload {
            target_route: "library".into(),
            screen_context: lib_ctx,
        }),
        reason: None,
    };
    let lib_follow = app.apply_calendar_command_response(open_lib, &contract);
    assert_eq!(
        lib_follow,
        ShellUiIntent::UnmigratedDestination("library".to_string())
    );

    // 6. render_shell_app renders active Calendar destination
    let mut terminal = Terminal::new(TestBackend::new(110, 30)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render shell app");
    let rendered = buffer_text(&terminal);
    assert!(
        rendered.contains("Architecture Review"),
        "expected fixture item in render_shell_app:\n{rendered}"
    );
}

#[test]
fn calendar_view_r1_regressions_all_modals_protocol_bounds_footer_sync_binding_and_safety() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let now = Instant::now();

    // 1. Loading footer must not duplicate Ctrl+Q quit
    let mut loading_state = CalendarViewState::new();
    let mut term = Terminal::new(TestBackend::new(100, 24)).expect("term");
    term.draw(|f| render_calendar_view(&mut loading_state, &contract, &palette, f))
        .expect("draw loading");
    let loading_text = buffer_text(&term);
    assert_eq!(
        loading_text.to_lowercase().matches("ctrl+q").count(),
        1,
        "expected single ctrl+q in loading footer:\n{loading_text}"
    );

    // 2. Oversized 510-byte title clips cleanly for EditItem (<=500) and CreateReminder (<=200)
    let mut state = CalendarViewState::new();
    let mut snap = load_fixture_snapshot();
    let long_title = "é".repeat(255); // 510 UTF-8 bytes
    snap.items[0].title = long_title.clone();
    snap.items[0].is_recurring = true;
    if let Some(ref mut det) = snap.selected_item {
        det.title = long_title;
        det.is_recurring = true;
        det.annotations[0].body = "First line\nSecond line".into();
    }
    state.apply_snapshot(snap.clone());

    // EditItem clips to <= 500 bytes, cycles series -> single -> following, passes validate()
    state.handle_key_event(key(KeyCode::Char('e')), &contract, now);
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    let edit_intent = state.handle_key_event(key(KeyCode::Enter), &contract, now);
    match edit_intent {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "update_item");
            assert_eq!(cmd.scope.as_deref(), Some("following"));
            assert!(cmd.title.as_deref().unwrap().len() <= 500);
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected EditItem update_item, got {other:?}"),
    }

    // CreateReminder clips to <= 200 bytes and passes validate(); footer must not show Tab
    state.handle_key_event(key(KeyCode::Char('m')), &contract, now);
    term.draw(|f| render_calendar_view(&mut state, &contract, &palette, f))
        .expect("draw reminder modal");
    let rem_footer = buffer_text(&term);
    assert!(
        !rem_footer.contains("Tab cycle"),
        "CreateReminder footer must not advertise unimplemented Tab:\n{rem_footer}"
    );
    let rem_intent = state.handle_key_event(key(KeyCode::Enter), &contract, now);
    match rem_intent {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "create_reminder");
            assert!(cmd.title.as_deref().unwrap().len() <= 200);
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected CreateReminder command, got {other:?}"),
    }

    // 3. EditTags rejects >128-byte tag and keeps modal open, then accepts valid tags
    state.handle_key_event(key(KeyCode::Char('t')), &contract, now);
    if let CalendarInputMode::EditTags {
        ref mut draft_tags, ..
    } = state.mode
    {
        *draft_tags = "x".repeat(130);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract, now),
        CalendarUiIntent::None
    );
    assert!(matches!(state.mode, CalendarInputMode::EditTags { .. }));
    if let CalendarInputMode::EditTags {
        ref mut draft_tags, ..
    } = state.mode
    {
        *draft_tags = "alpha, beta".into();
    }
    let tags_intent = state.handle_key_event(key(KeyCode::Enter), &contract, now);
    match tags_intent {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "update_tags");
            assert_eq!(cmd.tags, Some(vec!["alpha".into(), "beta".into()]));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected update_tags, got {other:?}"),
    }

    // 4. NewCalendar ('c'), NewItem+Tab todo ('n'), AddAnnotation ('a'), AddLink+Tab ('u')
    state.handle_key_event(key(KeyCode::Char('c')), &contract, now);
    for ch in "Team".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    match state.handle_key_event(key(KeyCode::Enter), &contract, now) {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "create_calendar");
            assert_eq!(cmd.name.as_deref(), Some("Team"));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected create_calendar, got {other:?}"),
    }

    state.handle_key_event(key(KeyCode::Char('n')), &contract, now);
    state.handle_key_event(key(KeyCode::Tab), &contract, now); // todo
    for ch in "Write docs".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    match state.handle_key_event(key(KeyCode::Enter), &contract, now) {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "create_item");
            assert_eq!(cmd.kind.as_deref(), Some("todo"));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected create_item todo, got {other:?}"),
    }

    state.handle_key_event(key(KeyCode::Char('a')), &contract, now);
    for ch in "Notes".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    match state.handle_key_event(key(KeyCode::Enter), &contract, now) {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "add_annotation");
            assert_eq!(cmd.body.as_deref(), Some("Notes"));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected add_annotation, got {other:?}"),
    }

    state.handle_key_event(key(KeyCode::Char('u')), &contract, now);
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    for ch in "media-7".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract, now);
    }
    match state.handle_key_event(key(KeyCode::Enter), &contract, now) {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.action, "create_link");
            assert_eq!(cmd.target_type.as_deref(), Some("media"));
            assert_eq!(cmd.target_id.as_deref(), Some("media-7"));
            assert!(cmd.validate().is_ok());
        }
        other => panic!("expected create_link, got {other:?}"),
    }

    // 5. Ctrl+C cancels open modal instead of quitting; global destination shortcut cancels modal
    state.handle_key_event(key(KeyCode::Char('c')), &contract, now);
    assert!(state.is_modal_open());
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        CalendarUiIntent::None
    );
    assert!(!state.is_modal_open());

    state.handle_key_event(key(KeyCode::Char('d')), &contract, now);
    assert!(state.is_modal_open());
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        CalendarUiIntent::SwitchDestination("console".into())
    );
    assert!(!state.is_modal_open());

    // 6. Selected item with calendar_item_id: None gives feedback on 'e' and 'd'
    let mut ro_snap = snap.clone();
    ro_snap.revision += 1;
    ro_snap.items[0].calendar_item_id = None;
    if let Some(ref mut det) = ro_snap.selected_item {
        det.calendar_item_id = None;
        det.read_only_reason = "Scheduled task item is managed in Schedules.".into();
    }
    state.apply_snapshot(ro_snap);
    state.handle_key_event(key(KeyCode::Char('e')), &contract, now);
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| n.is_error && n.text.contains("Schedules")));
    state.notice = None;
    state.handle_key_event(key(KeyCode::Char('d')), &contract, now);
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| n.is_error && n.text.contains("Schedules")));

    // 7. supports_occurrence_exceptions=false forces series scope on EditItem
    let mut no_exc = snap.clone();
    no_exc.revision += 2;
    no_exc.capabilities.supports_occurrence_exceptions = false;
    state.apply_snapshot(no_exc);
    state.handle_key_event(key(KeyCode::Char('e')), &contract, now);
    state.handle_key_event(key(KeyCode::Tab), &contract, now);
    match state.handle_key_event(key(KeyCode::Enter), &contract, now) {
        CalendarUiIntent::SendCommand(cmd) => {
            assert_eq!(cmd.scope.as_deref(), Some("series"));
            assert!(cmd.occurrence_start.is_none());
        }
        other => panic!("expected series update_item, got {other:?}"),
    }

    // 8. Sync view: 'c' gated, 'b' cycles multiple bindings via select_binding,
    //    ConfirmDeleteBinding cancels when binding disappears from snapshot, error_message renders
    let mut sync_snap = snap.clone();
    sync_snap.revision += 3;
    sync_snap.view_mode = "sync".into();
    sync_snap.error_message = "Sync partial failure".into();
    sync_snap.sync.bindings = vec![
        CalendarExternalBindingRowPayload {
            binding_id: 20,
            account_id: 10,
            calendar_id: 1,
            remote_calendar_id: "r1".into(),
            remote_display_name: "Remote 1".into(),
            sync_enabled: true,
            sync_interval_minutes: Some(15),
            last_sync_at: String::new(),
            last_error: String::new(),
        },
        CalendarExternalBindingRowPayload {
            binding_id: 21,
            account_id: 10,
            calendar_id: 1,
            remote_calendar_id: "r2".into(),
            remote_display_name: "Remote 2".into(),
            sync_enabled: false,
            sync_interval_minutes: None,
            last_sync_at: String::new(),
            last_error: String::new(),
        },
    ];
    sync_snap.sync.selected_binding_id = Some(20);
    state.apply_snapshot(sync_snap.clone());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('c')), &contract, now),
        CalendarUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('b')), &contract, now),
        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
            action: "sync_action".into(),
            sync_op: Some("select_binding".into()),
            binding_id: Some(21),
            ..CalendarCommandRequest::default()
        }))
    );
    term.draw(|f| render_calendar_view(&mut state, &contract, &palette, f))
        .expect("draw sync error");
    assert!(buffer_text(&term).contains("Sync partial failure"));

    state.handle_key_event(key(KeyCode::Char('x')), &contract, now);
    assert!(matches!(
        state.mode,
        CalendarInputMode::ConfirmDeleteBinding { binding_id: 20, .. }
    ));
    let mut sync_removed = sync_snap;
    sync_removed.revision += 1;
    sync_removed.sync.bindings.remove(0);
    sync_removed.sync.selected_binding_id = Some(21);
    state.apply_snapshot(sync_removed);
    assert_eq!(state.mode, CalendarInputMode::Normal);

    // 9. ShellRouter open_linked -> schedules when schedules_available == false hands off
    let mut app = ShellAppState::new(NativeDestination::Calendar);
    app.schedules_available = false;
    let mut sched_ctx = BTreeMap::new();
    sched_ctx.insert("task_id".into(), "task-99".into());
    let resp = CalendarCommandResponse {
        action: "open_linked".into(),
        accepted: true,
        revision: 100,
        status: "ok".into(),
        message: "Opening Schedules".into(),
        severity: "information".into(),
        snapshot: None,
        navigation: Some(CalendarNavigationTargetPayload {
            target_route: "schedules".into(),
            screen_context: sched_ctx,
        }),
        reason: None,
    };
    assert_eq!(
        app.apply_calendar_command_response(resp, &contract),
        ShellUiIntent::UnmigratedDestination("schedules".into())
    );
}
