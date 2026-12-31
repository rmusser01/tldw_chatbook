use std::time::{Duration, Instant};

use ratatui::{
    backend::TestBackend,
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    Terminal,
};
use serde_json::json;

use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{HomeCommandResponse, HomeNavigationPayload};
use tldw_shell::logs_view::TransientNotice;
use tldw_shell::protocol::ControlMessage;
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::watchlists_protocol::{
    WatchlistsChangedEvent, WatchlistsCommandResponse, WatchlistsSnapshotResponse,
    MAX_WATCHLISTS_QUERY_BYTES,
};
use tldw_shell::watchlists_view::{
    render_watchlists_view, watchlists_layout_mode, WatchlistsInputMode, WatchlistsLayoutMode,
    WatchlistsPaneFocus, WatchlistsUiIntent, WatchlistsViewState,
};

const SNAP_FIXTURE: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_snapshot_response.json");

fn load_fixture_snapshot() -> WatchlistsSnapshotResponse {
    let msg: ControlMessage = serde_json::from_str(SNAP_FIXTURE).expect("parse fixture");
    WatchlistsSnapshotResponse::from_control_message(&msg).expect("validate fixture")
}

fn render_to_string(
    state: &mut WatchlistsViewState,
    contract: &ShellContract,
    width: u16,
    height: u16,
) -> String {
    let palette = contract.resolved_palette().expect("palette");
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
    terminal
        .draw(|frame| render_watchlists_view(state, contract, &palette, frame))
        .expect("draw");
    (0..height)
        .map(|y| {
            (0..width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn watchlists_view_renders_all_seven_sections_adaptive_layouts_and_sanitizes_ansi() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut snap = load_fixture_snapshot();
    snap.header_line = "Watchlists \x1b[31mRed\x1b[0m \u{9b}2J \x1b]0;title\x07".into();
    snap.items[0].title = "Zero-Copy \x1b[1mIPC\x1b[0m".into();
    snap.selected_briefing_body = "# Daily\nBody \x1b[32mGreen\x1b[0m line".into();

    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(snap.clone());

    assert_eq!(
        watchlists_layout_mode(120, 30, true),
        WatchlistsLayoutMode::Split
    );
    assert_eq!(
        watchlists_layout_mode(80, 24, true),
        WatchlistsLayoutMode::Stacked
    );
    assert_eq!(
        watchlists_layout_mode(60, 12, true),
        WatchlistsLayoutMode::MainOnly
    );
    assert_eq!(
        watchlists_layout_mode(120, 30, false),
        WatchlistsLayoutMode::MainOnly
    );

    for section in [
        "items",
        "sources",
        "runs",
        "rules",
        "notifications",
        "artifacts",
        "overview",
    ] {
        let mut s = snap.clone();
        s.revision += 1;
        s.section = section.into();
        state.apply_snapshot_with_refresh(s, true);
        for (w, h) in [(120, 32), (80, 24), (60, 18), (40, 12)] {
            let buf = render_to_string(&mut state, &contract, w, h);
            assert!(
                !buf.contains('\x1b') && !buf.contains('\u{9b}') && !buf.contains('\x07'),
                "escape leaked in section={section} at {w}x{h}"
            );
        }
    }
}

#[test]
fn watchlists_view_section_navigation_actions_and_ctrl_alt_release_guards() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(load_fixture_snapshot());

    // KeyEventKind::Release is always ignored
    let mut rel = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE);
    rel.kind = KeyEventKind::Release;
    assert_eq!(
        state.handle_key_event(rel, &contract, now),
        WatchlistsUiIntent::None
    );

    // Ctrl+letter (non-global shortcut) is ignored rather than firing plain-letter actions
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::ALT),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );

    // Section shortcuts 1..7 and [/]
    let intent_2 = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
        now,
    );
    let WatchlistsUiIntent::SendCommand(cmd_2) = intent_2 else {
        panic!("expected set_section sources, got {intent_2:?}");
    };
    assert_eq!(cmd_2.action, "set_section");
    assert_eq!(cmd_2.section.as_deref(), Some("sources"));

    // Items actions: star ('s'), mark ('m'), ignore ('x'), mark_all_read ('a'), status filter ('v'), scope ('o')
    let WatchlistsUiIntent::SendCommand(cmd_star) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected toggle_item_star");
    };
    assert_eq!(cmd_star.action, "toggle_item_star");
    assert_eq!(cmd_star.flagged, Some(false)); // fixture item is_flagged=true

    let WatchlistsUiIntent::SendCommand(cmd_mark) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_item_status");
    };
    assert_eq!(cmd_mark.action, "set_item_status");
    assert_eq!(cmd_mark.status.as_deref(), Some("reviewed"));

    let WatchlistsUiIntent::SendCommand(cmd_all) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected mark_all_read");
    };
    assert_eq!(cmd_all.action, "mark_all_read");

    // Undo when can_undo_mark_all_read=false shows notice and does not emit command
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::NONE),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
    assert!(state.notice.is_some());

    // Switch to Sources section: check_source_now ('t') emits command on local, blocked on server
    let mut src_snap = load_fixture_snapshot();
    src_snap.revision = 6;
    src_snap.section = "sources".into();
    state.apply_snapshot(src_snap.clone());
    let WatchlistsUiIntent::SendCommand(cmd_chk) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected check_source_now");
    };
    assert_eq!(cmd_chk.action, "check_source_now");

    src_snap.revision = 7;
    src_snap.backend = "server".into();
    state.apply_snapshot(src_snap);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
}

#[test]
fn watchlists_view_modals_enforce_utf8_byte_bounds_and_reconcile_stale_targets() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut snap = load_fixture_snapshot();
    snap.section = "sources".into();
    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(snap.clone());

    // Filter modal enforces MAX_WATCHLISTS_QUERY_BYTES on multi-byte UTF-8 chars (4 bytes each)
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    for _ in 0..80 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char('🚀'), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    if let WatchlistsInputMode::FilterEdit { ref draft } = state.input_mode {
        assert!(draft.len() <= MAX_WATCHLISTS_QUERY_BYTES);
    } else {
        panic!("expected FilterEdit");
    }
    let WatchlistsUiIntent::SendCommand(flt_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_filter");
    };
    assert!(flt_cmd.validate().is_ok());

    // EditSource modal reconciles cleanly when target source disappears in incoming snapshot
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WatchlistsInputMode::EditSource { .. }
    ));

    let mut gone_snap = snap.clone();
    gone_snap.revision += 1;
    gone_snap.sources.clear();
    gone_snap.selected_source_id.clear();
    state.apply_snapshot(gone_snap);
    assert_eq!(state.input_mode, WatchlistsInputMode::Normal);
    assert!(state.notice.is_some());

    // Monotonicity: stale revision rejected without explicit refresh
    let mut stale = snap.clone();
    stale.revision = 1;
    assert!(!state.apply_snapshot(stale));
    assert!(state.note_changed(&WatchlistsChangedEvent {
        revision: state.last_applied_revision + 3,
        backend: "local".into(),
        section: "sources".into(),
        unread_items: 1,
        unread_notifications: 0,
    }));
    assert!(state.pending_reconcile);

    // Command response surfaces declined error notice cleanly
    state.apply_command_response(WatchlistsCommandResponse {
        action: "cancel_run".into(),
        accepted: false,
        revision: state.last_applied_revision,
        status: "declined".into(),
        message: "Run cancellation unsupported.".into(),
        severity: "warning".into(),
        snapshot: None,
        reason: Some("server_unsupported".into()),
    });
    assert!(state.notice.as_ref().is_some_and(|n| n.is_error));

    // Expired notice clears
    state.notice = Some(TransientNotice {
        text: "old".into(),
        is_error: false,
        expires_at: Some(now - Duration::from_secs(1)),
    });
    state.expire_notice_if_needed(now);
    assert!(state.notice.is_none());
}

#[test]
fn watchlists_view_clamps_wrapped_inspector_scroll() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut snap = load_fixture_snapshot();
    snap.section = "artifacts".into();
    snap.selected_briefing_body = (0..30)
        .map(|i| {
            format!("Paragraph line {i}: long text that wraps across narrow inspector columns")
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(snap);
    let _ = render_to_string(&mut state, &contract, 100, 20);
    assert!(state.rendered_inspector_max_scroll > 0);

    // Focus inspector via Tab and scroll well past end -> clamped strictly to max_scroll
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WatchlistsPaneFocus::Inspector);
    for _ in 0..50 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    assert_eq!(state.inspector_scroll, state.rendered_inspector_max_scroll);
}

#[test]
fn shell_router_watchlists_ctrl5_fallback_modal_reset_and_home_deeplink() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Ctrl+5 switches to Watchlists and requests initial snapshot
    let intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('5'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Watchlists);
    assert_eq!(intent, ShellUiIntent::WatchlistsSnapshot { refresh: true });

    app.apply_watchlists_snapshot_with_refresh(load_fixture_snapshot(), true);

    // Render Watchlists through unified ShellRouter
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render shell app");

    // 2. Open FilterEdit modal on Watchlists, then switch away -> modal resets cleanly
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
    );
    assert!(matches!(
        app.watchlists.input_mode,
        WatchlistsInputMode::FilterEdit { .. }
    ));
    let _ = app.switch_to(NativeDestination::Console);
    assert_eq!(app.watchlists.input_mode, WatchlistsInputMode::Normal);

    // 3. When watchlists_available == false, Ctrl+5 hands off to Textual
    app.watchlists_available = false;
    let handoff = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('5'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(
        handoff,
        ShellUiIntent::UnmigratedDestination("watchlists_collections".into())
    );

    // 4. Home deep-link with "subscriptions" alias + screen_context routes to WatchlistsCommand(apply_nav_context)
    app.watchlists_available = true;
    let nav_resp = HomeCommandResponse {
        action: "open_destination".into(),
        accepted: true,
        revision: 2,
        persisted: Some(false),
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "subscriptions".into(),
            screen_context: json!({
                "section": "artifacts",
                "briefing_id": 501
            })
            .as_object()
            .expect("json object")
            .clone(),
        }),
        reason: None,
    };
    let routed = app.apply_home_command_response(nav_resp, &contract);
    assert_eq!(app.active, NativeDestination::Watchlists);
    let ShellUiIntent::WatchlistsCommand(cmd) = routed else {
        panic!("expected WatchlistsCommand(apply_nav_context), got {routed:?}");
    };
    assert_eq!(cmd.action, "apply_nav_context");
    assert_eq!(cmd.section.as_deref(), Some("artifacts"));
    assert_eq!(cmd.briefing_id, Some(501));
}

#[test]
fn watchlists_view_r1_regressions_ctrl_q_ctrl_c_monotonicity_modals_footer_scroll_and_handoff() {
    use tldw_shell::protocol::ShellHandoffReturnedEvent;

    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut snap = load_fixture_snapshot();
    snap.revision = 10;
    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(snap.clone());

    // 1. Ctrl+Q quits even while a modal is open; Ctrl+C cancels modal or quits in Normal mode
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WatchlistsInputMode::FilterEdit { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
    assert_eq!(state.input_mode, WatchlistsInputMode::Normal);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WatchlistsUiIntent::Quit
    );

    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WatchlistsUiIntent::Quit
    );
    assert_eq!(state.input_mode, WatchlistsInputMode::Normal);

    // Self-destination shortcut Ctrl+5 closes modal without SwitchDestination
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('5'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
    assert_eq!(state.input_mode, WatchlistsInputMode::Normal);

    // 2. Revision monotonicity + latest_known_revision preservation across partial snapshots
    assert!(state.note_changed(&WatchlistsChangedEvent {
        revision: 15,
        backend: "local".into(),
        section: "items".into(),
        unread_items: 1,
        unread_notifications: 1,
    }));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 15);

    // An older declined command response cannot regress last_applied_revision
    let mut older_snap = snap.clone();
    older_snap.revision = 8;
    state.apply_command_response(WatchlistsCommandResponse {
        action: "toggle_item_star".into(),
        accepted: false,
        revision: 8,
        status: "declined".into(),
        message: "Stale".into(),
        severity: "warning".into(),
        snapshot: Some(older_snap),
        reason: Some("stale".into()),
    });
    assert_eq!(state.last_applied_revision, 10);
    assert!(state.pending_reconcile);

    // An intermediate non-refresh snapshot (rev 12 < 15) keeps pending_reconcile true
    let mut mid_snap = snap.clone();
    mid_snap.revision = 12;
    assert!(state.apply_snapshot(mid_snap));
    assert_eq!(state.last_applied_revision, 12);
    assert!(state.pending_reconcile);

    // Reaching rev 15 clears pending_reconcile
    let mut caught_up = snap.clone();
    caught_up.revision = 15;
    assert!(state.apply_snapshot(caught_up));
    assert!(!state.pending_reconcile);

    // 3. Destructive notification dismissal ('d') requires confirmation modal & reconciles on section switch
    let mut n_snap = snap.clone();
    n_snap.revision = 16;
    n_snap.section = "notifications".into();
    state.apply_snapshot(n_snap.clone());

    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
            &contract,
            now
        ),
        WatchlistsUiIntent::None
    );
    assert!(matches!(
        state.input_mode,
        WatchlistsInputMode::ConfirmDismissNotification { .. }
    ));
    let WatchlistsUiIntent::SendCommand(dis_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected dismiss_notification after confirm");
    };
    assert_eq!(dis_cmd.action, "dismiss_notification");
    assert!(dis_cmd.validate().is_ok());

    // Open confirm modal again, then switch section in snapshot -> modal closes cleanly
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
        &contract,
        now,
    );
    let mut sec_changed = n_snap.clone();
    sec_changed.revision = 17;
    sec_changed.section = "rules".into();
    state.apply_snapshot(sec_changed.clone());
    assert_eq!(state.input_mode, WatchlistsInputMode::Normal);

    // 4. NewRule, ConfirmDeleteRule, NewSource, EditSource, ConfirmDeleteSource, NewWatchlist + UTF-8 bounds
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
        now,
    );
    for _ in 0..60 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char('🔔'), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &contract,
        now,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Right, KeyModifiers::NONE),
        &contract,
        now,
    );
    let WatchlistsUiIntent::SendCommand(rule_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected create_rule");
    };
    assert_eq!(rule_cmd.action, "create_rule");
    assert!(rule_cmd.validate().is_ok());

    let WatchlistsUiIntent::SendCommand(tog_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected toggle_rule");
    };
    assert_eq!(tog_cmd.action, "toggle_rule");

    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
        &contract,
        now,
    );
    let WatchlistsUiIntent::SendCommand(del_rule_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected delete_rule");
    };
    assert_eq!(del_rule_cmd.action, "delete_rule");

    // Sources modals: NewSource (with long URL tail-windowing) + NewWatchlist + EditSource + ConfirmDeleteSource + pause ('p')
    let mut s_snap = snap.clone();
    s_snap.revision = 18;
    s_snap.section = "sources".into();
    state.apply_snapshot(s_snap.clone());

    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
        now,
    );
    for ch in "Long Feed".chars() {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &contract,
        now,
    );
    for ch in "https://example.test/very/long/path/to/a/monitored/rss/feed.xml".chars() {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    // Tight terminal size renders without panic even with NewSource modal + notice
    state.notice = Some(TransientNotice::info("Modal notice"));
    let _ = render_to_string(&mut state, &contract, 3, 3);
    let tight_buf = render_to_string(&mut state, &contract, 40, 10);
    assert!(tight_buf.contains('▌'));
    let WatchlistsUiIntent::SendCommand(new_src_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected create_source");
    };
    assert!(new_src_cmd.validate().is_ok());

    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('w'), KeyModifiers::NONE),
        &contract,
        now,
    );
    for ch in "Core".chars() {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    let WatchlistsUiIntent::SendCommand(wl_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected create_watchlist");
    };
    assert_eq!(wl_cmd.action, "create_watchlist");
    assert!(wl_cmd.validate().is_ok());

    let WatchlistsUiIntent::SendCommand(pause_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected update_source active toggle");
    };
    assert_eq!(pause_cmd.action, "update_source");
    assert_eq!(pause_cmd.active, Some(false));

    // 5. Footer hint truthfulness: paused source shows 'resume'; server hides 't check';
    //    error_message & unread_notifications_only render in header/overview; F6 switches pane focus
    let mut paused_snap = s_snap.clone();
    paused_snap.revision = 19;
    paused_snap.backend = "server".into();
    paused_snap.sources[0].paused = true;
    paused_snap.capabilities.can_switch_backend = true;
    paused_snap.filters.unread_notifications_only = true;
    paused_snap.error_message = "Partial server warning".into();
    state.apply_snapshot(paused_snap);
    let footer_buf = render_to_string(&mut state, &contract, 120, 24);
    assert!(footer_buf.contains("resume"));
    assert!(!footer_buf.contains("t check"));
    assert!(footer_buf.contains("b backend"));
    assert!(footer_buf.contains("c clear"));
    assert!(footer_buf.contains("unread:only"));
    assert!(footer_buf.contains("Partial server warning"));

    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WatchlistsPaneFocus::Inspector);

    // 6. Word-wrapped + wide Unicode inspector scroll reaches the final sentinel line
    let mut wrap_snap = snap.clone();
    wrap_snap.revision = 20;
    wrap_snap.section = "artifacts".into();
    wrap_snap.selected_briefing_id = wrap_snap.briefings.first().map(|b| b.briefing_id);
    let mut body_lines: Vec<String> = (0..18)
        .map(|i| format!("Line {i} 漢字テスト wrappingwordboundary_{i} alpha beta gamma delta"))
        .collect();
    body_lines.push("FINAL_SENTINEL_LINE".into());
    wrap_snap.selected_briefing_body = body_lines.join("\n");
    state.apply_snapshot(wrap_snap);
    let _ = render_to_string(&mut state, &contract, 108, 20);
    assert!(state.rendered_inspector_max_scroll > 0);
    state.inspector_scroll = state.rendered_inspector_max_scroll;
    let bottom_buf = render_to_string(&mut state, &contract, 108, 20);
    assert!(
        bottom_buf.contains("FINAL_SENTINEL_LINE"),
        "final wrapped line must be reachable at max_scroll:\n{bottom_buf}"
    );

    // 7. ShellRouter: Home deep-link with "briefings" alias + mixed-case section,
    //    UnmigratedDestination handoff resets modal, and apply_handoff_return resets modal & replays late_keys
    let mut app = ShellAppState::new(NativeDestination::Home);
    let nav_resp = HomeCommandResponse {
        action: "open_destination".into(),
        accepted: true,
        revision: 3,
        persisted: Some(false),
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "watchlists_collections".into(),
            screen_context: json!({
                "section": "Briefings",
                "backend": "LOCAL",
                "briefing_id": 501
            })
            .as_object()
            .expect("obj")
            .clone(),
        }),
        reason: None,
    };
    let routed = app.apply_home_command_response(nav_resp, &contract);
    assert_eq!(app.active, NativeDestination::Watchlists);
    let ShellUiIntent::WatchlistsCommand(nav_cmd) = routed else {
        panic!("expected WatchlistsCommand(apply_nav_context), got {routed:?}");
    };
    assert_eq!(nav_cmd.section.as_deref(), Some("artifacts"));
    assert_eq!(nav_cmd.backend.as_deref(), Some("local"));
    assert_eq!(nav_cmd.briefing_id, Some(501));

    app.apply_watchlists_snapshot_with_refresh(load_fixture_snapshot(), true);
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
    );
    assert!(matches!(
        app.watchlists.input_mode,
        WatchlistsInputMode::FilterEdit { .. }
    ));
    // Returning via handoff resets any open Watchlists modal before replaying late_keys
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-wl-1".into(),
            return_destination: Some("watchlists_collections".into()),
            late_keys: Some(vec!["2".into()]),
            reason: None,
        },
        &contract,
    );
    assert_eq!(app.watchlists.input_mode, WatchlistsInputMode::Normal);
    assert!(outcome.intents.iter().any(|it| matches!(
        it,
        ShellUiIntent::WatchlistsCommand(c) if c.action == "set_section" && c.section.as_deref() == Some("sources")
    )));
}
