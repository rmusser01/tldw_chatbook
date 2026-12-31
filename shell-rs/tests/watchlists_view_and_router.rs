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
