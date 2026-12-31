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
use tldw_shell::protocol::{ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::writing_protocol::{
    WritingChangedEvent, WritingCommandResponse, WritingSnapshotResponse, MAX_WRITING_QUERY_BYTES,
};
use tldw_shell::writing_view::{
    render_writing_view, writing_layout_mode, WritingInputMode, WritingLayoutMode,
    WritingPaneFocus, WritingUiIntent, WritingViewState,
};

const SNAP_FIXTURE: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_snapshot_response.json");

fn load_fixture_snapshot() -> WritingSnapshotResponse {
    let msg: ControlMessage = serde_json::from_str(SNAP_FIXTURE).expect("parse fixture");
    WritingSnapshotResponse::from_control_message(&msg).expect("validate fixture")
}

fn render_to_string(
    state: &mut WritingViewState,
    contract: &ShellContract,
    width: u16,
    height: u16,
) -> String {
    let palette = contract.resolved_palette().expect("palette");
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
    terminal
        .draw(|frame| render_writing_view(state, contract, &palette, frame))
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
fn writing_view_renders_all_sections_quiet_and_workbench_layouts_and_sanitizes_ansi() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut snap = load_fixture_snapshot();
    snap.header_line = "Writing \x1b[31mRed\x1b[0m \u{9b}2J \x1b]0;title\x07".into();
    snap.outline[2].title = "Opening \x1b[1mWatch\x1b[0m".into();
    if let Some(ref mut sc) = snap.active_scene {
        sc.body_markdown = "# Opening\nSalt \x1b[32mGreen\x1b[0m lantern".into();
    }

    assert_eq!(
        writing_layout_mode(120, 30, "quiet", true),
        WritingLayoutMode::ProseOnly
    );
    assert_eq!(
        writing_layout_mode(120, 30, "quiet", false),
        WritingLayoutMode::ProseOnly
    );
    assert_eq!(
        writing_layout_mode(120, 30, "workbench", true),
        WritingLayoutMode::Split
    );
    assert_eq!(
        writing_layout_mode(80, 24, "workbench", true),
        WritingLayoutMode::Stacked
    );
    assert_eq!(
        writing_layout_mode(60, 12, "workbench", true),
        WritingLayoutMode::MainOnly
    );
    assert_eq!(
        writing_layout_mode(120, 30, "workbench", false),
        WritingLayoutMode::MainOnly
    );

    let mut state = WritingViewState::new();
    state.apply_snapshot(snap.clone());

    let mut rev = snap.revision;
    for mode in ["workbench", "quiet"] {
        for section in ["outline", "story_bible", "versions", "trash"] {
            rev += 1;
            let mut s = snap.clone();
            s.revision = rev;
            s.mode = mode.into();
            s.section = section.into();
            state.apply_snapshot_with_refresh(s, true);
            for (w, h) in [(120, 32), (80, 24), (60, 18), (40, 12)] {
                let buf = render_to_string(&mut state, &contract, w, h);
                assert!(
                    !buf.contains('\x1b') && !buf.contains('\u{9b}') && !buf.contains('\x07'),
                    "escape leaked in mode={mode} section={section} at {w}x{h}"
                );
            }
        }
    }
}

#[test]
fn writing_view_section_mode_actions_and_ctrl_alt_release_guards() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = WritingViewState::new();
    state.apply_snapshot(load_fixture_snapshot());

    // KeyEventKind::Release is always ignored.
    let mut rel = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE);
    rel.kind = KeyEventKind::Release;
    assert_eq!(
        state.handle_key_event(rel, &contract, now),
        WritingUiIntent::None
    );

    // Non-global Ctrl+letter and Alt+letter do not trigger plain-letter actions.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WritingUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('e'), KeyModifiers::ALT),
            &contract,
            now
        ),
        WritingUiIntent::None
    );

    // Section shortcuts 1..4.
    let WritingUiIntent::SendCommand(cmd_2) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_section story_bible");
    };
    assert_eq!(cmd_2.action, "set_section");
    assert_eq!(cmd_2.section.as_deref(), Some("story_bible"));

    let WritingUiIntent::SendCommand(cmd_4) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_section trash");
    };
    assert_eq!(cmd_4.action, "set_section");
    assert_eq!(cmd_4.section.as_deref(), Some("trash"));

    // Toggle Quiet mode ('q').
    let WritingUiIntent::SendCommand(cmd_q) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_mode quiet");
    };
    assert_eq!(cmd_q.action, "set_mode");
    assert_eq!(cmd_q.mode.as_deref(), Some("quiet"));

    // Cycle scene status ('t') from revising -> complete.
    let WritingUiIntent::SendCommand(cmd_t) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected set_scene_status");
    };
    assert_eq!(cmd_t.action, "set_scene_status");
    assert_eq!(cmd_t.scene_id.as_deref(), Some("sc-1"));
    assert_eq!(cmd_t.status.as_deref(), Some("complete"));

    // Tab and F6 toggle focus between Main and Prose when prose pane is open.
    assert_eq!(state.pane_focus, WritingPaneFocus::Main);
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WritingPaneFocus::Prose);
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::F(6), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WritingPaneFocus::Main);

    // Refresh ('R').
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('R'), KeyModifiers::SHIFT),
            &contract,
            now
        ),
        WritingUiIntent::RequestSnapshot { refresh: true }
    );
}

#[test]
fn writing_view_global_shortcuts_and_ctrl_c_work_during_open_modals() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = WritingViewState::new();
    state.apply_snapshot(load_fixture_snapshot());

    // Open filter modal ('/') -> Ctrl+C cancels modal without quitting.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::FilterEdit { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WritingUiIntent::None
    );
    assert_eq!(state.input_mode, WritingInputMode::Normal);

    // Ctrl+C in Normal mode quits.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WritingUiIntent::Quit
    );

    // Open NewScene modal ('n') -> Ctrl+Q quits immediately and resets modal.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::NewScene { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL),
            &contract,
            now
        ),
        WritingUiIntent::Quit
    );
    assert_eq!(state.input_mode, WritingInputMode::Normal);

    // Open Rename modal ('r') -> F3 switches to Logs and resets modal.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::RenameEntity { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE),
            &contract,
            now
        ),
        WritingUiIntent::SwitchDestination("logs".to_string())
    );
    assert_eq!(state.input_mode, WritingInputMode::Normal);
}

#[test]
fn writing_view_monotonic_revisions_and_modal_reconciliation() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = WritingViewState::new();
    let snap = load_fixture_snapshot();
    state.apply_snapshot(snap.clone());
    assert_eq!(state.last_applied_revision, 4);
    assert_eq!(state.latest_known_revision, 4);

    // Higher changed event marks pending_reconcile; lower event is ignored.
    let higher = WritingChangedEvent {
        revision: 7,
        backend: "local".into(),
        mode: "workbench".into(),
        section: "outline".into(),
        selected_project_id: "proj-1".into(),
        selected_scene_id: "sc-1".into(),
        scene_count: 1,
        total_words: 14,
    };
    assert!(state.note_changed(&higher));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 7);

    let stale_evt = WritingChangedEvent {
        revision: 3,
        ..higher.clone()
    };
    assert!(!state.note_changed(&stale_evt));

    // Stale snapshot (rev < last_applied_revision) is rejected.
    let mut stale_snap = snap.clone();
    stale_snap.revision = 2;
    stale_snap.header_line = "STALE".into();
    state.apply_snapshot(stale_snap);
    assert_eq!(state.last_applied_revision, 4);
    assert_ne!(state.snapshot.as_ref().expect("snap").header_line, "STALE");

    // Intermediate snapshot (rev=5 < latest_known_revision=7) keeps pending_reconcile=true.
    let mut mid_snap = snap.clone();
    mid_snap.revision = 5;
    state.apply_snapshot(mid_snap);
    assert_eq!(state.last_applied_revision, 5);
    assert!(state.pending_reconcile);

    // Open EditScene modal on sc-1, then apply rev=7 where sc-1 disappeared -> modal auto-closes!
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::EditScene { .. }
    ));

    let mut moved_snap = snap.clone();
    moved_snap.revision = 7;
    moved_snap.selected_scene_id = String::new();
    moved_snap.active_scene = None;
    state.apply_snapshot(moved_snap);
    assert_eq!(state.input_mode, WritingInputMode::Normal);
    assert!(!state.pending_reconcile);

    // Rejected command response displays sanitized error notice.
    state.apply_command_response(WritingCommandResponse {
        action: "save_scene".into(),
        accepted: false,
        revision: 7,
        reason: Some("Conflict \x1b[31mversion\x1b[0m mismatch".into()),
        snapshot: None,
    });
    let notice = state.notice.as_ref().expect("error notice");
    assert!(notice.is_error);
    assert!(!notice.text.contains('\x1b'));
    assert!(notice.text.contains("Conflict version mismatch"));
}

#[test]
fn writing_view_prose_word_wrap_scroll_and_narrow_modal_tail_window() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();
    let mut state = WritingViewState::new();
    let mut snap = load_fixture_snapshot();
    snap.mode = "quiet".into();
    let long_body = (0..18)
        .map(|i| {
            format!(
                "Paragraph {i}: 漢字ワイド幅テスト along_unbroken_prose_word_segment with trailing words."
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    if let Some(ref mut sc) = snap.active_scene {
        sc.body_markdown = format!("{long_body}\nFINAL_SENTINEL_LINE");
    }
    state.apply_snapshot(snap);

    // Render once to compute wrapped max_scroll, then jump to End ('G') and re-render.
    let _ = render_to_string(&mut state, &contract, 50, 14);
    assert!(state.rendered_prose_max_scroll > 0);
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT),
        &contract,
        now,
    );
    let bottom = render_to_string(&mut state, &contract, 50, 14);
    assert!(
        bottom.contains("FINAL_SENTINEL_LINE"),
        "expected FINAL_SENTINEL_LINE visible after scrolling to end:\n{bottom}"
    );

    // Narrow 40x10 modal enforces UTF-8 byte bound and keeps trailing cursor visible via tail-window.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
        now,
    );
    for _ in 0..400 {
        let _ = state.handle_key_event(
            KeyEvent::new(KeyCode::Char('é'), KeyModifiers::NONE),
            &contract,
            now,
        );
    }
    if let WritingInputMode::FilterEdit { ref draft } = state.input_mode {
        assert!(draft.len() <= MAX_WRITING_QUERY_BYTES);
    } else {
        panic!("expected FilterEdit");
    }
    let narrow = render_to_string(&mut state, &contract, 40, 10);
    assert!(
        narrow.contains('▌') && narrow.contains('…'),
        "expected narrow modal tail window ellipsis and cursor:\n{narrow}"
    );
}

#[test]
fn writing_view_capability_gated_footer_is_truthful() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut state = WritingViewState::new();
    let mut snap = load_fixture_snapshot();
    snap.section = "trash".into();
    snap.capabilities.can_switch_backend = false;
    snap.capabilities.supports_trash_restore = false;
    snap.capabilities.supports_versions = false;
    state.apply_snapshot(snap.clone());

    let buf_trash = render_to_string(&mut state, &contract, 120, 24);
    assert!(
        !buf_trash.contains("b backend"),
        "footer must not advertise backend switch when disabled:\n{buf_trash}"
    );
    assert!(
        !buf_trash.contains("Enter restore"),
        "footer must not advertise trash restore when unsupported:\n{buf_trash}"
    );

    snap.revision += 1;
    snap.section = "versions".into();
    state.apply_snapshot(snap);
    let buf_ver = render_to_string(&mut state, &contract, 120, 24);
    assert!(
        !buf_ver.contains("n snapshot"),
        "footer must not advertise version snapshot when unsupported:\n{buf_ver}"
    );
}

#[test]
fn shell_router_f10_writing_availability_home_deeplink_and_handoff_return() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);
    app.apply_writing_snapshot(load_fixture_snapshot());

    // 1. F10 switches Console -> Writing natively.
    let f10_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(10), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Writing);
    assert_eq!(f10_intent, ShellUiIntent::None);

    // Render Writing through unified render_shell_app.
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render_shell_app");

    // Open modal on Writing, then switch away via Ctrl+2 -> modal resets cleanly.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
    );
    assert!(matches!(
        app.writing.input_mode,
        WritingInputMode::FilterEdit { .. }
    ));
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    assert_eq!(app.writing.input_mode, WritingInputMode::Normal);

    // 2. When writing_available = false, F10 hands off to Textual ("writing").
    app.writing_available = false;
    let handoff =
        app.handle_key_event(KeyEvent::new(KeyCode::F(10), KeyModifiers::NONE), &contract);
    assert_eq!(
        handoff,
        ShellUiIntent::UnmigratedDestination("writing".to_string())
    );
    assert_eq!(app.active, NativeDestination::Console);

    // 3. Home deep-link with normalized Writing screen_context emits apply_nav_context.
    app.writing_available = true;
    let home_resp = HomeCommandResponse {
        action: "open_route".into(),
        accepted: true,
        revision: 2,
        persisted: Some(false),
        reason: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "writing".into(),
            screen_context: json!({
                "section": "  VERSIONS ",
                "mode": "QUIET",
                "backend": "LOCAL",
                "project_id": "proj-1",
                "scene_id": "sc-1"
            })
            .as_object()
            .cloned()
            .expect("object"),
        }),
        snapshot: None,
    };
    let nav_intent = app.apply_home_command_response(home_resp, &contract);
    assert_eq!(app.active, NativeDestination::Writing);
    let ShellUiIntent::WritingCommand(nav_cmd) = nav_intent else {
        panic!("expected WritingCommand(apply_nav_context), got {nav_intent:?}");
    };
    assert_eq!(nav_cmd.action, "apply_nav_context");
    assert_eq!(nav_cmd.section.as_deref(), Some("versions"));
    assert_eq!(nav_cmd.mode.as_deref(), Some("quiet"));
    assert_eq!(nav_cmd.backend.as_deref(), Some("local"));
    assert_eq!(nav_cmd.project_id.as_deref(), Some("proj-1"));
    assert_eq!(nav_cmd.scene_id.as_deref(), Some("sc-1"));

    // 4. Handoff return marks Writing stale, resets transient modals, and replays late_keys.
    app.writing.input_mode = WritingInputMode::NewProject {
        draft_title: "Draft".into(),
    };
    app.writing.notice = Some(TransientNotice::info("Transient"));
    let ret = ShellHandoffReturnedEvent {
        handoff_id: "ho-test-1".into(),
        return_destination: Some("writing".into()),
        late_keys: Some(vec!["2".into()]),
        reason: Some("user_returned".into()),
    };
    let outcome = app.apply_handoff_return(&ret, &contract);
    assert_eq!(app.active, NativeDestination::Writing);
    assert_eq!(app.writing.input_mode, WritingInputMode::Normal);
    assert!(app.writing.pending_reconcile);
    assert!(app.writing.needs_host_refresh);
    assert!(outcome
        .intents
        .iter()
        .any(|i| matches!(i, ShellUiIntent::WritingSnapshot { refresh: true })));
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::WritingCommand(c) if c.action == "set_section" && c.section.as_deref() == Some("story_bible")
    )));

    // 5. Notice expiry works across ShellAppState::expire_notices_if_needed.
    assert!(app.expire_notices_if_needed(Instant::now() + Duration::from_secs(30)));
    assert!(app.writing.notice.is_none());
}

#[test]
fn writing_view_r1_regressions_rail_scroll_mainonly_focus_modals_reconcile_and_sanitization() {
    let contract = ShellContract::load_embedded().expect("contract");
    let now = Instant::now();

    // 1. Pre-snapshot footer must not advertise "1-4 section" while snapshot is None.
    let mut empty_state = WritingViewState::new();
    let empty_buf = render_to_string(&mut empty_state, &contract, 100, 20);
    assert!(
        !empty_buf.contains("1-4 section"),
        "footer must not advertise 1-4 section before snapshot:\n{empty_buf}"
    );

    // 2. Section rail scrolls vertically to keep selected item visible past viewport height.
    let mut snap = load_fixture_snapshot();
    let base_row = snap.outline[2].clone();
    snap.outline.clear();
    for i in 0..30 {
        let mut r = base_row.clone();
        r.row_id = format!("scene:sc-{i}");
        r.entity_id = format!("sc-{i}");
        r.title = format!("Outline Scene #{i:02}");
        r.is_active = i == 25;
        snap.outline.push(r);
    }
    snap.selected_outline_row_id = "scene:sc-25".into();
    let mut state = WritingViewState::new();
    state.apply_snapshot(snap.clone());
    let scrolled_buf = render_to_string(&mut state, &contract, 110, 20);
    assert!(
        scrolled_buf.contains("Outline Scene #25"),
        "expected scrolled selected outline row visible in rail:\n{scrolled_buf}"
    );

    // 3. MainOnly short terminal (height < 16): pane_focus forced to Main, Tab/F6/Enter do not
    // trap navigation on hidden prose pane, and footer omits "Tab pane".
    state.pane_focus = WritingPaneFocus::Prose;
    let short_buf = render_to_string(&mut state, &contract, 110, 14);
    assert_eq!(state.last_layout_mode, WritingLayoutMode::MainOnly);
    assert_eq!(state.pane_focus, WritingPaneFocus::Main);
    assert!(
        !short_buf.contains("Tab pane"),
        "footer must not advertise Tab pane in MainOnly layout:\n{short_buf}"
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WritingPaneFocus::Main);
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    );
    assert_eq!(state.pane_focus, WritingPaneFocus::Main);
    let down_intent = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        down_intent,
        WritingUiIntent::SendCommand(ref cmd) if cmd.action == "move_selection" && cmd.delta == Some(1)
    ));

    // 4. Modal reconciliation closes project-scoped create modals when project switches A -> B,
    // closes RenameEntity when section leaves outline, and closes ConfirmDeleteBible when
    // supports_story_bible turns false.
    let mut base = load_fixture_snapshot();
    state.apply_snapshot(base.clone());
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::NewManuscript { .. }
    ));
    base.revision += 1;
    base.selected_project_id = "proj-2".into();
    state.apply_snapshot(base.clone());
    assert_eq!(state.input_mode, WritingInputMode::Normal);

    // RenameEntity closes when section switches away from outline.
    base.revision += 1;
    base.selected_project_id = "proj-1".into();
    state.apply_snapshot(base.clone());
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::RenameEntity { .. }
    ));
    base.revision += 1;
    base.section = "story_bible".into();
    state.apply_snapshot(base.clone());
    assert_eq!(state.input_mode, WritingInputMode::Normal);

    // ConfirmDeleteBible closes when supports_story_bible turns false.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::ConfirmDeleteBible { .. }
    ));
    base.revision += 1;
    base.capabilities.supports_story_bible = false;
    state.apply_snapshot(base.clone());
    assert_eq!(state.input_mode, WritingInputMode::Normal);

    // 5. Destructive confirmations (delete_entity, restore_version, restore_trash) & EditScene Alt+Enter.
    let mut full = load_fixture_snapshot();
    full.revision = base.revision + 1;
    state.apply_snapshot(full.clone());
    // Delete entity ('d' -> 'y')
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE),
        &contract,
        now,
    );
    assert!(matches!(
        state.input_mode,
        WritingInputMode::ConfirmDeleteEntity { .. }
    ));
    let WritingUiIntent::SendCommand(del_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected delete_entity");
    };
    assert_eq!(del_cmd.action, "delete_entity");
    assert_eq!(del_cmd.entity_kind.as_deref(), Some("scene"));

    // EditScene: Alt+Enter inserts newline, Ctrl+Alt+Enter is ignored, Enter saves.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE),
        &contract,
        now,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT | KeyModifiers::CONTROL),
        &contract,
        now,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT),
        &contract,
        now,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('X'), KeyModifiers::SHIFT),
        &contract,
        now,
    );
    let WritingUiIntent::SendCommand(save_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected save_scene");
    };
    assert!(save_cmd
        .body_markdown
        .as_deref()
        .is_some_and(|b| b.ends_with("\nX")));

    // Versions restore ('Enter' -> 'y') and footer check when active_scene is None.
    full.revision += 1;
    full.section = "versions".into();
    state.apply_snapshot(full.clone());
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    );
    let WritingUiIntent::SendCommand(rv_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected restore_version");
    };
    assert_eq!(rv_cmd.action, "restore_version");
    assert_eq!(rv_cmd.version_number, Some(2));

    // Trash restore ('Enter' -> 'y')
    full.revision += 1;
    full.section = "trash".into();
    state.apply_snapshot(full.clone());
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE),
        &contract,
        now,
    );
    let WritingUiIntent::SendCommand(rt_cmd) = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        &contract,
        now,
    ) else {
        panic!("expected restore_trash");
    };
    assert_eq!(rt_cmd.action, "restore_trash");
    assert_eq!(rt_cmd.trash_id.as_deref(), Some("scene:sc-deleted"));

    // 6. DCS/APC/8-bit OSC sanitization.
    full.revision += 1;
    full.header_line = "Clean \x1bPdcs\x1b\\ \x1b_apc\x07 \u{9d}0;c1osc\u{9c} End".into();
    state.apply_snapshot(full);
    let clean_buf = render_to_string(&mut state, &contract, 100, 20);
    assert!(
        !clean_buf.contains("dcs") && !clean_buf.contains("apc") && !clean_buf.contains("c1osc"),
        "DCS/APC/C1-OSC payload leaked into rendered buffer:\n{clean_buf}"
    );

    // 7. Home deep-link with writing_available=false hands off, and oversized project_id falls back to refresh snapshot.
    let mut app = ShellAppState::new(NativeDestination::Home);
    app.writing_available = false;
    let unavailable_nav = HomeCommandResponse {
        action: "open_route".into(),
        accepted: true,
        revision: 3,
        persisted: Some(false),
        reason: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "writing".into(),
            screen_context: json!({ "section": "outline" })
                .as_object()
                .cloned()
                .expect("object"),
        }),
        snapshot: None,
    };
    assert_eq!(
        app.apply_home_command_response(unavailable_nav, &contract),
        ShellUiIntent::UnmigratedDestination("writing".to_string())
    );

    app.writing_available = true;
    let invalid_id_nav = HomeCommandResponse {
        action: "open_route".into(),
        accepted: true,
        revision: 4,
        persisted: Some(false),
        reason: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "writing".into(),
            screen_context: json!({ "project_id": "x".repeat(250) })
                .as_object()
                .cloned()
                .expect("object"),
        }),
        snapshot: None,
    };
    assert_eq!(
        app.apply_home_command_response(invalid_id_nav, &contract),
        ShellUiIntent::WritingSnapshot { refresh: true }
    );
}
