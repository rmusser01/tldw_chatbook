//! Ratatui Plugins view and ShellRouter integration tests (TASK-51263).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use tldw_shell::contract::ShellContract;
use tldw_shell::plugins_protocol::{
    PluginsChangedEvent, PluginsCommandResponse, PluginsRowPayload, PluginsSnapshotResponse,
    MAX_PLUGINS_PAGE,
};
use tldw_shell::plugins_view::{
    render_plugins_view, PluginsFocusPane, PluginsLayoutMode, PluginsUiIntent, PluginsViewState,
};
use tldw_shell::protocol::{decode_control_frame, ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};

fn load_plugins_fixture(name: &str) -> ControlMessage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests/fixtures/protocol/plugins")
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
fn plugins_view_renders_cleanly_across_sizes_sanitizes_ansi_and_fits_80_col_footer() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut snap = PluginsSnapshotResponse::from_control_message(&load_plugins_fixture(
        "plugins_snapshot_response.json",
    ))
    .expect("snap");
    // Inject ANSI/C1 escapes into label, multi-line detail_text, and readme_text; renderer must strip all.
    snap.plugin_rows[0].label = "Code \x1b[31mEvil\x1b[0m Helper".to_string();
    snap.detail_text = "Line1 \x1b[31mRed\x1b[0m\nLine2 \u{009b}32mCsi".to_string();
    snap.readme_text = "Readme \x1b]52;c;secret\x07Safe\nSecond line".to_string();

    let mut state = PluginsViewState::new();
    state.apply_snapshot(snap);

    for (w, h) in [(110, 28), (80, 24), (60, 20)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("terminal");
        terminal
            .draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
            .expect("render");
        let text = buffer_text(&terminal);
        assert!(text.contains("Plugins"), "width={w}:\n{text}");
        assert!(
            !text.contains('\x1b') && !text.contains('\u{009b}'),
            "width={w} leaked ANSI/C1 escape:\n{text}"
        );
        assert!(
            text.contains("Code Evil Helper"),
            "width={w} missing row:\n{text}"
        );
        if w >= 80 {
            assert!(
                text.contains("Details / README"),
                "width={w} missing detail pane:\n{text}"
            );
            let bottom_row = text.lines().last().unwrap_or("");
            assert!(
                bottom_row.contains("r sync") && bottom_row.contains("ctrl+q quit"),
                "width={w} footer truncated:\n{bottom_row}"
            );
        }
    }

    // Tiny-terminal panic-safety sweep.
    for (w, h) in [(0, 0), (1, 1), (10, 6), (40, 11)] {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).expect("tiny terminal");
        terminal
            .draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
            .expect("tiny render");
    }
}

#[test]
fn plugins_view_search_editing_views_selection_and_revision_monotonicity() {
    let contract = ShellContract::load_embedded().expect("contract");
    let snap = PluginsSnapshotResponse::from_control_message(&load_plugins_fixture(
        "plugins_snapshot_response.json",
    ))
    .expect("snap");
    let mut state = PluginsViewState::new();
    state.apply_snapshot(snap.clone());
    assert_eq!(state.focus, PluginsFocusPane::List);

    // Enter on List selects highlighted row by opaque item_id.
    let sel_intent =
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    assert!(matches!(
        sel_intent,
        PluginsUiIntent::SendCommand(ref c)
            if c.action == "select_item" && c.item_id.as_deref() == Some("inst-review-001")
    ));

    // '/' enters search mode; typing '2' goes into draft rather than switching views; Enter submits.
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
            &contract
        ),
        PluginsUiIntent::None
    );
    assert!(state.search_editing);
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE),
        &contract,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE),
        &contract,
    );
    let submit =
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    assert!(!state.search_editing);
    assert!(matches!(
        submit,
        PluginsUiIntent::SendCommand(ref c)
            if c.action == "set_query" && c.query.as_deref() == Some("r")
    ));

    // Toolbar must show authoritative snapshot.query ("") rather than unaccepted search_draft ("r")
    // while not editing.
    let palette = contract.resolved_palette().expect("palette");
    let mut toolbar_term = Terminal::new(TestBackend::new(100, 24)).expect("toolbar term");
    toolbar_term
        .draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
        .expect("toolbar draw");
    let toolbar_text = buffer_text(&toolbar_term);
    assert!(
        toolbar_text.contains("Find: / to search"),
        "toolbar leaked unapplied search_draft:\n{toolbar_text}"
    );

    // While search_editing == true, global destination shortcut Ctrl+2 still switches cleanly (ADR-299).
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE),
        &contract,
    );
    assert!(state.search_editing);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
            &contract
        ),
        PluginsUiIntent::SwitchDestination("console".to_string())
    );
    let _ = state.handle_key_event(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &contract);
    assert!(!state.search_editing);

    // 'n' next-page guard respects MAX_PLUGINS_PAGE ceiling.
    if let Some(s) = state.snapshot.as_mut() {
        s.has_next = true;
        s.page = MAX_PLUGINS_PAGE;
    }
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
            &contract
        ),
        PluginsUiIntent::None
    );
    if let Some(s) = state.snapshot.as_mut() {
        s.has_next = false;
        s.page = 0;
    }

    // Normal mode '1'/'2'/'3' switch views; 'm' reads README; 'u' on installed shows guidance notice.
    assert!(matches!(
        state.handle_key_event(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE), &contract),
        PluginsUiIntent::SendCommand(ref c) if c.action == "set_view" && c.view.as_deref() == Some("marketplaces")
    ));
    assert!(matches!(
        state.handle_key_event(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE), &contract),
        PluginsUiIntent::SendCommand(ref c) if c.action == "read_readme" && c.installation_id.as_deref() == Some("inst-review-001")
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::NONE),
            &contract
        ),
        PluginsUiIntent::None
    );
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| !n.is_error && n.text.contains("Marketplaces")));

    // Apply command response (rev 2) then ensure stale rev 1 snapshot & event are ignored.
    let resp = PluginsCommandResponse::from_control_message(&load_plugins_fixture(
        "plugins_command_response.json",
    ))
    .expect("resp");
    state.apply_command_response(resp);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 2);
    state.apply_snapshot(snap);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 2);
    assert!(!state.note_changed_event(&PluginsChangedEvent {
        revision: 1,
        view: "installed".into(),
        workspace_id: Some("workspace-a".into()),
        authority_status: "ready".into(),
        row_count: 1,
        stale_cache: false,
    }));
    assert!(!state.pending_reconcile);
    assert!(state.note_changed_event(&PluginsChangedEvent {
        revision: 4,
        view: "installed".into(),
        workspace_id: Some("workspace-a".into()),
        authority_status: "ready".into(),
        row_count: 2,
        stale_cache: false,
    }));
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 4);
}

#[test]
fn plugins_view_compact_layout_snaps_focus_and_clamps_wrapped_scroll() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let snap = PluginsSnapshotResponse::from_control_message(&load_plugins_fixture(
        "plugins_snapshot_response.json",
    ))
    .expect("snap");
    let mut state = PluginsViewState::new();
    state.apply_snapshot(snap);
    state.focus = PluginsFocusPane::Detail;

    // Height < 14 switches to ListOnly and snaps focus from Detail back onto List.
    let mut short_term = Terminal::new(TestBackend::new(70, 12)).expect("short");
    short_term
        .draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
        .expect("short draw");
    assert_eq!(state.layout_mode, PluginsLayoutMode::ListOnly);
    assert_eq!(state.focus, PluginsFocusPane::List);

    // Ctrl+Tab is ignored; plain Tab stays on List in ListOnly mode.
    let _ = state.handle_key_event(
        KeyEvent::new(KeyCode::Tab, KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(state.focus, PluginsFocusPane::List);
    let _ = state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    assert_eq!(state.focus, PluginsFocusPane::List);

    // Wide terminal clamps huge detail_scroll cleanly.
    state.detail_scroll = 9999;
    let mut wide = Terminal::new(TestBackend::new(100, 24)).expect("wide");
    wide.draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
        .expect("wide draw");
    assert!(state.detail_scroll < 100);

    // List scroll follows highlighted_row_index across a 25-row page in both 60x20 Stacked and 80x24.
    let mut many_snap = PluginsSnapshotResponse::from_control_message(&load_plugins_fixture(
        "plugins_snapshot_response.json",
    ))
    .expect("snap");
    many_snap.revision = 10;
    many_snap.plugin_rows = (0..25)
        .map(|i| PluginsRowPayload {
            item_id: format!("inst-{i:02}"),
            label: format!("Plugin Item {i:02}"),
            source_id: "src-official".into(),
            badge: "enabled".into(),
            support: "supported".into(),
            effective_active: true,
            trusted: true,
            cached: true,
            stale: false,
        })
        .collect();
    many_snap.selected_item_id = None;
    state.apply_snapshot(many_snap);
    state.highlighted_row_index = 22;

    for (w, h) in [(60, 20), (80, 24)] {
        let mut term = Terminal::new(TestBackend::new(w, h)).expect("scroll term");
        term.draw(|frame| render_plugins_view(&mut state, &contract, &palette, frame))
            .expect("scroll draw");
        let text = buffer_text(&term);
        assert!(
            state.list_scroll > 0 && text.contains("Plugin Item 22"),
            "size=({w},{h}) failed to scroll highlighted row 22 into view (list_scroll={}):\n{text}",
            state.list_scroll
        );
    }
}

#[test]
fn shell_router_switches_plugins_via_f8_handles_availability_and_handoff_return() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // F8 switches natively to Plugins and requests initial refresh snapshot.
    let intent = app.handle_key_event(KeyEvent::new(KeyCode::F(8), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Plugins);
    assert_eq!(intent, ShellUiIntent::PluginsSnapshot { refresh: true });

    let snap = PluginsSnapshotResponse::from_control_message(&load_plugins_fixture(
        "plugins_snapshot_response.json",
    ))
    .expect("snap");
    app.apply_plugins_snapshot_with_refresh(snap, true);

    let mut terminal = Terminal::new(TestBackend::new(100, 26)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render plugins via router");
    assert!(buffer_text(&terminal).contains("Code Review Helper"));

    // Switch back to Console, mark plugins_available = false -> F8 falls back to Textual handoff.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    app.plugins_available = false;
    let handoff = app.handle_key_event(KeyEvent::new(KeyCode::F(8), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Console);
    assert_eq!(
        handoff,
        ShellUiIntent::UnmigratedDestination("plugins".into())
    );

    // Handoff return to "plugins" refreshes and replays late keys when plugins_available == true.
    app.plugins_available = true;
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-plugins-1".into(),
            return_destination: Some("plugins".into()),
            late_keys: Some(vec!["3".into()]),
            reason: None,
        },
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Plugins);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::PluginsSnapshot { refresh: true }));
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::PluginsCommand(cmd) if cmd.action == "set_view" && cmd.view.as_deref() == Some("marketplaces")
    )));
}
