use ratatui::{
    backend::TestBackend,
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers},
    Terminal,
};
use serde_json::json;

use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::{HomeCommandResponse, HomeNavigationPayload};
use tldw_shell::protocol::{ControlMessage, ShellHandoffReturnedEvent};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::workflows_protocol::{
    WorkflowRunPayload, WorkflowsChangedEvent, WorkflowsCommandRequest, WorkflowsCommandResponse,
    WorkflowsSnapshotResponse,
};
use tldw_shell::workflows_view::{
    render_workflows_view, WorkflowsInputMode, WorkflowsLayoutMode, WorkflowsPaneFocus,
    WorkflowsUiIntent, WorkflowsViewState,
};

const WORKFLOWS_SNAP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_snapshot_response.json");

fn load_fixture_snapshot() -> WorkflowsSnapshotResponse {
    let msg: ControlMessage = serde_json::from_str(WORKFLOWS_SNAP_JSON).expect("parse fixture");
    WorkflowsSnapshotResponse::from_control_message(&msg).expect("validate fixture")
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
fn workflows_view_navigation_modals_editing_revisions_and_run_controls() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut state = WorkflowsViewState::new();
    let mut snap = load_fixture_snapshot();
    state.apply_snapshot(snap.clone());

    // View tabs 1-4
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('2')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_view("steps")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('3')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_view("revisions")))
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('4')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_view("run")))
    );

    // Filter edit modal in library view
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('/')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(state.mode, WorkflowsInputMode::FilterEdit);
    for ch in "Daily".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_filter("Daily")))
    );
    assert_eq!(state.mode, WorkflowsInputMode::Normal);

    // New workflow modal
    state.handle_key_event(key(KeyCode::Char('n')), &contract);
    assert!(matches!(state.mode, WorkflowsInputMode::NewWorkflow { .. }));
    for ch in "Triage Flow".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::create_workflow(
            "Triage Flow"
        )))
    );

    // Switch snapshot to steps view and exercise add-step picker, duplicate, move, edit, delete
    snap.view = "steps".into();
    snap.revision += 1;
    state.apply_snapshot(snap.clone());

    state.handle_key_event(key(KeyCode::Char('a')), &contract);
    assert_eq!(
        state.mode,
        WorkflowsInputMode::AddStepPicker {
            workflow_id: "wf-001".into(),
            selected_index: 0,
        }
    );
    state.handle_key_event(key(KeyCode::Char('j')), &contract);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::add_step(
            "prompt",
            Some("step_prompt_1".into())
        )))
    );

    // Duplicate & Move Down
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('d')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::duplicate_step(
            "step_prompt_1"
        )))
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('J'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::move_step(
            "step_prompt_1",
            "down"
        )))
    );

    // Edit selected string field -> as_json = Some(false)
    state.handle_key_event(key(KeyCode::Char('e')), &contract);
    assert!(matches!(state.mode, WorkflowsInputMode::EditField { .. }));
    state.handle_key_event(key(KeyCode::Char('!')), &contract);
    let edit_intent = state.handle_key_event(key(KeyCode::Enter), &contract);
    assert_eq!(
        edit_intent,
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::edit_field(
            "/steps/0/config/template",
            "Summarize key findings from {{inputs.topic}}!",
            Some(false)
        )))
    );

    // Delete step confirmation modal
    state.handle_key_event(key(KeyCode::Char('x')), &contract);
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::ConfirmDeleteStep { .. }
    ));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::delete_step(
            "step_prompt_1"
        )))
    );

    // Revisions view: Enter inspects selected revision
    snap.view = "revisions".into();
    snap.revision += 1;
    state.apply_snapshot(snap.clone());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::inspect_revision(
            "rev-002"
        )))
    );

    // Run view: approval effect binds exact pending_effect_digest
    let digest = "a".repeat(64);
    snap.view = "run".into();
    snap.revision += 1;
    snap.run_view = Some(WorkflowRunPayload {
        run_id: "run-42".into(),
        workflow_id: "wf-001".into(),
        revision_id: "rev-002".into(),
        step_id: "step_notes_2".into(),
        state: "approval".into(),
        message_code: "awaiting_approval".into(),
        review_instructions: String::new(),
        review_text: String::new(),
        note_id: String::new(),
        pending_effect_summary: "note: Create local note".into(),
        pending_effect_digest: digest.clone(),
        can_cancel: true,
        can_answer_review: false,
        can_answer_effect: true,
    });
    state.apply_snapshot(snap);

    // 'y' opens ConfirmEffect modal, then 'y' sends exact digest
    state.handle_key_event(key(KeyCode::Char('y')), &contract);
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::ConfirmEffect { .. }
    ));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_effect(
            "run-42",
            "step_notes_2",
            digest.clone(),
            true
        )))
    );

    // 'N' denies effect directly with exact digest
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('N'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_effect(
            "run-42",
            "step_notes_2",
            digest,
            false
        )))
    );

    // 'X' cancels active run
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('X'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::cancel_run("run-42")))
    );
}

#[test]
fn workflows_view_handles_release_ctrl_c_monotonicity_and_stale_modals() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut state = WorkflowsViewState::new();
    let mut snap = load_fixture_snapshot();
    snap.revision = 10;
    state.apply_snapshot(snap.clone());

    // Release key must be ignored
    let rel = KeyEvent {
        code: KeyCode::Char('q'),
        modifiers: KeyModifiers::NONE,
        kind: KeyEventKind::Release,
        state: KeyEventState::NONE,
    };
    assert_eq!(
        state.handle_key_event(rel, &contract),
        WorkflowsUiIntent::None
    );

    // Ctrl+C cancels inline modal without quitting, then quits in Normal mode
    state.handle_key_event(key(KeyCode::Char('n')), &contract);
    assert!(matches!(state.mode, WorkflowsInputMode::NewWorkflow { .. }));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract
        ),
        WorkflowsUiIntent::None
    );
    assert_eq!(state.mode, WorkflowsInputMode::Normal);
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            &contract
        ),
        WorkflowsUiIntent::Quit
    );

    // Monotonicity: stale revision 8 is ignored
    let mut stale = snap.clone();
    stale.revision = 8;
    stale.status_line = "STALE".into();
    state.apply_snapshot(stale);
    assert_eq!(state.snapshot.as_ref().unwrap().revision, 10);

    // workflows.changed sets pending_reconcile only when advancing
    let adv_evt = WorkflowsChangedEvent {
        revision: 12,
        view: "library".into(),
        total_workflows_count: 2,
        issue_count: 0,
        draft_status: "dirty".into(),
        run_state: "idle".into(),
    };
    assert!(state.note_changed_event(&adv_evt));
    assert!(state.pending_reconcile);
    assert!(!state.note_changed_event(&WorkflowsChangedEvent {
        revision: 11,
        ..adv_evt
    }));

    // Stale ConfirmEffect modal auto-cancels if pending_effect_digest changes
    let digest_a = "a".repeat(64);
    let digest_b = "b".repeat(64);
    snap.revision = 12;
    snap.view = "run".into();
    snap.run_view = Some(WorkflowRunPayload {
        run_id: "run-9".into(),
        workflow_id: "wf-001".into(),
        revision_id: "rev-002".into(),
        step_id: "step-1".into(),
        state: "approval".into(),
        message_code: String::new(),
        review_instructions: String::new(),
        review_text: String::new(),
        note_id: String::new(),
        pending_effect_summary: "file: Read local text file".into(),
        pending_effect_digest: digest_a,
        can_cancel: true,
        can_answer_review: false,
        can_answer_effect: true,
    });
    state.apply_snapshot(snap.clone());
    state.handle_key_event(key(KeyCode::Char('y')), &contract);
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::ConfirmEffect { .. }
    ));

    snap.revision = 13;
    snap.run_view.as_mut().unwrap().pending_effect_digest = digest_b;
    state.apply_snapshot(snap);
    assert_eq!(state.mode, WorkflowsInputMode::Normal);

    // Command response without snapshot triggers reconcile and sets notice
    state.apply_command_response(WorkflowsCommandResponse {
        action: "save_revision".into(),
        accepted: true,
        revision: 14,
        status: "ok".into(),
        message: "Saved rev".into(),
        severity: "information".into(),
        reason: None,
        snapshot: None,
    });
    assert!(state.pending_reconcile);
    assert_eq!(state.latest_known_revision, 14);
}

#[test]
fn shell_router_switches_workflows_via_ctrl_8_routes_home_deep_link_and_handles_availability() {
    let contract = ShellContract::load_embedded().expect("contract");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // Ctrl+8 switches to Workflows and requests initial refresh snapshot
    let intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('8'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Workflows);
    assert_eq!(intent, ShellUiIntent::WorkflowsSnapshot { refresh: true });

    // Home deep-link with workflow_id & view emits WorkflowsCommand(apply_nav_context)
    app.active = NativeDestination::Home;
    let nav_resp = HomeCommandResponse {
        action: "open_target".into(),
        accepted: true,
        revision: 3,
        persisted: Some(false),
        reason: None,
        snapshot: None,
        navigation: Some(HomeNavigationPayload {
            target_route: "workflows".into(),
            screen_context: json!({ "workflow_id": "wf-001", "view": "steps" })
                .as_object()
                .expect("object")
                .clone(),
        }),
    };
    let nav_intent = app.apply_home_command_response(nav_resp, &contract);
    assert_eq!(app.active, NativeDestination::Workflows);
    assert_eq!(
        nav_intent,
        ShellUiIntent::WorkflowsCommand(Box::new(WorkflowsCommandRequest::apply_nav_context(
            Some("wf-001".into()),
            Some("steps".into())
        )))
    );

    // When workflows_available == false, Ctrl+8 falls back to UnmigratedDestination("workflows")
    app.active = NativeDestination::Console;
    app.workflows_available = false;
    let handoff = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('8'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(
        handoff,
        ShellUiIntent::UnmigratedDestination("workflows".into())
    );

    // Re-enable and verify handoff return refreshes Workflows
    app.workflows_available = true;
    let outcome = app.apply_handoff_return(
        &ShellHandoffReturnedEvent {
            handoff_id: "ho-wf-1".into(),
            return_destination: Some("workflows".into()),
            late_keys: None,
            reason: None,
        },
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Workflows);
    assert!(outcome
        .intents
        .contains(&ShellUiIntent::WorkflowsSnapshot { refresh: true }));
}

#[test]
fn workflows_view_renders_across_sizes_and_sanitizes_ansi_osc_c1() {
    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut state = WorkflowsViewState::new();
    let mut snap = load_fixture_snapshot();
    snap.workflow_rows[0].name = "Daily \x1b[31mPaper\x1b[0m \x1b]0;evil\x07\u{009b}Digest".into();
    snap.selected_workflow_detail.as_mut().unwrap().name = snap.workflow_rows[0].name.clone();
    state.apply_snapshot(snap);

    // Wide split layout (110x28)
    let mut wide = Terminal::new(TestBackend::new(110, 28)).expect("wide");
    wide.draw(|frame| render_workflows_view(&mut state, &contract, &palette, frame))
        .expect("draw wide");
    assert_eq!(state.last_layout_mode, WorkflowsLayoutMode::Split);
    let wide_txt = buffer_text(&wide);
    assert!(wide_txt.contains("Daily Paper Digest") || wide_txt.contains("Daily Paper"));
    assert!(!wide_txt.contains('\x1b'));
    assert!(!wide_txt.contains('\u{009b}'));

    // 80-col footer & stacked layout
    let mut med = Terminal::new(TestBackend::new(80, 24)).expect("med");
    med.draw(|frame| render_workflows_view(&mut state, &contract, &palette, frame))
        .expect("draw med");
    assert_eq!(state.last_layout_mode, WorkflowsLayoutMode::Stacked);

    // Compact ListOnly snaps focus back to List
    state.focus = WorkflowsPaneFocus::Inspector;
    let mut narrow = Terminal::new(TestBackend::new(60, 14)).expect("narrow");
    narrow
        .draw(|frame| render_workflows_view(&mut state, &contract, &palette, frame))
        .expect("draw narrow");
    assert_eq!(state.last_layout_mode, WorkflowsLayoutMode::ListOnly);
    assert_eq!(state.focus, WorkflowsPaneFocus::List);

    // Also render via unified render_shell_app
    let mut app = ShellAppState::new(NativeDestination::Workflows);
    app.apply_workflows_snapshot(load_fixture_snapshot());
    let mut shell_term = Terminal::new(TestBackend::new(110, 28)).expect("shell");
    shell_term
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("draw shell");
    let shell_txt = buffer_text(&shell_term);
    assert!(shell_txt.contains("Daily Paper Digest"));
}

#[test]
fn workflows_view_r1_regressions_view_gating_json_validation_ctrl_guards_workflow_binding_paging_and_footer(
) {
    use tldw_shell::workflows_protocol::WorkflowStepFieldPayload;

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");

    // 1. Loading-state footer only advertises implemented Refresh + quit (ADR-299)
    let mut empty_state = WorkflowsViewState::new();
    let mut load_term = Terminal::new(TestBackend::new(80, 12)).expect("load_term");
    load_term
        .draw(|frame| render_workflows_view(&mut empty_state, &contract, &palette, frame))
        .expect("draw loading");
    let load_txt = buffer_text(&load_term);
    assert!(load_txt.contains("Refresh"));
    assert!(!load_txt.contains("Filter"));
    assert!(!load_txt.contains("New"));

    // 2. C1: Run & step actions are gated to their respective views
    let mut state = WorkflowsViewState::new();
    let mut snap = load_fixture_snapshot();
    let digest = "d".repeat(64);
    snap.view = "library".into();
    snap.run_view = Some(WorkflowRunPayload {
        run_id: "run-99".into(),
        workflow_id: "wf-001".into(),
        revision_id: "rev-002".into(),
        step_id: "step_prompt_1".into(),
        state: "approval".into(),
        message_code: String::new(),
        review_instructions: String::new(),
        review_text: String::new(),
        note_id: String::new(),
        pending_effect_summary: "note: Create local note".into(),
        pending_effect_digest: digest.clone(),
        can_cancel: true,
        can_answer_review: false,
        can_answer_effect: true,
    });
    state.apply_snapshot(snap.clone());

    // In library view, y/N/X and a/d/K/J/x/e must NOT fire run or step actions
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('N'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('X'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('a')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('d')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('x')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('e')), &contract),
        WorkflowsUiIntent::None
    );
    assert_eq!(state.mode, WorkflowsInputMode::Normal);

    // 3. C2: Integer & boolean fields validate client-side before sending as_json=true
    snap.view = "steps".into();
    snap.revision += 1;
    snap.selected_step_detail.as_mut().unwrap().fields = vec![
        WorkflowStepFieldPayload {
            pointer: "/steps/0/config/max_tokens".into(),
            label: "Maximum output tokens".into(),
            value_text: "512".into(),
            value_type: "integer".into(),
            required: true,
            multiline: false,
            editable: true,
        },
        WorkflowStepFieldPayload {
            pointer: "/steps/0/config/extract_text".into(),
            label: "Extract text".into(),
            value_text: "true".into(),
            value_type: "boolean".into(),
            required: true,
            multiline: false,
            editable: true,
        },
    ];
    state.apply_snapshot(snap.clone());

    // Open EditField on integer field, append invalid 'a', Enter must reject & keep modal open
    state.handle_key_event(key(KeyCode::Char('e')), &contract);
    assert!(matches!(state.mode, WorkflowsInputMode::EditField { .. }));
    state.handle_key_event(key(KeyCode::Char('a')), &contract);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::None
    );
    assert!(matches!(state.mode, WorkflowsInputMode::EditField { .. }));
    assert!(state.notice.as_ref().is_some_and(|n| n.is_error));

    // Backspace 'a' -> valid integer "512" -> emits as_json=Some(true)
    state.handle_key_event(key(KeyCode::Backspace), &contract);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::edit_field(
            "/steps/0/config/max_tokens",
            "512",
            Some(true)
        )))
    );
    assert_eq!(state.mode, WorkflowsInputMode::Normal);

    // Cycle to boolean field with ']', verify invalid "True" rejected and "false" accepted
    state.handle_key_event(key(KeyCode::Char(']')), &contract);
    assert_eq!(state.selected_field_index, 1);
    state.handle_key_event(key(KeyCode::Char('e')), &contract);
    for _ in 0..4 {
        state.handle_key_event(key(KeyCode::Backspace), &contract);
    }
    for ch in "True".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::None
    );
    assert!(matches!(state.mode, WorkflowsInputMode::EditField { .. }));
    for _ in 0..4 {
        state.handle_key_event(key(KeyCode::Backspace), &contract);
    }
    for ch in "false".chars() {
        state.handle_key_event(key(KeyCode::Char(ch)), &contract);
    }
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::edit_field(
            "/steps/0/config/extract_text",
            "false",
            Some(true)
        )))
    );

    // 4. I3: Ctrl+1..5 inside AddStepPicker and Ctrl+Y inside ConfirmDeleteStep are ignored
    state.handle_key_event(key(KeyCode::Char('a')), &contract);
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::AddStepPicker { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
            &contract
        ),
        WorkflowsUiIntent::None
    );
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::AddStepPicker { .. }
    ));

    // I4: Background snapshot switching workflow_id cancels AddStepPicker
    let mut switched = snap.clone();
    switched.revision += 1;
    switched.selected_workflow_id = "wf-002".into();
    switched.workflow_rows[0].is_selected = false;
    switched.workflow_rows[1].is_selected = true;
    switched
        .selected_workflow_detail
        .as_mut()
        .unwrap()
        .workflow_id = "wf-002".into();
    state.apply_snapshot(switched);
    assert_eq!(state.mode, WorkflowsInputMode::Normal);

    // Ctrl+Y inside ConfirmDeleteStep must NOT delete
    state.handle_key_event(key(KeyCode::Char('x')), &contract);
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::ConfirmDeleteStep { .. }
    ));
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL),
            &contract
        ),
        WorkflowsUiIntent::None
    );
    assert!(matches!(
        state.mode,
        WorkflowsInputMode::ConfirmDeleteStep { .. }
    ));
    state.handle_key_event(key(KeyCode::Esc), &contract);

    // 5. I5: PageDown in List pane persists across draw instead of snapping back to selection 0
    let mut big = load_fixture_snapshot();
    big.revision = 50;
    big.workflow_rows.clear();
    for i in 0..30 {
        big.workflow_rows
            .push(tldw_shell::workflows_protocol::WorkflowSummaryRowPayload {
                workflow_id: format!("wf-{i:03}"),
                head_revision_id: format!("rev-{i:03}"),
                name: format!("Workflow #{i:02}"),
                step_count: 1,
                is_dirty: false,
                is_selected: i == 0,
            });
    }
    big.total_workflows_count = 30;
    big.selected_workflow_id = "wf-000".into();
    big.selected_workflow_detail.as_mut().unwrap().workflow_id = "wf-000".into();
    state.apply_snapshot(big);
    state.handle_key_event(key(KeyCode::PageDown), &contract);
    assert!(!state.list_follow_selection);
    let mut page_term = Terminal::new(TestBackend::new(110, 14)).expect("page_term");
    page_term
        .draw(|frame| render_workflows_view(&mut state, &contract, &palette, frame))
        .expect("draw paged");
    assert_eq!(state.list_scroll, 10);

    // 6. Human review accept/reject in Run view ('y' and 'N')
    let mut review_snap = load_fixture_snapshot();
    review_snap.revision = 60;
    review_snap.view = "run".into();
    review_snap.run_view = Some(WorkflowRunPayload {
        run_id: "run-rev".into(),
        workflow_id: "wf-001".into(),
        revision_id: "rev-002".into(),
        step_id: "step_human".into(),
        state: "review".into(),
        message_code: "awaiting_review".into(),
        review_instructions: "Check \x1b[31moutput\x1b[0m".into(),
        review_text: "Draft".into(),
        note_id: String::new(),
        pending_effect_summary: String::new(),
        pending_effect_digest: String::new(),
        can_cancel: true,
        can_answer_review: true,
        can_answer_effect: false,
    });
    state.apply_snapshot(review_snap);
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y')), &contract),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_review(
            "run-rev",
            "step_human",
            true,
            None
        )))
    );
    assert_eq!(
        state.handle_key_event(
            KeyEvent::new(KeyCode::Char('N'), KeyModifiers::SHIFT),
            &contract
        ),
        WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_review(
            "run-rev",
            "step_human",
            false,
            None
        )))
    );
}
