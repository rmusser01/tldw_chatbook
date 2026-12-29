"""Regression tests for WF12: Workflows (Ctrl+8) and Console /workflow UX fixes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from loguru import logger
from textual.app import App
from textual.widgets import Button, Collapsible, OptionList, Static

from Tests.UI.test_workflows_editor import WorkflowEditorHarness, assert_hit
from tldw_chatbook.Agents.automatic_work_budget import AutomaticWorkLimits
from tldw_chatbook.Agents.goal_models import GoalBindingRef
from tldw_chatbook.DB.Workflows_DB import WorkflowsDB
from tldw_chatbook.UI.Console_Modules.workflows import workflow_view_error
from tldw_chatbook.UI.Screens.workflows_screen import _format_session_error
from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel
from tldw_chatbook.UI.Workflows_Modules.controller import WorkflowsController
from tldw_chatbook.UI.Workflows_Modules.library import ChoiceModal
from tldw_chatbook.Widgets.Console.console_workflow_setup import ConsoleWorkflowSetup
from tldw_chatbook.Widgets.Console.console_workflow_status import ConsoleWorkflowHistory
from tldw_chatbook.Workflows.authoring import WorkflowAuthoring
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.draft_session import DraftSession
from tldw_chatbook.Workflows.session import SessionError, admit_definition


@pytest.mark.asyncio
async def test_new_workflow_seeds_version_1_and_admits_after_adding_step(tmp_path):
    """F-01: WorkflowAuthoring.create and WorkflowsController.create seed version=1."""
    owner = WorkflowAuthoring(lambda: tmp_path / "authoring.sqlite3")
    try:
        revision = await owner.create("Starter recipe")
        data = json.loads(revision.raw_json)
        assert data["version"] == 1
        assert data["name"] == "Starter recipe"
        assert data["steps"] == []
        assert data["inputs"] == {}

        # Adding a valid local prompt step and saving passes admit_definition (no definition_fields).
        with_step = owner.documents.edit_steps(
            revision.raw_json, "add", "", step_type="prompt"
        )
        with_step = owner.documents.edit_field(
            with_step, "/steps/0/config/template", "Summarize the input notes"
        )
        with_step = owner.documents.edit_field(with_step, "/steps/0/retry", "0", as_json=True)
        with_step = owner.documents.edit_field(
            with_step, "/steps/0/timeout_seconds", "60", as_json=True
        )
        owner.drafts.update(with_step)
        saved = await owner.drafts.save_revision()
        admitted = admit_definition(saved)
        assert admitted["version"] == 1
        assert admitted["name"] == "Starter recipe"
    finally:
        await owner.close()

    db = WorkflowsDB(tmp_path / "controller.sqlite3")
    try:
        docs = DocumentService(db)
        drafts = DraftSession(docs)
        controller = WorkflowsController(docs, drafts)
        await controller.create("Controller recipe")
        created = json.loads(controller.head.raw_json)
        assert created["version"] == 1
        assert created["name"] == "Controller recipe"
    finally:
        await drafts.close()
        db.close()


def test_format_session_error_maps_raw_codes_to_human_messages():
    """F-01: SessionError codes are never dumped raw as snake_case into status copy."""
    msg_fields = _format_session_error(SessionError("definition_fields"))
    assert "definition_fields" not in msg_fields
    assert "version: 1" in msg_fields

    msg_steps = _format_session_error(SessionError("step_limit"))
    assert "step_limit" not in msg_steps
    assert "step" in msg_steps.lower()

    msg_model = _format_session_error(SessionError("keyless_llamacpp_unavailable"))
    assert "keyless llama.cpp" in msg_model

    msg_unknown = _format_session_error(SessionError("future_custom_code"))
    assert "future_custom_code" not in msg_unknown
    assert "future custom code" in msg_unknown

    sentence = "Run unavailable: configure a keyless llama.cpp provider and endpoint in Settings."
    assert _format_session_error(SessionError(sentence)) == sentence


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_validate_reflects_real_execution_readiness_and_run_formats_errors(tmp_path):
    """F-01 & F-02: Validate agrees with enabled Run; Run errors are human-readable."""
    harness = WorkflowEditorHarness(tmp_path, seed=False)
    # Equip harness with execution capability + services like real TldwCli.
    harness.ensure_workflow_session = lambda: None
    harness.notes_scope_service = object()
    harness.unified_mcp_service = object()
    harness.local_llm_provider_catalog_service = object()
    harness.notes_user_id = "local-user"

    async with harness.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        screen = harness.screen
        await screen._create("Valid local recipe")
        await pilot.pause()

        # Running a 0-step newly created workflow must NOT dump raw definition_fields or step_limit.
        assert await pilot.click("#workflow-run")
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        status_text = str(screen.query_one("#workflow-draft-status", Static).content)
        assert "definition_fields" not in status_text
        assert "step_limit" not in status_text
        assert "add at least one step" in status_text.lower()

        # Add a valid prompt step -> Validate on unsaved draft says Save revision to run.
        with_step = harness.workflow_documents.edit_steps(
            harness.workflow_drafts.current.raw_text, "add", "", step_type="prompt"
        )
        with_step = harness.workflow_documents.edit_field(
            with_step, "/steps/0/config/template", "Hello world"
        )
        harness.workflow_drafts.update(with_step)
        await screen._refresh_authoring()
        await pilot.pause()

        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "Run is unavailable in this authoring release." not in readiness
        assert "Save revision to run." in readiness

        # Save revision -> Validate agrees with enabled Run button.
        await screen._save()
        await pilot.pause()
        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "Run is unavailable in this authoring release." not in readiness
        assert "ready to run" in readiness.lower()
        assert not screen.query_one("#workflow-run", Button).disabled


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_empty_state_shows_new_workflow_hides_advanced_gates_more_and_focuses_control(
    tmp_path, size
):
    """F-07 & F-15: Empty Workflows at 120x40 & 80x24 has visible New workflow, hidden JSON, gated More, non-nav focus."""
    harness = WorkflowEditorHarness(tmp_path, seed=False)
    async with harness.run_test(size=size) as pilot:
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        screen = harness.screen

        # Library pane is hidden below 132 cols, yet inline New workflow button is visible and hittable.
        assert not screen.query_one("#workflows-library").display
        empty_new = screen.query_one("#workflow-empty-new", Button)
        assert empty_new.display and not empty_new.disabled
        assert_hit(screen, empty_new)

        # Advanced canonical JSON collapsible is hidden when no draft exists.
        assert not screen.query_one("#workflow-section-advanced", Collapsible).display

        # Initial focus moved off #nav-home onto the primary empty-state action.
        assert harness.focused is not None
        assert harness.focused.id != "nav-home"
        assert harness.focused is empty_new

        # More... only offers draft-independent actions when empty.
        assert await pilot.click("#workflow-more")
        await pilot.pause()
        assert isinstance(harness.screen, ChoiceModal)
        option_ids = [
            harness.screen.query_one("#workflow-dialog-choices", OptionList)
            .get_option_at_index(i)
            .id
            for i in range(
                harness.screen.query_one("#workflow-dialog-choices", OptionList).option_count
            )
        ]
        assert "new" in option_ids
        for gated in ("add", "versions", "discard", "next-issue", "previous-issue"):
            assert gated not in option_ids
        await pilot.press("escape")
        await pilot.pause()

        # Creating a workflow via the inline New workflow button reveals Advanced JSON and removes empty button.
        assert await pilot.click("#workflow-empty-new")
        await pilot.pause()
        assert isinstance(harness.screen, ChoiceModal)
        await pilot.press("D", "e", "m", "o", "enter")
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        assert screen.controller.draft is not None
        assert screen.query_one("#workflow-section-advanced", Collapsible).display
        assert not screen.query("#workflow-empty-new")


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_workflows_f1_help_shows_scope_and_shortcuts(tmp_path):
    """F-08 & F-06: WorkflowsScreen F1 help has proper title, F6/Ctrl+8, and scope contrast."""
    harness = WorkflowEditorHarness(tmp_path, seed=False)
    async with harness.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        harness.screen.action_show_workbench_help()
        await pilot.pause()
        assert isinstance(harness.screen, WorkbenchHelpPanel)
        body = str(harness.screen.query_one("#workbench-help-body", Static).content)
        assert "WorkflowsScreen Shortcuts" not in body
        assert "Workflows — Reusable local recipes" in body
        assert "Ctrl+8" in body
        assert "F6" in body
        assert "/workflow" in body
        await pilot.press("escape")
        await pilot.pause()


def test_console_workflow_view_error_strips_python_exception_name_for_known_reasons():
    """F-09: User-facing toast omits raw 'ValueError · ', while logs retain exception category."""
    logged: list[str] = []
    sink = logger.add(logged.append, level="WARNING", format="{message}")
    try:
        reason = "Add a ready local folder in F4 Settings → Workspaces."
        msg = workflow_view_error("Setup", ValueError(reason))
        assert reason in msg
        assert "ValueError" not in msg
        assert msg == f"Setup unavailable · {reason}"
        assert any("ValueError" in entry and reason in entry for entry in logged)
    finally:
        logger.remove(sink)


@pytest.mark.asyncio
async def test_console_workflow_setup_and_history_scope_and_disabled_guidance(monkeypatch):
    """F-06: Setup & History differentiate /workflow vs Ctrl+8 Workflows; History gates disabled runs inline."""
    binding = GoalBindingRef(
        workspace_id="w", binding_id="b1", locator="/tmp/project", access="rw"
    )
    host = App()
    setup = ConsoleWorkflowSetup(
        SimpleNamespace(),
        "chat-1",
        ("openai", "gpt-4o-mini"),
        AutomaticWorkLimits.from_settings("workflow_phase"),
        (((binding, 0),), (), None),
    )
    async with host.run_test(size=(120, 40)) as pilot:
        await host.push_screen(setup)
        await pilot.pause()
        subtitle = str(setup.query_one("#workflow-scope-subtitle", Static).content)
        assert "Ctrl+8 Workflows" in subtitle
        assert "SSH" in subtitle
        assert "local folder" in subtitle.lower()
        await pilot.press("escape")
        await pilot.pause()

    class EmptyHistoryService:
        def list_history(self, _chat, *, offset=0):
            return []

        async def call(self, operation, *args, **kwargs):
            return operation(*args, **kwargs)

    # Disabled in Settings: inline guidance shown, New workflow disabled.
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.Console.console_workflow_status.workflows_enabled",
        lambda: False,
    )
    host_disabled = App()
    history_disabled = ConsoleWorkflowHistory(
        SimpleNamespace(service=EmptyHistoryService()), "chat-1", None, None
    )
    async with host_disabled.run_test(size=(120, 40)) as pilot:
        await host_disabled.push_screen(history_disabled)
        await pilot.pause()
        subtitle = str(
            history_disabled.query_one("#workflow-history-subtitle", Static).content
        )
        assert "Ctrl+8 Workflows" in subtitle
        assert "SSH" in subtitle
        guidance = history_disabled.query_one("#workflow-disabled-guidance", Static)
        assert guidance.display is True
        assert "F4 Settings" in str(guidance.content)
        assert history_disabled.query_one("#workflow-new", Button).disabled is True

    # Enabled in Settings: inline guidance hidden, New workflow enabled.
    monkeypatch.setattr(
        "tldw_chatbook.Widgets.Console.console_workflow_status.workflows_enabled",
        lambda: True,
    )
    host_enabled = App()
    history_enabled = ConsoleWorkflowHistory(
        SimpleNamespace(service=EmptyHistoryService()), "chat-1", None, None
    )
    async with host_enabled.run_test(size=(120, 40)) as pilot:
        await host_enabled.push_screen(history_enabled)
        await pilot.pause()
        guidance = history_enabled.query_one("#workflow-disabled-guidance", Static)
        assert guidance.display is False
        assert history_enabled.query_one("#workflow-new", Button).disabled is False


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_validate_reports_admit_failure_and_session_blocks_and_more_noop_without_draft(
    tmp_path,
):
    """Validate surfaces admit_definition failures, active run / cleanup / quit blocks; _more_selected no-ops with no draft."""
    msg_cleanup = _format_session_error(SessionError("note_cleanup_failed"))
    assert "note_cleanup_failed" not in msg_cleanup
    assert "cleanup" in msg_cleanup.lower()

    harness = WorkflowEditorHarness(tmp_path, seed=False)
    harness.ensure_workflow_session = lambda: None
    harness.notes_scope_service = object()
    harness.unified_mcp_service = object()
    harness.local_llm_provider_catalog_service = object()
    harness.notes_user_id = "local-user"

    async with harness.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await harness.workers.wait_for_complete()
        await pilot.pause()
        screen = harness.screen

        # With draft is None, draft-dependent _more_selected actions must no-op without pushing a modal.
        assert screen.controller.draft is None
        for action in ("add", "local-drafts", "recover", "discard", "versions"):
            screen._more_selected(action)
            await pilot.pause()
            assert harness.screen is screen

        # Saved revision that passes local authoring validate() but fails admit_definition("retry_unsupported").
        await screen._create("Retry recipe")
        await pilot.pause()
        with_retry_step = harness.workflow_documents.edit_steps(
            harness.workflow_drafts.current.raw_text, "add", "", step_type="prompt"
        )
        with_retry_step = harness.workflow_documents.edit_field(
            with_retry_step, "/steps/0/config/template", "Summarize"
        )
        with_retry_step = harness.workflow_documents.edit_field(
            with_retry_step, "/steps/0/retry", "1", as_json=True
        )
        harness.workflow_drafts.update(with_retry_step)
        await screen._refresh_authoring()
        await screen._save()
        await pilot.pause()
        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "retry_unsupported" not in readiness
        assert "retries must be 0" in readiness.lower()

        # Fix retry to 0 and save revision so admit_definition succeeds.
        fixed = harness.workflow_documents.edit_field(
            harness.workflow_drafts.current.raw_text, "/steps/0/retry", "0", as_json=True
        )
        harness.workflow_drafts.update(fixed)
        await screen._refresh_authoring()
        await screen._save()
        await pilot.pause()

        # Active run blocks Validate & Run button.
        harness._workflow_session = SimpleNamespace(
            view=lambda: SimpleNamespace(state="running", message_code="")
        )
        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "another workflow run is active" in readiness.lower()
        assert screen.query_one("#workflow-run", Button).disabled is True

        # Prior note cleanup failure blocks Validate & Run button.
        harness._workflow_session = SimpleNamespace(
            view=lambda: SimpleNamespace(
                state="failed", message_code="note_cleanup_failed"
            )
        )
        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "note cleanup failure" in readiness.lower()
        assert screen.query_one("#workflow-run", Button).disabled is True

        # Quit in progress blocks Validate & Run button.
        harness._workflow_session = None
        harness._quit_in_progress = True
        await screen._activate_issue()
        await pilot.pause()
        readiness = str(screen.query_one("#workflow-readiness", Static).content)
        assert "while quitting" in readiness.lower()
        assert screen.query_one("#workflow-run", Button).disabled is True
