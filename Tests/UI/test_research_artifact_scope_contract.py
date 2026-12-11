"""Research Runs artifact loading through the real scope contract (TASK-37330).

``ResearchScopeService.get_artifact`` takes ``run_id`` and ``artifact_name``
as keyword-only arguments. The controller used to pass them positionally,
so every Local artifact load (including the report a Load Bundle opens by
default) raised ``TypeError`` before anything rendered. The permissive fake
in ``test_research_screen.py`` accepted positional arguments and hid it.

These tests drive the real controller against the real scope service and a
real SQLite-backed ``LocalResearchService``; the contract test checks every
controller call against the real service signature.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from textual.widgets import Button, Input, ListView, Static

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.Research_Interop.local_research_service import LocalResearchService
from tldw_chatbook.Research_Interop.research_scope_service import ResearchScopeService
from tldw_chatbook.UI.Research_Modules.research_controller import ResearchController
from tldw_chatbook.UI.Screens.research_screen import ResearchScreen


def _local_with_artifacts(path):
    local = LocalResearchService(path)
    local.create_run(id="run-a", query="LOCAL A ALPHA", status="completed")
    local.create_run(id="run-b", query="LOCAL B BRAVO", status="completed")
    for run_id, label in (("run-a", "A"), ("run-b", "B")):
        local.save_artifact(
            run_id,
            artifact_name="plan.json",
            content_type="application/json",
            content={"query": f"{label} plan"},
        )
        local.save_artifact(
            run_id,
            artifact_name="report.md",
            content_type="text/markdown",
            content=f"{label} owned report",
        )
        local.save_artifact(
            run_id,
            artifact_name="notes.md",
            content_type="text/markdown",
            content=f"{label} owned notes",
        )
    return local


# Every controller call, with arguments a caller would pass. Each one is checked
# against the real ``ResearchScopeService`` signature, so a double that is more
# permissive than the real API cannot hide a calling-convention mismatch.
# (controller method, scope method it calls, arguments)
_CONTROLLER_CALLS = [
    ("load_runs", "list_runs", ("local",), {"limit": 5}),
    ("create_run", "create_run", ("local", {"query": "q"}), {}),
    ("get_run", "get_run", ("local", "run-a"), {}),
    ("pause_run", "pause_run", ("local", "run-a"), {}),
    ("resume_run", "resume_run", ("local", "run-a"), {}),
    ("cancel_run", "cancel_run", ("local", "run-a"), {}),
    ("get_bundle", "get_bundle", ("local", "run-a"), {}),
    ("get_artifact", "get_artifact", ("local", "run-a", "report.md"), {}),
    (
        "patch_and_approve_checkpoint",
        "patch_and_approve_checkpoint",
        ("server", "run-a", "cp-1", {"a": 1}),
        {},
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method, scope_method, args, kwargs",
    _CONTROLLER_CALLS,
    ids=[row[0] for row in _CONTROLLER_CALLS],
)
async def test_controller_calls_match_the_real_scope_signature(
    method, scope_method, args, kwargs
):
    scope = create_autospec(ResearchScopeService, instance=True)
    controller = ResearchController(scope)

    await getattr(controller, method)(*args, **kwargs)

    getattr(scope, scope_method).assert_called_once()


@pytest.mark.asyncio
async def test_controller_stream_call_matches_the_real_scope_signature():
    scope = create_autospec(ResearchScopeService, instance=True)
    controller = ResearchController(scope)

    events = [event async for event in controller.stream_run_events("server", "r")]

    assert events == []
    scope.stream_run_events.assert_called_once()


@pytest.mark.asyncio
async def test_controller_loads_local_artifacts_through_the_real_scope(tmp_path):
    local = _local_with_artifacts(tmp_path / "research.sqlite3")
    try:
        scope = ResearchScopeService(local_service=local, server_service=None)
        controller = ResearchController(scope)

        report = await controller.get_artifact("local", "run-a", "report.md")
        notes = await controller.get_artifact("local", "run-b", "notes.md")
        missing = await controller.get_artifact("local", "run-a", "absent.md")
    finally:
        local.close()

    assert report["run_id"] == "run-a"
    assert report["artifact_name"] == "report.md"
    assert report["content"] == "A owned report"
    assert notes["run_id"] == "run-b"
    assert notes["content"] == "B owned notes"
    assert missing is None


async def _until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


def _text(window, selector):
    return str(window.query_one(selector, Static).render())


class _Harness(ConsolidatedCSSApp):
    CSS_PATH = BUNDLED_STYLESHEET

    def __init__(self, scope, local):
        super().__init__()
        self.context = SimpleNamespace(
            research_scope_service=scope, local_research_service=local
        )

    async def on_mount(self):
        await self.push_screen(ResearchScreen(self.context))


async def _press(pilot, window, button_id, expected_status):
    window.query_one(f"#{button_id}", Button).press()
    await _until(
        lambda: (
            window.status_message == expected_status or pilot.app._exception is not None
        )
    )
    if pilot.app._exception is not None:
        raise pilot.app._exception


@pytest.mark.asyncio
@private_profile_test
async def test_mounted_load_bundle_and_artifact_show_real_local_content(
    request, tmp_path, monkeypatch
):
    local = _local_with_artifacts(tmp_path / "research.sqlite3")
    scope = ResearchScopeService(local_service=local, server_service=None)
    app = _Harness(scope, local)
    try:
        async with app.run_test(size=(160, 50)) as pilot:
            window = app.screen.query_one("#research-window")
            monkeypatch.setattr(window, "_start_local_engine", lambda run_id: None)
            await window.load_runs("local")
            view = window.query_one("#research-run-list", ListView)
            view.focus()
            view.index = next(
                i
                for i, row in enumerate(view.children)
                if row.id == "research-run-run-b"
            )
            await pilot.press("enter")
            await _until(
                lambda: (
                    window.selected_run is not None
                    and window.selected_run["id"] == "run-b"
                )
            )

            # Load Bundle opens the run's default report through the scope.
            await _press(
                pilot,
                window,
                "research-load-bundle",
                "Loaded research bundle for run-b.",
            )
            await pilot.pause()
            assert window.current_source == "local"
            assert window.current_bundle["run"]["id"] == "run-b"
            assert window.current_artifact["run_id"] == "run-b"
            assert window.current_artifact["artifact_name"] == "report.md"
            assert window.query_one("#research-artifact-name", Input).value == (
                "report.md"
            )
            assert "B owned report" in _text(window, "#research-artifact-detail")

            # A named artifact loads that run's own persisted content.
            window.query_one("#research-artifact-name", Input).value = "notes.md"
            await _press(
                pilot,
                window,
                "research-load-artifact",
                "Loaded research artifact notes.md.",
            )
            await pilot.pause()
            assert window.current_artifact["run_id"] == "run-b"
            assert window.current_artifact["content"] == "B owned notes"
            assert "B owned notes" in _text(window, "#research-artifact-detail")
            assert "A owned" not in _text(window, "#research-artifact-detail")

            # A name the run does not have keeps the established empty outcome.
            window.query_one("#research-artifact-name", Input).value = "absent.md"
            await _press(
                pilot,
                window,
                "research-load-artifact",
                "Loaded research artifact absent.md.",
            )
            await pilot.pause()
            assert window.current_artifact is None
            assert "B owned notes" not in _text(window, "#research-artifact-detail")
    finally:
        local.close()
