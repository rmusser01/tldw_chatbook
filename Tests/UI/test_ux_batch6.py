"""Regression tests for the round-6 UX batch (UX-077 remainder, UX-078)."""

from __future__ import annotations

import pytest
from textual.app import ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Input, Static


# TASK-47811: run alone, as the light tier runs each file, tests here
# failed with RecoveryRequired: raw_source_selection_changed under the
# per-test sandbox. Keep the collection-time profile instead, as
# test_reminder_form.py and test_scheduled_briefing_summary.py do.
pytestmark = pytest.mark.bootstrap_profile


# Queue filter (UX-077) ---------------------------------------------------
@pytest.mark.asyncio
async def test_queue_filter_narrows_rows_and_detail_follows_visible() -> None:
    from Tests.UI.schedules_test_helpers import (  # noqa: PLC0415
        wait_for_schedules_queue,
    )
    from Tests.UI.test_schedules_workbench import (  # noqa: PLC0415
        WorkbenchTestAppWithService,
    )
    from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import (
        QUEUE_FILTER_DEBOUNCE_SECONDS,
        SchedulesWorkbench,
    )

    async with WorkbenchTestAppWithService().run_test() as pilot:
        await pilot.app.push_screen(SchedulesWorkbench(app_instance=pilot.app))
        await wait_for_schedules_queue(pilot, rows=1)
        screen = pilot.app.screen
        assert len(screen._visible_tasks) == len(screen._tasks) == 1

        screen.query_one("#scheduling-queue-filter", Input).value = "no-such-task"
        # Debounced (task-15476): the queue table only rebuilds once the
        # filter settles, not on every keystroke.
        await pilot.pause(QUEUE_FILTER_DEBOUNCE_SECONDS + 0.1)
        assert screen._visible_tasks == []
        empty = str(
            screen.query_one("#scheduling-task-detail-empty-state", Static).render()
        )
        assert "No tasks match" in empty

        screen.query_one("#scheduling-queue-filter", Input).value = ""
        await pilot.pause(QUEUE_FILTER_DEBOUNCE_SECONDS + 0.1)
        assert len(screen._visible_tasks) == len(screen._tasks)


# Lab position indicator + autofill (UX-077/078) --------------------------
@pytest.mark.asyncio
async def test_ollama_path_autofills_when_found() -> None:
    from unittest.mock import patch

    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow

    # The window composes the llama.cpp setup view, which attaches its
    # connection owner to the app instance and reads its drafts and server
    # claims, so it needs a real one (TASK-47811; `None` raised
    # AttributeError in compose).
    app_instance = _build_test_app()

    class Harness(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield LLMManagementWindow(app_instance)

    with patch("shutil.which", return_value="/usr/local/bin/ollama"):
        app = Harness()
        async with app.run_test(size=(140, 42)) as pilot:
            await pilot.pause()
            # The Ollama body mounts, and autofills, on its first selection;
            # llama.cpp is the view that opens.
            app.query_one(LLMManagementWindow).active_view = "ollama"
            for _ in range(200):
                found = app.query("#ollama-exec-path")
                if found and found.first(Input).value:
                    break
                await pilot.pause(0.025)
            value = app.query_one("#ollama-exec-path", Input).value
            assert value == "/usr/local/bin/ollama"
