"""A Summary shown again while its rows still load reads the newer config.

TASK-34100.71 review round r1 (R1-4): ``SummaryStep.on_show`` returned early
while its first render ran. That render reads the config once, at its start,
then waits on executor work: on a cold start the embedding-model resolve
alone (``resolve_active_embedding_model``) imports the RAG chain and takes
seconds. A user who went Back, changed something and pressed Next inside that
window committed the change, but the Summary repainted the rows from the
config it had read before it. The read-back and the exit label stayed stale
until setup was left.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static

from tldw_chatbook.UI.Wizards.BaseWizard import WizardStepConfig
from tldw_chatbook.UI.Wizards.first_run_summary_step import SummaryStep


class _StepHost(App):
    def __init__(self, step: SummaryStep) -> None:
        super().__init__()
        self._step = step

    def compose(self) -> ComposeResult:
        yield self._step


def _theme_config(theme: str) -> dict:
    return {"general": {"default_theme": theme}}


def _rows(step: SummaryStep) -> str:
    return str(step.query_one("#setup-summary-rows", Static).render())


def _theme_line(step: SummaryStep) -> str:
    return next(
        (line for line in _rows(step).splitlines() if " Theme — " in line), ""
    )


@pytest.mark.asyncio
async def test_a_reshow_while_the_rows_load_repaints_them_from_the_newer_config() -> None:
    configs = [_theme_config("textual-dark")]
    entered, release = threading.Event(), threading.Event()

    def slow_rag_model():
        # The cold-start resolve: the rows have painted once already.
        entered.set()
        release.wait(10)
        return None

    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config={}),
        commit_config=AsyncMock(return_value=True),
        rerun=False,
        wizard_data={"welcome": {"track": "full"}},
    )
    step = SummaryStep(
        wizard=wizard,
        config=WizardStepConfig(id="summary", title="Summary", step_number=10),
        load_config=lambda: configs[-1],
        rag_deps_installed=lambda: True,
        speech_installed=lambda: False,
        speech_runtime_installed=lambda: False,
        rag_model=slow_rag_model,
    )
    try:
        async with _StepHost(step).run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            step.on_show()
            for _ in range(200):
                if entered.is_set():
                    break
                await pilot.pause(0.02)
            assert entered.is_set(), "the Summary never reached its model resolve"
            assert _theme_line(step).endswith("Theme — Default dark"), _rows(step)

            # Back, a change committed on another step, Next: shown again
            # while the first render still waits on the resolve.
            configs.append(_theme_config("textual-light"))
            step.on_show()
            release.set()

            for _ in range(200):
                worker = step._render_worker
                if (
                    worker is not None
                    and worker.is_finished
                    and _theme_line(step).endswith("Default light")
                ):
                    break
                await pilot.pause(0.02)
            theme = _theme_line(step)
    finally:
        release.set()

    assert theme.endswith("Theme — Default light"), (
        "the Summary repainted from the config it read before the user's "
        f"change: {theme!r}"
    )
