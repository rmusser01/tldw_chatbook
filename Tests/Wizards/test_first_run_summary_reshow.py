"""A Summary shown again while its rows still load reads the newer config.

TASK-34100.71 review round r1 (R1-4): ``SummaryStep.on_show`` returned early
while its first render ran. That render reads the config once, at its start,
then waits on executor work: on a cold start the embedding-model resolve
alone (``resolve_active_embedding_model``) imports the RAG chain and takes
seconds. A user who went Back, changed something and pressed Next inside that
window committed the change, but the Summary repainted the rows from the
config it had read before it. The read-back and the exit label stayed stale
until setup was left.

The code review of that fix found the opposite failure: ``on_show`` is also
Textual's ``Show`` handler, so every ordinary arrival (``show_step`` calls
``on_show`` by hand, then Textual's ``Show`` event calls it again while the
render runs) owed a second full render. Only a step that was hidden after its
render began owes one. These tests drive the step the way
``WizardContainer.show_step`` does, with Textual's own Show/Hide events.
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
    # WizardContainer hides an inactive step with its own ``.hidden`` rule.
    CSS = ".hidden { display: none; }"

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


def _arrive(step: SummaryStep) -> None:
    """What ``show_step`` does to the step it shows: unhide, call ``on_show``.

    Textual's ``Show`` event then calls ``on_show`` again, a refresh later.
    """
    step.remove_class("hidden")
    step.on_show()


def _leave(step: SummaryStep) -> None:
    """What ``show_step`` does to the step it leaves (Back or Next)."""
    step.add_class("hidden")
    step.on_hide()


class _SlowFirstResolve:
    """The cold-start model resolve: the first call blocks until released."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def __call__(self):
        self.calls += 1
        self.entered.set()
        self.release.wait(10)
        return None


def _summary_step(load_config, rag_model) -> SummaryStep:
    wizard = SimpleNamespace(
        app_instance=MagicMock(app_config={}),
        commit_config=AsyncMock(return_value=True),
        rerun=False,
        wizard_data={"welcome": {"track": "full"}},
    )
    step = SummaryStep(
        wizard=wizard,
        config=WizardStepConfig(id="summary", title="Summary", step_number=10),
        load_config=load_config,
        rag_deps_installed=lambda: True,
        speech_installed=lambda: False,
        speech_runtime_installed=lambda: False,
        rag_model=rag_model,
    )
    step.add_class("hidden")  # mounted like every step but Welcome
    return step


async def _wait_for(pilot, condition, message: str) -> None:
    for _ in range(250):
        if condition():
            return
        await pilot.pause(0.02)
    assert condition(), message


@pytest.mark.asyncio
async def test_a_reshow_while_the_rows_load_repaints_them_from_the_newer_config() -> None:
    configs = [_theme_config("textual-dark")]
    resolve = _SlowFirstResolve()
    step = _summary_step(lambda: configs[-1], resolve)
    try:
        async with _StepHost(step).run_test(size=(120, 40)) as pilot:
            _arrive(step)
            await _wait_for(
                pilot, resolve.entered.is_set, "the Summary never reached its model resolve"
            )
            assert _theme_line(step).endswith("Theme — Default dark"), _rows(step)

            # Back, a change committed on another step, Next: shown again
            # while the first render still waits on the resolve.
            _leave(step)
            await pilot.pause()
            configs.append(_theme_config("textual-light"))
            _arrive(step)
            await pilot.pause()
            resolve.release.set()

            await _wait_for(
                pilot,
                lambda: step._render_worker is not None
                and step._render_worker.is_finished
                and _theme_line(step).endswith("Default light"),
                "the re-shown Summary never repainted",
            )
            theme = _theme_line(step)
    finally:
        resolve.release.set()

    assert theme.endswith("Theme — Default light"), (
        "the Summary repainted from the config it read before the user's "
        f"change: {theme!r}"
    )


@pytest.mark.asyncio
async def test_one_arrival_renders_the_rows_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[int] = []
    resolve = _SlowFirstResolve()
    shows: list[int] = []
    original_on_show = SummaryStep.on_show

    def counting_on_show(self) -> None:
        shows.append(1)
        original_on_show(self)

    # Textual looks a handler up in the class __dict__ on every dispatch, so
    # this counts the Show event as well as show_step's call.
    monkeypatch.setattr(SummaryStep, "on_show", counting_on_show)

    def load_config():
        loads.append(1)
        return _theme_config("textual-dark")

    step = _summary_step(load_config, resolve)
    try:
        async with _StepHost(step).run_test(size=(120, 40)) as pilot:
            _arrive(step)
            await _wait_for(
                pilot, resolve.entered.is_set, "the Summary never reached its model resolve"
            )
            # The arrival is complete once Textual's Show event has also
            # reached on_show, while the first render still waits.
            await _wait_for(
                pilot, lambda: len(shows) >= 2, "Textual's Show event never arrived"
            )
            resolve.release.set()
            await _wait_for(
                pilot,
                lambda: step._render_worker is not None
                and step._render_worker.is_finished,
                "the render never finished",
            )
            # Room for a second render to start and finish, if one were owed.
            for _ in range(15):
                await pilot.pause(0.02)
            render_worker_finished = step._render_worker.is_finished
    finally:
        resolve.release.set()

    assert render_worker_finished
    assert (len(loads), resolve.calls) == (1, 1), (
        f"one arrival read the config {len(loads)} times and resolved the "
        f"model {resolve.calls} times; it must render once"
    )


@pytest.mark.asyncio
async def test_a_cancelled_render_does_not_start_the_one_it_owed() -> None:
    """A render cancelled (setup closing, the step removed) starts nothing."""
    from textual.worker import WorkerState

    loads: list[int] = []
    resolve = _SlowFirstResolve()

    def load_config():
        loads.append(1)
        return _theme_config("textual-dark")

    step = _summary_step(load_config, resolve)
    try:
        async with _StepHost(step).run_test(size=(120, 40)) as pilot:
            _arrive(step)
            await _wait_for(
                pilot, resolve.entered.is_set, "the Summary never reached its model resolve"
            )
            _leave(step)
            await pilot.pause()
            _arrive(step)  # owes a render once this one ends
            await pilot.pause()
            assert step._render_owed
            first = step._render_worker
            step.workers.cancel_group(step, "setup-summary-load")
            await _wait_for(
                pilot, lambda: first.state is WorkerState.CANCELLED, "never cancelled"
            )
            for _ in range(15):
                await pilot.pause(0.02)
            still_first = step._render_worker is first
    finally:
        resolve.release.set()

    assert still_first and len(loads) == 1, (
        f"a cancelled render started another (config read {len(loads)} times)"
    )


class _GatedResolves:
    """Each of the first ``gated`` model resolves blocks until its own release."""

    def __init__(self, gated: int) -> None:
        self.entered = [threading.Event() for _ in range(gated)]
        self.release = [threading.Event() for _ in range(gated)]
        self.calls = 0

    def __call__(self):
        index = self.calls
        self.calls += 1
        if index < len(self.entered):
            self.entered[index].set()
            self.release[index].wait(10)
        return None

    def release_all(self) -> None:
        for event in self.release:
            event.set()


@pytest.mark.asyncio
async def test_a_render_owed_while_hidden_still_owes_the_next_reshow() -> None:
    """Back, Next, Back inside render 1: the owed render 2 starts hidden.

    Render 2 reads the config while the user is still away. A change made
    after that read, then Next, must render again; the step was hidden when
    render 2 began, so that render cannot count as "seen since shown".
    """
    configs = [_theme_config("textual-dark")]
    reads: list[str] = []
    resolve = _GatedResolves(gated=2)

    def load_config():
        config = configs[-1]
        reads.append(config["general"]["default_theme"])
        return config

    step = _summary_step(load_config, resolve)
    try:
        async with _StepHost(step).run_test(size=(120, 40)) as pilot:
            _arrive(step)
            await _wait_for(
                pilot, resolve.entered[0].is_set, "render 1 never reached its resolve"
            )
            _leave(step)  # Back
            await pilot.pause()
            _arrive(step)  # Next: owes a render
            await pilot.pause()
            _leave(step)  # Back again, before render 1 ends
            await pilot.pause()
            resolve.release[0].set()  # render 1 ends; render 2 starts hidden
            await _wait_for(
                pilot, resolve.entered[1].is_set, "the owed render never started"
            )
            configs.append(_theme_config("textual-light"))  # committed elsewhere
            _arrive(step)  # Next, while render 2 still runs
            await pilot.pause()
            resolve.release[1].set()
            await _wait_for(
                pilot,
                lambda: step._render_worker is not None
                and step._render_worker.is_finished
                and _theme_line(step).endswith("Default light"),
                "the Summary kept the read-back render 2 took while hidden",
            )
            theme = _theme_line(step)
    finally:
        resolve.release_all()

    assert theme.endswith("Theme — Default light"), (reads, theme)
