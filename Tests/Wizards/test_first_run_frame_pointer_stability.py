"""TASK-34100.12 re-review 3: nothing transient moves the tall Provider list.

Provider's pinned top in the tall tier may depend only on the terminal's
height, the frame's permanent chrome (border, title, tracker, nav) and the
rows above the list at the current width (coordinator ruling, re-review 3).
Re-review 2's measured reserve took the whole frame instead, so every line
that comes and goes below the step -- the pinned step error, the busy line,
the save status, the returned-to-Provider notice, a key refusal -- moved the
panel, and the first click of a double-click (which clears the error) moved
the list under the second: 9 of 9 tries moved it, 6 picked the wrong
provider.

Each case turns one transient source on and off at a size where Provider's
top is below row 0, checks that neither the panel's top nor the list moves,
and double-clicks a provider in the list's middle the way a mouse user does.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual.screen import Screen
from textual.widgets import Input

from Tests.Wizards.provider_step_harness import (
    WizardHost,
    app_instance,
    current_step,
    key_input,
    pick_provider,
    pinned_error,
    provider_list,
    wait_for_step,
    wait_until,
)
from tldw_chatbook.Chat import local_server_discovery
from tldw_chatbook.Chat.local_server_discovery import DiscoveredLocalServer
from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
    ModelDiscoveryError,
    ModelDiscoveryResult,
)
from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state
from tldw_chatbook.UI.Wizards.first_run_busy_status import SetupBusyStatus
from tldw_chatbook.UI.Wizards.FirstRunSetupWizard import (
    FirstRunSetupWizard,
    SetupWizardContainer,
)

pytestmark = pytest.mark.bootstrap_profile

#: Sizes where Provider's top sits below row 0, so a moving top would show.
SIZES = ((220, 100), (120, 90), (210, 80))
SOURCES = (
    "pinned-error",
    "busy-line",
    "save-status",
    "returned-notice",
    "key-refusal",
    "late-discovery",
)
#: The gap between the two clicks of a double-click (the reviewer's probe).
DOUBLE_CLICK_GAP = 0.15


def _refused_key(**kwargs) -> ModelDiscoveryResult:
    return ModelDiscoveryResult(
        provider=kwargs.get("provider", "openai"),
        provider_list_key=None,
        endpoint_fingerprint=None,
        status="error",
        error=ModelDiscoveryError(
            kind="missing_credentials",
            message="401 unauthorized",
            recovery_hint="",
            category="unauthorized",
        ),
    )


async def _no_servers(_config, **_kwargs):
    return ()


def _wizard() -> FirstRunSetupWizard:
    draft = wizard_state.SetupDraft(
        version=wizard_state.SETUP_DRAFT_VERSION,
        track=wizard_state.TRACK_QUICK,
        active_step_id=wizard_state.STEP_PROVIDER,
        values={wizard_state.STEP_WELCOME: {"track": wizard_state.TRACK_QUICK}},
    )
    wizard = FirstRunSetupWizard(app_instance(), resume_draft=draft)

    async def discover_models(**kwargs):
        return _refused_key(**kwargs)

    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=discover_models
    )
    return wizard


async def _settle(pilot, rounds: int = 10) -> None:
    for _ in range(rounds):
        await pilot.pause(0.02)
    await pilot.wait_for_scheduled_animations()
    await pilot.pause()


def _row_y(choices, option_id: str) -> int:
    line = choices._index_to_line[choices.get_option_index(option_id)]
    return choices.content_region.y + line - int(choices.scroll_y)


def _middle_provider(step, choices, *, avoid: tuple[str, ...]) -> str:
    """A provider row in the middle of the rows on screen."""
    region = choices.content_region
    shown = [
        str(option.id)
        for option in (
            choices.get_option_at_index(index) for index in range(choices.option_count)
        )
        if str(option.id or "").startswith("provider-")
        and not option.disabled
        and str(option.id) not in avoid
        and region.y <= _row_y(choices, str(option.id)) < region.bottom
        and step.region.y <= _row_y(choices, str(option.id)) < step.region.bottom
    ]
    assert shown, "no provider row on screen"
    return shown[len(shown) // 2]


class _Source:
    """One transient line: what turns it on and off, and whether a pick ends it."""

    def __init__(self, name: str, wizard: FirstRunSetupWizard, monkeypatch) -> None:
        self.name = name
        self.wizard = wizard
        self.monkeypatch = monkeypatch
        self.gate = threading.Event()  # late discovery: the scan's own loop waits
        self.cleared_by_pick = name in {"pinned-error", "returned-notice"}

    def install(self) -> None:
        found = DiscoveredLocalServer("llama_cpp", "http://127.0.0.1:9099", ("qwen",))
        gate = self.gate
        late = self.name == "late-discovery"

        async def scan(_config, **_kwargs):
            if late:
                await asyncio.to_thread(gate.wait, 10)
                return (found,)
            return ()

        self.monkeypatch.setattr(local_server_discovery, "discover_local_servers", scan)

    async def on(self, pilot) -> None:
        wizard = self.wizard
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        if self.name == "pinned-error":
            await pick_provider(pilot, step, "custom")
            step.query_one("#setup-provider-endpoint", Input).value = "htp://127.0.0.1:9099"
            await pilot.pause()
            await pilot.press("ctrl+n")
            await wait_until(pilot, lambda: "valid address" in pinned_error(wizard))
        elif self.name == "busy-line":
            busy = wizard.query_one(SetupBusyStatus)
            busy.start("Saving your provider settings…")
            await wait_until(pilot, lambda: bool(busy.display))
        elif self.name == "save-status":
            container._show_provider_save_status("Saving your provider settings…")
        elif self.name == "returned-notice":
            self.monkeypatch.setattr(
                container,
                "provider_probe_failure",
                lambda: wizard_state.PROVIDER_PROBE_CONNECTION,
            )
            for step_id in (wizard_state.STEP_MODEL, wizard_state.STEP_PROVIDER):
                container.show_step(container._step_index_for_id(step_id))
                await wait_for_step(pilot, wizard, step_id)
                await _settle(pilot)
            assert pinned_error(wizard), "precondition: the returned notice shows"
        elif self.name == "key-refusal":
            await pick_provider(pilot, step, "openai")
            field = key_input(step)
            field.focus()
            field.value = "sk-proj-" + "a" * 40
            await pilot.pause()
            await pilot.click("#setup-provider-check-key")
            status = step.query_one("#setup-provider-probe-status")
            await wait_until(pilot, lambda: str(status.render()).startswith("✗"))
            wizard.query_one("#wizard-next").focus()
            await pilot.pause()
            await pilot.press("ctrl+n")
            await wait_until(pilot, lambda: "rejected this key" in pinned_error(wizard))
        elif self.name == "late-discovery":
            self.gate.set()
            choices = provider_list(step)
            await wait_until(
                pilot,
                lambda: any(
                    str(choices.get_option_at_index(index).id) == "found-0"
                    for index in range(choices.option_count)
                ),
            )
        await _settle(pilot)

    async def off(self, pilot) -> None:
        wizard = self.wizard
        container = wizard.query_one(SetupWizardContainer)
        if self.name == "busy-line":
            wizard.query_one(SetupBusyStatus).stop()
        elif self.name == "save-status":
            container._show_provider_save_status("")
        elif self.name == "key-refusal":
            _container, step = current_step(wizard)
            field = key_input(step)
            field.focus()
            await pilot.press("b")
            await wait_until(pilot, lambda: not pinned_error(wizard))
        await _settle(pilot)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("size", SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
async def test_a_transient_line_never_moves_the_provider_list(size, source, monkeypatch):
    """Re-review 3, item 1: the list stays put, and a double-click picks its row."""
    wizard = _wizard()
    transient = _Source(source, wizard, monkeypatch)
    transient.install()
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot)
        container = wizard.query_one(SetupWizardContainer)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        where = f"{size[0]}x{size[1]} {source}"
        resting = (container.region.y, choices.region.y)
        assert resting[0] > 0, f"{where}: precondition: Provider's top is below row 0"

        def placed() -> tuple[int, int]:
            return (container.region.y, choices.region.y)

        await transient.on(pilot)
        assert placed() == resting, (
            f"{where}: with the line shown, (panel top, list y) went {resting} -> {placed()}"
        )
        if source == "key-refusal":
            await transient.off(pilot)
            assert placed() == resting, f"{where}: editing the key moved {resting} -> {placed()}"

        target = _middle_provider(
            step, choices, avoid=("provider-custom", "provider-openai", "provider-llama_cpp")
        )
        x = choices.content_region.x + 4
        first = _row_y(choices, target)
        await pilot.click(offset=(x, first))
        await pilot.pause(DOUBLE_CLICK_GAP)
        second = _row_y(choices, target)
        await pilot.click(offset=(x, first))
        await _settle(pilot)
        assert (second, step.selected_provider_key) == (
            first,
            target.removeprefix("provider-"),
        ), (
            f"{where}: the first click moved {target}'s row {first} -> {second}; "
            f"the double-click picked {step.selected_provider_key!r}"
        )
        if transient.cleared_by_pick:
            assert not pinned_error(wizard), f"{where}: the pick left the line shown"
        elif source != "key-refusal":
            await transient.off(pilot)
        assert placed() == resting, (
            f"{where}: after the line went, (panel top, list y) went {resting} -> {placed()}"
        )


# -- Re-review 3, item 2: Provider's first frame is where it settles ---------


def _opened_on(step_id: str) -> FirstRunSetupWizard:
    draft = wizard_state.SetupDraft(
        version=wizard_state.SETUP_DRAFT_VERSION,
        track=wizard_state.TRACK_QUICK,
        active_step_id=step_id,
        values={wizard_state.STEP_WELCOME: {"track": wizard_state.TRACK_QUICK}},
    )
    return FirstRunSetupWizard(app_instance(), resume_draft=draft)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("from-welcome", "back-after-resize"))
@pytest.mark.parametrize("size", ((220, 100), (120, 90)), ids=lambda size: f"{size[0]}x{size[1]}")
async def test_providers_first_painted_frame_is_where_it_settles(size, path, monkeypatch):
    """Re-review 3, item 2: no frame of Provider paints 1-2 rows off.

    On arrival the panel was placed from the outgoing step's measured frame
    (Welcome's includes its footer) and a fixed guess at Provider's head
    (5 rows where 4 lay out at 220 columns), or, on Back after a resize on
    Model, the head as laid out at the old width; the first fit corrected it
    about 35 ms later, after a paint: 12 -> 14 at 220x100 from Welcome, 6 ->
    8 at 120x90, 14 -> 13 on Back after a resize. Back here follows a resize
    on Model to 90 or 80 columns, where the intro wraps onto a second row.
    Every painted frame on Provider is recorded, the way the reviewer's
    probe did.
    """
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    start = wizard_state.STEP_WELCOME if path == "from-welcome" else wizard_state.STEP_PROVIDER
    wizard = _opened_on(start)
    painted: list[tuple[int, int]] = []
    recording = False
    original = Screen._compositor_refresh

    def record(screen: Screen) -> None:
        original(screen)
        if not recording or screen is not wizard:
            return
        _container, step = current_step(wizard)
        if step.config is None or step.config.id != wizard_state.STEP_PROVIDER:
            return
        choices = provider_list(step)
        if choices.region.height:
            container = wizard.query_one(SetupWizardContainer)
            painted.append((container.region.y, choices.region.y))

    monkeypatch.setattr(Screen, "_compositor_refresh", record)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, start)
        await _settle(pilot, rounds=20)
        container = wizard.query_one(SetupWizardContainer)
        if path == "back-after-resize":
            container.show_step(container._step_index_for_id(wizard_state.STEP_MODEL))
            await wait_for_step(pilot, wizard, wizard_state.STEP_MODEL)
            await _settle(pilot, rounds=20)
            # Narrow enough that Provider's intro wraps onto a second row.
            size = (90 if size[0] > 150 else 80, size[1])
            await pilot.resize_terminal(*size)
            await _settle(pilot, rounds=20)
            keys = "ctrl+b"
        else:
            keys = "ctrl+n"
        recording = True
        await pilot.press(keys)
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=40)
        recording = False
        _container, step = current_step(wizard)
        settled = (container.region.y, provider_list(step).region.y)
        where = f"{size[0]}x{size[1]} {path}"
        assert painted, f"{where}: precondition: Provider was painted"
        assert set(painted) == {settled}, (
            f"{where}: Provider painted at (panel top, list y) {painted}, settling at {settled}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("width", (80, 100, 110, 220))
async def test_providers_computed_head_is_the_head_laid_out(width, monkeypatch):
    """Re-review 3, item 2: the head Provider's top counts is the one on screen.

    Provider's top counts its rows above the list as computed at the panel's
    width (the step has no layout of its own on a first visit), so a paint
    test alone cannot tell a wrong count from a right one. This pins the
    computed rows to the laid-out distance from the step's top to the list,
    where the intro wraps (80-100 columns) and where it does not, with and
    without the found-engine banner above the list.
    """
    from tldw_chatbook.UI.Wizards.first_run_frame_tier import SetupStepViewport

    found = DiscoveredLocalServer("llama_cpp", "http://127.0.0.1:9099", ("qwen",))

    async def one_server(_config, **_kwargs):
        return (found,)

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", one_server)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=(width, 100)) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        viewport = wizard.query_one(SetupStepViewport)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        banner = step.query_one("#setup-provider-detected")

        def computed_and_laid_out() -> tuple[int | None, int]:
            laid_out = choices.region.y - step.region.y + int(step.scroll_y)
            return viewport._provider_head_rows(step, choices), laid_out + step.gutter.bottom

        computed, laid_out = computed_and_laid_out()
        assert computed == laid_out, f"{width} columns: head {computed} computed, {laid_out} laid out"
        await pick_provider(pilot, step, "llama_cpp")
        await wait_until(pilot, lambda: bool(banner.display))
        await _settle(pilot, rounds=15)
        computed, laid_out = computed_and_laid_out()
        assert computed == laid_out, (
            f"{width} columns, banner shown: head {computed} computed, {laid_out} laid out"
        )


# -- TASK-34100.12.6: a found engine's row, below about 80 rows ---------------


async def _double_click_the_found_engine(size: tuple[int, int], monkeypatch) -> None:
    """Double-click llama.cpp's row with llama.cpp found running; assert the pick."""
    found = DiscoveredLocalServer("llama_cpp", "http://127.0.0.1:9099", ("qwen",))

    async def one_server(_config, **_kwargs):
        return (found,)

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", one_server)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        await wait_until(
            pilot,
            lambda: any(
                str(choices.get_option_at_index(index).id) == "found-0"
                for index in range(choices.option_count)
            ),
        )
        await _settle(pilot, rounds=20)
        x = choices.content_region.x + 4
        first = _row_y(choices, "provider-llama_cpp")
        await pilot.click(offset=(x, first))
        await pilot.pause(DOUBLE_CLICK_GAP)
        second = _row_y(choices, "provider-llama_cpp")
        await pilot.click(offset=(x, first))
        await _settle(pilot)
        banner = step.query_one("#setup-provider-detected")
        assert (second, step.selected_provider_key) == (first, "llama_cpp"), (
            f"{size[0]}x{size[1]}: the first click moved llama.cpp's row {first} -> "
            f"{second}; the double-click picked {step.selected_provider_key!r}"
        )
        assert banner.display, "precondition: the found-engine banner shows"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((200, 80), (220, 100)), ids=lambda size: f"{size[0]}x{size[1]}")
async def test_double_clicking_a_found_engines_row_picks_it_from_80_rows(size, monkeypatch):
    """Re-review 3, item 4: the found-engine banner does not move the list here.

    Picking a server found running shows a two-row "✓ Using the … server
    found at …" banner above the list. From about 80 rows Provider's top
    counts it and moves up by those rows, so the list stays where it was
    and a double-click on the row picks it.
    """
    await _double_click_the_found_engine(size, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "TASK-34100.12.6: picking a server found running shows the 2-row "
        "'✓ Using the … server found at …' banner above the list; below about "
        "80 rows Provider's top is already row 0, so the list moves down under "
        "the second click"
    ),
)
@pytest.mark.parametrize("size", ((200, 60), (200, 70)), ids=lambda size: f"{size[0]}x{size[1]}")
async def test_double_clicking_a_found_engines_row_picks_it(size, monkeypatch):
    """TASK-34100.12.6 (re-review 3, items 4-5): RED until that task lands.

    With llama.cpp found running at 127.0.0.1:9099, a double-click on its
    provider row picks Anthropic instead (Ollama at 79 rows): the first
    click shows the found-engine banner above the list, and with Provider's
    top already at row 0 the list moves down two rows. Dev misfires the same
    way at these sizes. Remove the xfail mark when the task lands; strict,
    so an unannounced fix fails here.
    """
    await _double_click_the_found_engine(size, monkeypatch)
