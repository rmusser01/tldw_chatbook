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
from textual.widgets import Button, Input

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

#: The reviewer's sizes, and 220x130, where Provider's top is still below
#: row 0 since re-review 4 reserved its tallest section (row 7), so a top that
#: moved would show there.
SIZES = ((220, 100), (120, 90), (210, 80), (220, 130))
SOURCES = (
    "pinned-error",
    "busy-line",
    "save-status",
    "returned-notice",
    "key-refusal",
    # Found servers arriving late leave the list's top where it was; the rows
    # inside it move down (TASK-34100.12.7, tested below).
    "late-discovery-list-top",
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
        late = self.name == "late-discovery-list-top"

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
            busy.start("Saving the OpenAI connection…")
            await wait_until(pilot, lambda: bool(busy.display))
        elif self.name == "save-status":
            container._show_provider_save_status("Finishing save…")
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
        elif self.name == "late-discovery-list-top":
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
        if size == (220, 130):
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
        assert computed == laid_out, (
            f"{width} columns: head {computed} computed, {laid_out} laid out"
        )
        await pick_provider(pilot, step, "llama_cpp")
        await wait_until(pilot, lambda: bool(banner.display))
        await _settle(pilot, rounds=15)
        computed, laid_out = computed_and_laid_out()
        assert computed == laid_out, (
            f"{width} columns, banner shown: head {computed} computed, {laid_out} laid out"
        )
        # Re-review 4, item 5: neighbours' margins collapse to the larger, as
        # Textual lays them out, not their sum (none of the head's widgets
        # has two meeting margins today, so this sets them).
        step.query_one(".setup-subtitle").styles.margin = (0, 0, 1, 0)
        step.query_one(".setup-provider-filter-row").styles.margin = (1, 0, 0, 0)
        await _settle(pilot, rounds=15)
        computed, laid_out = computed_and_laid_out()
        assert computed == laid_out, (
            f"{width} columns, meeting margins: head {computed} computed, "
            f"{laid_out} laid out"
        )


# -- TASK-34100.12.6: a found engine's row, below about 125 rows --------------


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
@pytest.mark.parametrize(
    "size",
    ((200, 125), (220, 130), (200, 260), (200, 500)),
    ids=lambda size: f"{size[0]}x{size[1]}",
)
async def test_double_clicking_a_found_engines_row_picks_it_where_the_top_has_room(
    size, monkeypatch
):
    """Re-review 3, item 4: the found-engine banner does not move the list here.

    Picking a server found running shows a two-row "✓ Using the … server
    found at …" banner above the list. Where Provider's top has two rows to
    give, it moves up by them, so the list stays where it was and a double-
    click on the row picks it: from about 122 rows (125 at 80-100 columns)
    since re-review 4 reserved Provider's tallest section; 80 rows before.
    On very tall terminals the top is clamped to the other steps' top, and
    that clamp swallowed the banner's rows: 200x230 and 200x260 misfired at
    re-review 3, and since re-review 4's larger reserve the clamp binds from
    about 455 rows, hence 200x500 (re-review 4, item 2).
    """
    await _double_click_the_found_engine(size, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "TASK-34100.12.6: picking a server found running shows the 2-row "
        "'✓ Using the … server found at …' banner above the list; below about "
        "125 rows Provider's top is already row 0, so the list moves down under "
        "the second click"
    ),
)
@pytest.mark.parametrize(
    "size", ((200, 60), (200, 70), (220, 100)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_double_clicking_a_found_engines_row_picks_it(size, monkeypatch):
    """TASK-34100.12.6 (re-review 3, items 4-5): RED until that task lands.

    With llama.cpp found running at 127.0.0.1:9099, a double-click on its
    provider row picks Anthropic instead (Ollama at 79 rows): the first
    click shows the found-engine banner above the list, and with Provider's
    top already at row 0 the list moves down two rows. Dev misfires the same
    way at these sizes. 220x100 joined them when re-review 4 reserved
    Provider's tallest section, which puts its top at row 0 there. Remove the
    xfail mark when the task lands; strict, so an unannounced fix fails here.
    """
    await _double_click_the_found_engine(size, monkeypatch)


# -- Re-review 4, item 1: a scrolled Provider step under a double-click ------


async def _open_a_local_servers_whole_section(pilot, wizard) -> None:
    """Click llama.cpp, open both of its collapsibles and press Find local servers.

    The reviewer's set-up for re-review 5's item 1: the section is then tall
    enough that the step scrolls, with the shared API key field (inside
    Authentication) sitting below the fold.
    """
    from textual.widgets import Collapsible

    from Tests.Wizards.provider_step_harness import click_provider_row

    _container, step = current_step(wizard)
    await click_provider_row(pilot, step, "provider-llama_cpp")
    await _settle(pilot, rounds=15)
    for selector in ("#setup-provider-no-server-help", "#setup-provider-auth-toggle"):
        collapsible = step.query_one(selector, Collapsible)
        if collapsible.display and collapsible.collapsed:
            collapsible.collapsed = False
            await _settle(pilot, rounds=15)
    results = step.query_one("#setup-provider-detection-results")
    results.add_class("hidden")  # shown again when this Find answers
    step.query_one("#setup-provider-detect", Button).press()
    await wait_until(pilot, lambda: not results.has_class("hidden"))
    await _settle(pilot, rounds=15)


def _reveal_before_layout(monkeypatch, step) -> None:
    """Run any key-field reveal the step schedules at once, as if no layout landed.

    Re-review 5, item 1: the reveal a pick schedules with call_after_refresh
    ran, about twice in 150 tries under load, before the pick's layout; the
    shared key field still had the region of the section before the pick.
    """
    scheduled = step.call_after_refresh

    def at_once(callback, *args, **kwargs):
        if getattr(callback, "__name__", "") == "_reveal_after_layout":
            callback(*args, **kwargs)
            return True
        return scheduled(callback, *args, **kwargs)

    monkeypatch.setattr(step, "call_after_refresh", at_once)


async def _scroll_provider_to_its_key_field(pilot, wizard, *, refused: bool) -> int:
    """The reviewer's flow: llama.cpp, Authentication open, Find, then the key.

    Returns the step's scroll once the key field has focus.
    """
    from Tests.Wizards.provider_step_harness import click_provider_row

    _container, step = current_step(wizard)
    await click_provider_row(pilot, step, "provider-llama_cpp")
    await _settle(pilot, rounds=15)
    title = step.query_one("#setup-provider-auth-toggle").query_one("CollapsibleTitle")
    await pilot.click(offset=(title.region.x + 2, title.region.y))
    await _settle(pilot, rounds=15)
    await pilot.click("#setup-provider-detect")
    await _settle(pilot, rounds=25)
    if refused:
        field = step.query_one("#setup-provider-endpoint", Input)
        field.focus()
        await pilot.pause()
        field.value = "htp://127.0.0.1:9099"
        await pilot.pause()
        await pilot.press("ctrl+n")
        await wait_until(pilot, lambda: "valid address" in pinned_error(wizard))
        await _settle(pilot, rounds=15)
    key_input(step).focus()
    await _settle(pilot, rounds=15)
    return int(step.scroll_y)


_SCROLLED_FLOWS = [
    pytest.param(size, flow, id=f"{size[0]}x{size[1]}-{flow}")
    for size in ((220, 100), (120, 90), (210, 80))
    for flow in ("find", "find-refused")
] + [
    # Re-review 5, item 1: no Tab; the pick's own key-field reveal runs first.
    pytest.param(size, "stale-key", id=f"{size[0]}x{size[1]}-stale-key")
    for size in ((200, 60), (210, 80))
]


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ("first", "middle", "last"))
@pytest.mark.parametrize(("size", "flow"), _SCROLLED_FLOWS)
async def test_a_scrolled_provider_step_never_moves_the_list_under_a_double_click(
    size, flow, which, monkeypatch
):
    """Re-review 4, item 1: nothing clamps a scrolled step between two clicks.

    The reviewer's flow at 220x100: click llama.cpp, open Authentication,
    press Find local servers (nothing found), and Tab to the API key field,
    which scrolls the step. A double-click on Google then picked DeepSeek:
    the first click's pick shortened the content (and cleared a refused
    Next's line, which gave the step its rows back), so the step's scroll
    clamped and the list moved down 2-3 rows under the second click. Dev
    picks the row clicked. The list's screen row must not change between
    the clicks, and the clicked provider must be picked.

    ``stale-key`` (re-review 5, item 1): the same section open, no Tab, and
    the reveal a pick schedules for the shared API key field run before the
    pick's layout lands, as it did about twice in 150 tries under load. It
    scrolled to where the field sat in llama.cpp's section, 2 rows below the
    fold, and the second click picked the next provider down.
    """
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    # The harness's app has no catalog service, as in the reviewer's probe:
    # llama.cpp's status then takes the rows that made the step scroll.
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        if flow == "stale-key":
            await _open_a_local_servers_whole_section(pilot, wizard)
            _container, step = current_step(wizard)
            scrolled = int(step.scroll_y)
            _reveal_before_layout(monkeypatch, step)
        else:
            scrolled = await _scroll_provider_to_its_key_field(
                pilot, wizard, refused=flow == "find-refused"
            )
        _container, step = current_step(wizard)
        choices = provider_list(step)
        region = choices.content_region
        inside = step.scrollable_content_region  # not the step's padding row
        shown = [
            str(option.id)
            for option in (
                choices.get_option_at_index(index) for index in range(choices.option_count)
            )
            if str(option.id or "").startswith("provider-")
            and not option.disabled
            and str(option.id) not in ("provider-llama_cpp", "provider-custom")
            and region.y <= _row_y(choices, str(option.id)) < region.bottom
            and inside.y <= _row_y(choices, str(option.id)) < inside.bottom
        ]
        target = shown[{"first": 0, "middle": len(shown) // 2, "last": len(shown) - 1}[which]]
        x = choices.content_region.x + 4
        first = _row_y(choices, target)
        await pilot.click(offset=(x, first))
        await pilot.pause(DOUBLE_CLICK_GAP)
        second = _row_y(choices, target)
        await pilot.click(offset=(x, first))
        await _settle(pilot)
        assert (second, step.selected_provider_key) == (first, target.removeprefix("provider-")), (
            f"{size[0]}x{size[1]} {flow} {which} (step scrolled {scrolled}): the first "
            f"click moved {target}'s row {first} -> {second}; the double-click picked "
            f"{step.selected_provider_key!r}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((220, 100), (100, 100), (80, 100)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_the_section_reserve_covers_every_providers_tallest_section(size, monkeypatch):
    """Re-review 4, item 1: Provider's top reserves the tallest reachable section.

    Re-review 2 reserved 24 rows, measured with the collapsibles shut; a local
    server's section with "Don't have a local server yet?" and Authentication
    open and Find's results shown takes 39-42, so the step overflowed and its
    scroll clamped under a double-click. This opens every collapsible in every
    provider's section and presses Find local servers wherever it shows, so
    copy that makes a section taller than ``PROVIDER_SECTION_ROWS`` fails here.
    """
    from textual.widgets import Collapsible

    from tldw_chatbook.UI.Wizards.first_run_frame_tier import PROVIDER_SECTION_ROWS

    async def nothing_answers(**kwargs) -> ModelDiscoveryResult:
        # A local server that is not running: its section adds the tallest
        # status ("! Nothing is answering at ..."); cloud rows are unchanged.
        return ModelDiscoveryResult(
            provider=kwargs.get("provider", "llama_cpp"),
            provider_list_key=None,
            endpoint_fingerprint=None,
            status="error",
            error=ModelDiscoveryError(
                kind="request_failed",
                message="Model discovery request failed.",
                recovery_hint="",
                category="connection_refused",
            ),
        )

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    wizard.app_instance.llm_provider_catalog_scope_service = SimpleNamespace(
        discover_models=nothing_answers
    )
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        keys = [
            str(option.id).removeprefix("provider-")
            for option in (
                choices.get_option_at_index(index) for index in range(choices.option_count)
            )
            if str(option.id or "").startswith("provider-") and not option.disabled
        ]
        assert len(keys) > 40, "precondition: the catalog's providers are listed"

        def section_rows() -> int:
            shown = [
                child
                for child in choices.parent.children
                if child.display and child.region.y >= choices.region.bottom
            ]
            if not shown:
                return 0
            bottom = max(child.region.bottom + child.styles.margin.bottom for child in shown)
            return bottom - choices.region.bottom

        tallest: dict[str, int] = {}
        for key in keys:
            await pick_provider(pilot, step, key)
            for collapsible in step.query(Collapsible):
                if collapsible.display and collapsible.region.y >= choices.region.bottom:
                    collapsible.collapsed = False
            detect = step.query("#setup-provider-detect")
            if detect and detect.first().display:
                results = step.query_one("#setup-provider-detection-results")
                results.add_class("hidden")  # shown again when this Find answers
                detect.first().press()
                await wait_until(pilot, lambda: not results.has_class("hidden"))
            await _settle(pilot, rounds=6)
            tallest[key] = section_rows()
        worst = max(tallest, key=tallest.__getitem__)
        assert tallest[worst] <= PROVIDER_SECTION_ROWS, (
            f"{size[0]}x{size[1]}: {worst}'s section takes {tallest[worst]} rows with "
            f"everything open; Provider's top reserves {PROVIDER_SECTION_ROWS}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("width", (80, 220))
async def test_the_transient_allowance_covers_every_line_below_the_step(width):
    """Re-review 4, item 1: ``FRAME_TRANSIENT_ROWS`` covers what can show at once.

    The pinned step error, the save status and the busy line can all show
    together on Provider (a failed save's status stays; a refused Next's
    error is not cleared when the next Next starts). Provider's top keeps
    their rows free, so this shows the tallest return notice the state
    module words, the tallest save status and a busy line together and
    checks they fit; a notice that grows a line fails here.
    """
    from tldw_chatbook.UI.Wizards.first_run_frame_tier import (
        FRAME_TRANSIENT_ROWS,
        SetupStepViewport,
    )

    notices = {
        copy.provider_notice
        for copy in wizard_state.PROBE_FAILURE_COPY.values()
        if copy.provider_notice
    } | {wizard_state.PROVIDER_REFUSED_KEY_NOTICE}
    saves = (
        "Finishing save…",
        "Saving is taking longer than expected. Keep this setup screen open; it "
        "will finish automatically, or let you retry here if it fails.",
        "Couldn't finish saving the provider. Review the endpoint and credential, "
        "then retry.",
    )
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=(width, 100)) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot)
        container = wizard.query_one(SetupWizardContainer)
        viewport = wizard.query_one(SetupStepViewport)
        _container, step = current_step(wizard)

        async def rows_of(show) -> int:
            show()
            await _settle(pilot, rounds=4)
            return viewport._transient_rows()

        pinned = {}
        for notice in sorted(notices):
            pinned[notice] = await rows_of(lambda notice=notice: step.show_step_error(notice))
        container._clear_pinned_step_error()
        saved = {}
        for text in saves:
            saved[text] = await rows_of(
                lambda text=text: container._show_provider_save_status(text)
            )
        busy = wizard.query_one(SetupBusyStatus)
        busy.start("Saving the ByteDance Seed (BytePlus) connection…")
        await wait_until(pilot, lambda: bool(busy.display))
        tallest_notice = max(pinned, key=pinned.__getitem__)
        tallest_save = max(saved, key=saved.__getitem__)
        together = await rows_of(
            lambda: (
                step.show_step_error(tallest_notice),
                container._show_provider_save_status(tallest_save),
            )
        )
        assert together <= FRAME_TRANSIENT_ROWS, (
            f"{width} columns: the lines below the step take {together} rows together "
            f"({tallest_notice[:50]!r}..., {tallest_save[:30]!r}..., the busy line); "
            f"Provider's top keeps {FRAME_TRANSIENT_ROWS}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((220, 130), (100, 130)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_the_found_engine_banner_never_paints_the_list_out_of_place(size, monkeypatch):
    """Re-review 4, item 3: the banner and the panel move in the same frame.

    Where Provider's top makes room for the found-engine banner, the list
    still painted two rows lower for one frame: the panel was placed by the
    fit after that paint. Every paint is recorded here while llama.cpp (the
    found engine) is picked, which shows the banner, and then OpenAI, which
    hides it; the list must paint on its own row throughout.
    """
    from Tests.Wizards.provider_step_harness import click_provider_row

    found = DiscoveredLocalServer("llama_cpp", "http://127.0.0.1:9099", ("qwen",))

    async def one_server(_config, **_kwargs):
        return (found,)

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", one_server)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    painted: list[int] = []
    recording = False
    original = Screen._compositor_refresh

    def record(screen: Screen) -> None:
        original(screen)
        if recording and screen is wizard:
            _container, shown = current_step(wizard)
            choices = provider_list(shown)
            if choices.region.height:
                painted.append(choices.region.y)

    monkeypatch.setattr(Screen, "_compositor_refresh", record)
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
        resting = choices.region.y
        banner = step.query_one("#setup-provider-detected")
        for provider, banner_shown in (("llama_cpp", True), ("openai", False)):
            recording = True
            await click_provider_row(pilot, step, f"provider-{provider}")
            await _settle(pilot, rounds=20)
            recording = False
            where = f"{size[0]}x{size[1]} picking {provider}"
            assert bool(banner.display) is banner_shown, f"{where}: precondition: the banner"
            assert painted and set(painted) == {resting}, (
                f"{where}: the list painted on rows {painted}, its row is {resting}"
            )
            painted.clear()


# -- TASK-34100.12.7: found-server rows arrive between two clicks ------------


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "TASK-34100.12.7: found servers are listed in a group at the top of the "
        "provider list, so rows below move down inside the list when a scan "
        "answers between the two clicks of a double-click"
    ),
)
@pytest.mark.parametrize(
    "size", ((220, 100), (200, 60)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_found_servers_arriving_mid_double_click_leave_the_row_clicked(
    size, monkeypatch
):
    """TASK-34100.12.7 (re-review 4, item 4): RED until that task lands.

    Local discovery answers on its own -- when Provider shows, every 15 s
    while it stays, on Check again and on Find local servers -- and found
    servers are listed in a group at the top of the list. A scan that
    answers between the two clicks of a double-click moves every provider
    row below that group down, so the second click lands on another
    provider. The list itself does not move (the matrix's
    ``late-discovery-list-top`` case); the rows inside it do. Dev does the
    same. Remove the xfail mark when the task lands.
    """
    found = DiscoveredLocalServer("llama_cpp", "http://127.0.0.1:9099", ("qwen",))
    gate = threading.Event()  # the scan runs on a worker's own event loop

    async def held_scan(_config, **_kwargs):
        await asyncio.to_thread(gate.wait, 10)
        return (found,)

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", held_scan)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        target = _middle_provider(
            step, choices, avoid=("provider-llama_cpp", "provider-custom")
        )
        x = choices.content_region.x + 4
        first = _row_y(choices, target)
        await pilot.click(offset=(x, first))
        gate.set()
        await wait_until(
            pilot,
            lambda: any(
                str(choices.get_option_at_index(index).id) == "found-0"
                for index in range(choices.option_count)
            ),
        )
        await pilot.click(offset=(x, first))
        await _settle(pilot)
        assert step.selected_provider_key == target.removeprefix("provider-"), (
            f"{size[0]}x{size[1]}: a scan answered between the clicks; "
            f"{target}'s row moved {first} -> {_row_y(choices, target)} and the "
            f"double-click picked {step.selected_provider_key!r}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((200, 60), (210, 80)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_a_picks_key_reveal_waits_for_the_picks_layout(size, monkeypatch):
    """Re-review 5, item 1: the key field is revealed where the pick puts it.

    The API key field is one widget shared by every provider, so it always
    has a region once it has shown, and the reveal a pick scheduled took
    that region for "laid out after this pick". Run before the pick's layout
    -- the field still 2 rows below the fold in llama.cpp's open section --
    it scrolled the step 2 rows, though the cloud provider's field lands in
    view. Here the pick and its reveal run back to back with no layout
    between: the step's scroll must not change until the layout lands, and
    once it has, the field shows whole without any scroll it did not need.
    """
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        await _open_a_local_servers_whole_section(pilot, wizard)
        _container, step = current_step(wizard)
        field = key_input(step)
        before = int(step.scroll_y)
        assert field.region.bottom > step.scrollable_content_region.bottom, (
            "precondition: the shared key field sits below the fold before the pick"
        )
        _reveal_before_layout(monkeypatch, step)
        step.select_provider("cloudflare")
        step._focus_key_after_pick()
        assert int(step.scroll_y) == before, "the reveal scrolled before the layout"
        await _settle(pilot, rounds=15)
        shown = step.scrollable_content_region
        where = f"{size[0]}x{size[1]}"
        assert shown.y <= field.region.y and field.region.bottom <= shown.bottom, (
            f"{where}: the key field {field.region} is not wholly in view {shown}"
        )
        assert int(step.scroll_y) == before, (
            f"{where}: the step scrolled {before} -> {int(step.scroll_y)} although "
            f"the picked provider's key field lands in view"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second"),
    (("groq", "groq"), ("groq", "mistralai"), ("groq", None)),
    ids=("same-provider", "same-height", "no-pick"),
)
async def test_a_picks_key_reveal_runs_once_when_the_pick_changes_no_size(
    first, second, monkeypatch
):
    """Re-review 5, item 1: a pick with no relayout of its own still reveals, once.

    The key-field reveal now waits for the screen's next layout pass, so a
    pick that changes no size -- picking the same provider again, or one
    whose section is exactly as tall (Groq then Mistral AI, 12 rows each at
    220x100) -- must still get that pass, reveal exactly once, and not leave
    a reveal waiting for a layout that never comes. ``no-pick`` asks for the
    reveal with nothing changed at all, so only the reveal's own layout
    request can bring the pass it waits for.
    """
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=(220, 100)) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        _container, step = current_step(wizard)
        await pick_provider(pilot, step, first)
        await _settle(pilot, rounds=15)
        field = key_input(step)
        height = step.virtual_size.height
        reveals: list[bool] = []
        scroll_visible = field.scroll_visible

        def counted(*args, **kwargs):
            reveals.append(bool(kwargs.get("immediate")))
            return scroll_visible(*args, **kwargs)

        monkeypatch.setattr(field, "scroll_visible", counted)
        if second is not None:
            step.select_provider(second)
        step._focus_key_after_pick()
        await _settle(pilot, rounds=15)
        assert step.virtual_size.height == height, "precondition: the pick changed no size"
        where = f"{first} then {second}"
        assert len(reveals) == 1, f"{where}: the key field was revealed {len(reveals)} times"
        assert wizard.app.focused is field, f"{where}: focus is on {wizard.app.focused!r}"
        # Final check, item 2: the reveal scrolls at once, on the layout it
        # waited for; a deferred scroll would aim at a target computed now
        # and land after the next refresh.
        assert reveals == [True], f"{where}: the reveal's scroll was deferred (immediate=False)"
        await _settle(pilot, rounds=30)
        assert len(reveals) == 1, f"{where}: a late reveal ran: {reveals}"


# -- Final check, item 1: a layout wait runs once, and only the newest ---------


def _subscriber_counts(signal) -> dict[object, int]:
    """Who is subscribed to ``signal``, and with how many callbacks."""
    return {node: len(callbacks) for node, callbacks in signal._subscriptions.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize("interleaving", ("double-publish", "newer-wait-queued"))
async def test_a_layout_wait_runs_once_and_only_the_newest(interleaving, monkeypatch):
    """TASK-34100.12 final check, item 1: no window between publish and run.

    A layout wait's callback reaches its subscriber through ``call_next``, so
    it ran some time after the publish, still subscribed until then. Two
    publishes in that window ran it twice; and a newer wait for the same
    subscriber, asked for in that window, was unsubscribed by the older
    callback, which then ran the older wait instead of the newer one -- so
    "only the latest pick's reveal runs" did not hold. Either way, the
    signal's subscribers must be back to where they started.
    """
    from tldw_chatbook.UI.Wizards.first_run_frame_tier import run_after_next_layout

    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=(200, 60)) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        _container, step = current_step(wizard)
        signal = wizard.screen_layout_refresh_signal
        baseline = _subscriber_counts(signal)
        runs: list[str] = []
        run_after_next_layout(wizard, step, lambda: runs.append("older"))
        signal.publish(wizard)  # the older wait's callback is now queued on the step
        if interleaving == "double-publish":
            signal.publish(wizard)
            expected = ["older"]
        else:
            run_after_next_layout(wizard, step, lambda: runs.append("newer"))
            expected = ["newer"]
        await _settle(pilot, rounds=15)
        signal.publish(wizard)  # a layout pass for the newer wait, if none came
        await _settle(pilot, rounds=15)
        assert runs == expected, f"{interleaving}: ran {runs}, expected {expected}"
        assert _subscriber_counts(signal) == baseline, (
            f"{interleaving}: subscribers {_subscriber_counts(signal)}, were {baseline}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size", ((200, 60), (210, 80)), ids=lambda size: f"{size[0]}x{size[1]}"
)
async def test_a_picks_key_reveal_lands_where_the_pick_puts_the_field(size, monkeypatch):
    """TASK-34100.12 final check, item 2: a publish before the pick's layout.

    The screen also publishes its layout signal on a scroll-only refresh,
    so the first publish after a pick need not be the pick's own layout. A
    pending scroll is flushed here between the pick and its layout (the
    reviewer's ``p_scrollpub``); the field's region at that publish is
    neither the old one nor the final one. The reveal must still run once,
    leave the step's scroll and the list where they were, and end with the
    field wholly in view where the pick put it. (``_reveal_before_layout``
    only guards against a return to the old scheduling; this guards the new.)
    """
    monkeypatch.setattr(local_server_discovery, "discover_local_servers", _no_servers)
    wizard = _opened_on(wizard_state.STEP_PROVIDER)
    app = WizardHost(wizard)
    async with app.run_test(size=size) as pilot:
        await wait_for_step(pilot, wizard, wizard_state.STEP_PROVIDER)
        await _settle(pilot, rounds=15)
        await _open_a_local_servers_whole_section(pilot, wizard)
        _container, step = current_step(wizard)
        choices = provider_list(step)
        field = key_input(step)
        target = _middle_provider(
            step, choices, avoid=("provider-llama_cpp", "provider-custom")
        )
        row = _row_y(choices, target)
        before = int(step.scroll_y)
        reveals: list[bool] = []
        scroll_visible = field.scroll_visible

        def counted(*args, **kwargs):
            reveals.append(bool(kwargs.get("immediate")))
            return scroll_visible(*args, **kwargs)

        monkeypatch.setattr(field, "scroll_visible", counted)
        step.select_provider(target.removeprefix("provider-"))
        step._focus_key_after_pick()
        wizard._refresh_layout(scroll=True)  # a pending scroll flushes first
        await _settle(pilot, rounds=15)
        where = f"{size[0]}x{size[1]} {target}"
        shown = step.scrollable_content_region
        assert len(reveals) == 1, f"{where}: the key field was revealed {len(reveals)} times"
        assert (int(step.scroll_y), _row_y(choices, target)) == (before, row), (
            f"{where}: (step scroll, row) went {(before, row)} -> "
            f"{(int(step.scroll_y), _row_y(choices, target))}"
        )
        assert shown.y <= field.region.y and field.region.bottom <= shown.bottom, (
            f"{where}: the key field {field.region} is not wholly in view {shown}"
        )
