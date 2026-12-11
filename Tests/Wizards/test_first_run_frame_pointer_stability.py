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
