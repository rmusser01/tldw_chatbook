"""TASK-68391: a value a vLLM control announces as it mounts is not an edit.

Textual's ``Input`` and ``Select`` post ``Changed`` for their first value as they
mount. The view composes them from the default draft, so once the saved profile
had arrived it took those defaults for the user's edits, wrote them over the
profile and dropped the connection evidence.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import replace

import pytest
from textual.message import Message
from textual.widgets import Input, Select, TextArea

from Tests.app_module_patches import set_app_global
from Tests.UI.app_factory import _build_test_app
from Tests.UI.removal_window import until
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.UI.LLM_Management.vllm_connection import VllmConnectionOwner
from tldw_chatbook.UI.LLM_Management.vllm_profiles import (
    VllmProfileDocumentV1,
    VllmProfileRepository,
    default_vllm_profile,
    draft_from_profile,
)
from tldw_chatbook.UI.LLM_Management.vllm_setup_view import VllmSetupView
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

pytestmark = pytest.mark.bootstrap_profile

DEFAULT = default_vllm_profile()
SAVED = replace(
    DEFAULT,
    profile_id="11111111-1111-4111-8111-111111111111",
    name="Workstation",
    python_environment="python3.12",
    model_value="acme/saved-model",
    bind_address="127.0.0.2",
    port=9001,
    dtype="half",
    tensor_parallel_size=2,
    maximum_model_length=4096,
    gpu_memory_utilization=0.5,
)
#: The controls with a value from the start; a blank one announces nothing.
ANNOUNCED = {
    "vllm-profile-select",
    "vllm-profile-name",
    "vllm-python-environment",
    "vllm-bind-address",
    "vllm-port",
    "vllm-dtype",
}
#: What the view tells the screen when it believes the user changed something.
EDITS = (
    VllmSetupView.DraftChanged,
    VllmSetupView.ProfileSelected,
    VllmSetupView.ExternalModelSelected,
)


class _Pane:
    """What the vLLM pane heard from its controls and told its screen."""

    def __init__(self) -> None:
        self.view: VllmSetupView | None = None
        self.announcing = threading.Event()
        self.handled: list[tuple[str | None, object]] = []
        self.edits: list[Message] = []
        self.invalidated: list[str] = []
        self.on_appearing: Callable[[VllmSetupView], None] = lambda _view: None


@pytest.fixture
def pane(monkeypatch):
    """Load the profile once the view has a first value to read, and not before."""
    seen = _Pane()
    real_dispatch = VllmSetupView._dispatch_message
    real_post = VllmSetupView.post_message
    real_invalidate = VllmConnectionOwner.invalidate

    async def dispatch(view, message):
        announced = isinstance(message, (Input.Changed, Select.Changed))
        if announced and view is not seen.view:
            seen.announcing.set()
            await until(lambda: view._profiles_ready, timeout=60)
            seen.view = view
            seen.invalidated.clear()  # Loading a profile invalidates by design.
            seen.on_appearing(view)
        await real_dispatch(view, message)
        if announced:
            seen.handled.append((message.control.id, message.value))

    def post(view, message):
        if isinstance(message, EDITS):
            seen.edits.append(message)
        return real_post(view, message)

    def invalidate(owner, reason):
        seen.invalidated.append(reason)
        return real_invalidate(owner, reason)

    monkeypatch.setattr(VllmSetupView, "_dispatch_message", dispatch)
    monkeypatch.setattr(VllmSetupView, "post_message", post)
    monkeypatch.setattr(VllmConnectionOwner, "invalidate", invalidate)
    monkeypatch.setattr(
        LLMManagementWindow,
        "_ollama_api_available",
        lambda _self: asyncio.sleep(0, result=False),
    )
    set_app_global(
        monkeypatch,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            False
            if (section, key) == ("splash_screen", "enabled")
            else _real_get_cli_setting(section, key, default)
        ),
    )
    yield seen
    seen.announcing.set()


def _save(monkeypatch, pane: _Pane, profile) -> None:
    """Make ``profile`` the selected one in the device's profile document."""
    profiles = (DEFAULT,) if profile == DEFAULT else (DEFAULT, profile)
    document = VllmProfileDocumentV1(1, 0, profile.profile_id, profiles)

    def load(_repository):
        assert pane.announcing.wait(60)
        return document

    monkeypatch.setattr(VllmProfileRepository, "load", load)


async def _open_vllm(app, pilot, pane: _Pane) -> LLMScreen:
    """Open Lab > Models > vLLM and let the pane read all it was sent."""
    screen = LLMScreen(app)
    await app.push_screen(screen)
    await _show_vllm(screen, pilot, pane, replaced=None)
    return screen


async def _show_vllm(screen, pilot, pane: _Pane, *, replaced) -> None:
    """Switch to vLLM once the screen's deferred body has taken over."""
    await until(
        lambda: (
            screen.llm_window is not replaced and screen.query("#llamacpp-setup-view")
        ),
        timeout=60,
    )
    screen.llm_window.active_view = "vllm"
    await until(lambda: pane.view is not None and pane.view.is_mounted, timeout=60)
    await until(
        lambda: ANNOUNCED <= {control_id for control_id, _ in pane.handled},
        timeout=60,
    )
    await pilot.pause()


def _shown(view: VllmSetupView) -> dict[str, object]:
    shown = {item.id: item.value for item in view.query(Input).results()}
    shown |= {item.id: item.value for item in view.query(Select).results()}
    return shown | {"vllm-raw-arguments": view.query_one(TextArea).text}


def _expected(profile) -> dict[str, object]:
    def text(value):
        return "" if value is None else str(value)

    return {
        "vllm-profile-name": profile.name,
        "vllm-python-environment": profile.python_environment,
        "vllm-hf-model": profile.model_value,
        "vllm-local-model-directory": profile.model_value,
        "vllm-bind-address": profile.bind_address,
        "vllm-port": text(profile.port),
        "vllm-existing-server-url": "",
        "vllm-tensor-parallel-size": text(profile.tensor_parallel_size),
        "vllm-maximum-model-length": text(profile.maximum_model_length),
        "vllm-gpu-memory-utilization": text(profile.gpu_memory_utilization),
        "vllm-profile-select": profile.profile_id,
        "vllm-existing-model": Select.NULL,
        "vllm-dtype": "" if profile.dtype == "auto" else profile.dtype,
        "vllm-raw-arguments": "",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", (SAVED, DEFAULT), ids=("saved", "default"))
async def test_values_announced_on_mounting_do_not_replace_the_profile(
    monkeypatch, pane, profile
):
    """The default profile matters too: its port is 8000, announced as "8000"."""
    _save(monkeypatch, pane, profile)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open_vllm(app, pilot, pane)
        assert {control_id for control_id, _ in pane.handled} == ANNOUNCED
        assert ("vllm-python-environment", DEFAULT.python_environment) in pane.handled
        assert ("vllm-port", "8000") in pane.handled
        assert pane.edits == []
        assert pane.invalidated == []
        draft = draft_from_profile(profile, raw_arguments="")
        assert pane.view.draft == screen._vllm_draft == draft
        assert pane.view._accepted_profile_name == profile.name
        assert _shown(pane.view) == _expected(profile)


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", (SAVED, DEFAULT), ids=("saved", "default"))
async def test_rebuilding_the_pane_keeps_the_draft_and_the_connection(
    monkeypatch, pane, profile
):
    """A rebuilt pane announces its defaults to a screen that has the profile."""
    _save(monkeypatch, pane, profile)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open_vllm(app, pilot, pane)
        first, window = pane.view, screen.llm_window
        pane.handled.clear()
        pane.edits.clear()
        await screen.recompose()
        await _show_vllm(screen, pilot, pane, replaced=window)
        assert pane.view is not first
        assert pane.edits == []
        assert pane.invalidated == []
        draft = draft_from_profile(profile, raw_arguments="")
        assert pane.view.draft == screen._vllm_draft == draft


@pytest.mark.asyncio
@pytest.mark.parametrize("repainted", (False, True))
async def test_an_edit_made_as_the_pane_appears_is_kept(monkeypatch, pane, repainted):
    """Edit right after the mount, with every announced value still unread.

    ``repainted`` adds a refresh from the screen, which does not know the edit
    yet. It puts the saved value back in the field, so comparing a message with
    what its field holds would drop the edit.
    """
    _save(monkeypatch, pane, SAVED)
    app = _build_test_app()

    def edit_at_once(view):
        assert pane.handled == []
        view.query_one("#vllm-python-environment", Input).value = "python3.13"
        view.query_one("#vllm-port", Input).value = "9002"
        view.query_one("#vllm-dtype", Select).value = "float32"
        if repainted:
            view.screen._apply_vllm_view_state()

    pane.on_appearing = edit_at_once
    async with app.run_test(size=(120, 40)) as pilot:
        screen = await _open_vllm(app, pilot, pane)
        await until(lambda: ("vllm-dtype", "float32") in pane.handled, timeout=60)
        await pilot.pause()
        for draft in (pane.view.draft, screen._vllm_draft):
            assert draft.python_environment == "python3.13"
            assert str(draft.port) == "9002"
            assert draft.dtype == "float32"
            assert draft.model_value == SAVED.model_value
        assert _shown(pane.view)["vllm-python-environment"] == "python3.13"


@pytest.mark.asyncio
async def test_other_edits_after_the_pane_appears_are_kept(monkeypatch, pane):
    """The profile drop-down and the raw arguments use the same rule."""
    _save(monkeypatch, pane, SAVED)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _open_vllm(app, pilot, pane)
        pane.view.query_one("#vllm-raw-arguments", TextArea).insert("--seed 7")
        await until(lambda: pane.view.draft.raw_arguments == "--seed 7", timeout=60)
        pane.view.query_one("#vllm-profile-select", Select).value = DEFAULT.profile_id
        await until(
            lambda: any(
                isinstance(edit, VllmSetupView.ProfileSelected)
                and edit.profile_id == DEFAULT.profile_id
                for edit in pane.edits
            ),
            timeout=60,
        )
