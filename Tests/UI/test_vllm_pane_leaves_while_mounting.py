"""TASK-67829: leaving Models while its vLLM pane mounts must not raise.

Textual creates no children in a widget that is being removed, or in any widget
once the app is exiting, but still sends it ``Mount``. The setup view and its
stock ``Select`` controls then looked those children up and raised
``NoMatches``. The view also painted, with children missing, the values its own
controls announce as they mount, and once the app was exiting whatever a worker
brought it.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest
from textual.widget import Widget
from textual.widgets import Input, Select, TextArea

from Tests.app_module_patches import set_app_global
from Tests.UI.app_factory import _build_test_app
from Tests.UI.removal_window import until
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.UI.LLM_Management.vllm_profiles import (
    VllmProfileDocumentV1,
    VllmProfileRepository,
    VllmProfileValidationError,
    default_vllm_profile,
)
from tldw_chatbook.UI.LLM_Management.vllm_setup_view import VllmSetupView
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

pytestmark = pytest.mark.bootstrap_profile


@pytest.fixture
def models_app(monkeypatch):
    """A real app without the splash screen or a probe for a local Ollama."""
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
    return _build_test_app()


async def _open_models(app) -> LLMScreen:
    """Open Models and wait until its first pane, llama.cpp, has mounted."""
    screen = LLMScreen(app)
    await app.push_screen(screen)
    await until(
        lambda: (
            screen.query("#llamacpp-setup-view")
            and all(widget.is_mounted for widget in screen.query("*"))
        ),
        timeout=60,
    )
    return screen


@pytest.mark.asyncio
@pytest.mark.parametrize("leaving", ("removed", "exiting"))
@pytest.mark.parametrize("kind", (VllmSetupView, Select))
async def test_leaving_models_while_the_vllm_pane_mounts_does_not_raise(
    monkeypatch, models_app, kind, leaving
):
    """Start the departure as each ``kind`` of widget, in turn, first composes."""
    app = models_app
    real_compose = Widget._compose
    view: VllmSetupView | None = None
    left: list[str | None] = []
    leaver: Widget | None = None

    async def compose_as_the_user_leaves(widget):
        nonlocal view, leaver
        if isinstance(widget, VllmSetupView):
            view = widget
        if (
            leaver is None
            and isinstance(widget, kind)
            and view in widget.ancestors_with_self
            and widget.id not in left
        ):
            leaver = widget
            left.append(widget.id)
            if leaving == "removed":
                app.pop_screen()  # Only schedules the removal; compose inside it.
                await until(lambda: widget._pruning, timeout=60)
            else:
                app._exit = True  # What App.exit and TldwCli._shutdown set.
        await real_compose(widget)

    def pane_settled() -> bool:
        return (
            view is not None
            and view.is_mounted
            and (leaver is None or leaver.is_mounted)
        )

    monkeypatch.setattr(Widget, "_compose", compose_as_the_user_leaves)
    async with app.run_test(size=(120, 40)) as pilot:
        while True:
            view = leaver = None
            screen = await _open_models(app)
            screen.llm_window.active_view = "vllm"
            await until(pane_settled, timeout=60)
            await pilot.pause()
            assert app._exception is None, (left, app._exception)
            if leaver is None:
                break
            app._exit = False  # Let the next round, and the teardown, run as usual.
            if screen in app.screen_stack:
                await app.pop_screen()
        # The last round mounted in full, so it names every widget to cover.
        found = view.query("*").results(Widget)
        every = {item.id for item in (view, *found) if isinstance(item, kind)}
        assert left and set(left) == every


@pytest.mark.asyncio
async def test_a_refused_profile_change_as_the_app_exits_does_not_raise(
    monkeypatch, models_app
):
    """The refusal reaches a view that never got children, because of the exit."""
    app = models_app
    real_compose = Widget._compose

    async def compose_as_the_app_exits(widget):
        if isinstance(widget, VllmSetupView):
            app._exit = True
        await real_compose(widget)

    def refused_change():
        raise VllmProfileValidationError("profile store is capped at 32")

    monkeypatch.setattr(Widget, "_compose", compose_as_the_app_exits)
    async with app.run_test(size=(120, 40)):
        screen = await _open_models(app)
        screen.llm_window.active_view = "vllm"
        await until(
            lambda: (view := screen._vllm_view()) is not None and view.is_mounted,
            timeout=60,
        )
        assert not screen._vllm_view().children
        screen._start_vllm_profile_mutation(refused_change)
        worker = screen._vllm_profile_worker
        await until(lambda: worker.is_finished, timeout=60)
        app._exit = False
        assert worker.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("leaving", ("removed", "exiting"))
async def test_values_the_controls_announce_as_the_view_leaves_do_not_raise(
    monkeypatch, models_app, leaving
):
    """The saved profile arrives mid-mount, so the first values look like edits."""
    app = models_app
    real_compose = Widget._compose
    mounting = threading.Event()
    announced: set[str | None] = set()
    painted_over: list[str] = []
    profile = replace(
        default_vllm_profile(), python_environment="python3.12", dtype="half"
    )

    def load_once_the_view_mounts(_repository):
        mounting.wait(60)
        return VllmProfileDocumentV1(1, 0, profile.profile_id, (profile,))

    def note_announcements(view):
        real_post = view.post_message

        def post_message(message):
            posted = real_post(message)
            if isinstance(message, Input.Changed):
                announced.add(message.input.id)
            return posted

        view.post_message = post_message

    async def compose_as_the_user_leaves(widget):
        if isinstance(widget, VllmSetupView):
            note_announcements(widget)
        if widget.id == "vllm-advanced-arguments":  # Holds the last control painted.
            view = screen._vllm_view()
            mounting.set()
            # Nothing bubbles once the app exits, so let the port reach the view.
            await until(
                lambda: view._profiles_ready and "vllm-port" in announced, timeout=60
            )
            painted_over.append(view.draft.python_environment)
            if leaving == "removed":
                app.pop_screen()
                await until(lambda: widget._pruning, timeout=60)
            else:
                app._exit = True
        await real_compose(widget)

    monkeypatch.setattr(VllmProfileRepository, "load", load_once_the_view_mounts)
    monkeypatch.setattr(Widget, "_compose", compose_as_the_user_leaves)
    async with app.run_test(size=(120, 40)) as pilot:
        try:
            screen = await _open_models(app)
            screen.llm_window.active_view = "vllm"
            await until(lambda: screen._vllm_view() is not None, timeout=60)
            view = screen._vllm_view()
            await until(lambda: view.is_mounted, timeout=60)
            await pilot.pause()
            assert painted_over == ["python3.12"]
            assert not view.query("#vllm-raw-arguments")
            assert app._exception is None, app._exception
        finally:
            mounting.set()
            app._exit = False


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ("--seed 1", "--seed\x00"))
async def test_a_raw_arguments_edit_read_after_the_view_left_is_dropped(
    models_app, typed
):
    """The edit is queued while the view leaves; its help label is gone by then."""
    app = models_app
    async with app.run_test(size=(120, 40)):
        screen = await _open_models(app)
        screen.llm_window.active_view = "vllm"
        await until(
            lambda: (
                (view := screen._vllm_view()) is not None
                and view.is_mounted
                and view._profiles_ready
            ),
            timeout=60,
        )
        view = screen._vllm_view()
        arguments = view.query_one("#vllm-raw-arguments", TextArea)
        with arguments.prevent(TextArea.Changed):
            arguments.text = typed
        edit = TextArea.Changed(arguments)
        assert edit.time > view._mounted_at  # Else it is dropped for being early.
        await view.remove()
        saved = view.draft
        view._on_raw_arguments_changed(edit)
        assert view.draft == saved
