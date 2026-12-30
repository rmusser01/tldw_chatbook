"""TASK-65387: leaving Models while its llama.cpp pane mounts must not raise.

Textual creates no children in a widget that is being removed, or in any widget
once the app is exiting, but still sends it ``Mount``. The snapshot manager and
the pane's stock ``Select`` controls then looked those children up and raised
``NoMatches``. Two panels' workers did the same when what they load arrived too
late, and a worker's error ends the app. Leaving the screen quickly was enough.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from textual.app import App
from textual.widget import Widget
from textual.widgets import Select

from Tests.app_module_patches import set_app_global
from Tests.UI.app_factory import _build_test_app
from Tests.UI.removal_window import hold_exit, until
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeCatalog,
    RuntimeRegistryError,
)
from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_controls import (
    LlamaCppRuntimeControls,
)
from tldw_chatbook.UI.LLM_Management.llamacpp_runtime_install_panel import (
    LlamaCppRuntimeInstallPanel,
)
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen
from tldw_chatbook.Widgets.llamacpp_snapshot_manager import LlamaCppSnapshotManager

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "leaving"),
    (
        (LlamaCppSnapshotManager, "removed"),
        (LlamaCppSnapshotManager, "exiting"),
        (Select, "removed"),  # TASK-41141 covers every Select as the app exits.
    ),
)
async def test_leaving_models_while_the_llamacpp_pane_mounts_does_not_raise(
    monkeypatch, kind, leaving
):
    """Start the departure as each ``kind`` of widget, in turn, first composes."""
    real_compose = Widget._compose
    screen: LLMScreen | None = None
    left: list[str | None] = []
    left_now = False

    async def compose_as_the_user_leaves(widget):
        nonlocal left_now
        if (
            isinstance(widget, kind)
            and not left_now
            and widget.id not in left
            and widget.screen is screen
        ):
            left_now = True
            left.append(widget.id)
            if leaving == "removed":
                app.pop_screen()  # Only schedules the removal; compose inside it.
                await until(lambda: widget._pruning, timeout=60)
            else:
                widget.app._exit = True  # What App.exit and TldwCli._shutdown set.
        await real_compose(widget)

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
    monkeypatch.setattr(Widget, "_compose", compose_as_the_user_leaves)
    app = _build_test_app()
    async with app.run_test(size=(120, 40)) as pilot:
        while True:
            screen, left_now = LLMScreen(app), False
            await app.push_screen(screen)
            await until(
                lambda: (
                    left_now
                    or (
                        screen.query(LlamaCppSnapshotManager)
                        and all(widget.is_mounted for widget in screen.query("*"))
                    )
                ),
                timeout=60,
            )
            if not left_now:
                break
            await pilot.pause()
            assert app._exception is None, (left[-1], app._exception)
            app._exit = False  # Let the next round, and the teardown, run as usual.
            if screen in app.screen_stack:
                await app.pop_screen()
        # The last round mounted in full, so it names every widget to cover.
        assert left and set(left) == {widget.id for widget in screen.query(kind)}


@pytest.mark.asyncio
async def test_releases_that_load_as_their_panel_leaves_do_not_raise(monkeypatch):
    """The panel goes away before it composes; its worker then has the list."""
    loading, release, gone = threading.Event(), threading.Event(), asyncio.Event()
    real_compose = Widget._compose

    def held_releases():
        loading.set()
        release.wait(60)
        return ()

    panel = LlamaCppRuntimeInstallPanel(None, lambda _catalog: None)
    panel._installer = SimpleNamespace(
        available_releases=held_releases, recover_installs=lambda: None
    )

    async def compose_as_the_panel_leaves(widget):
        if widget is panel:
            hold_exit(panel, gone)  # Its Unmount would cancel the worker.
            panel.remove()
        await real_compose(widget)

    monkeypatch.setattr(Widget, "_compose", compose_as_the_panel_leaves)
    app = App()
    async with app.run_test():
        try:
            app.screen.mount(panel)
            await until(loading.is_set, timeout=60)
            (worker,) = [item for item in app.workers if item.node is panel]
            release.set()
            await until(lambda: worker.is_finished, timeout=60)
            assert worker.error is None
        finally:
            release.set()
            gone.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ("load", "observe"))
async def test_a_registry_error_as_the_controls_leave_does_not_raise(read):
    """The registry read fails once the controls' children are gone."""
    reading, release, gone = threading.Event(), threading.Event(), asyncio.Event()

    def failing_read():
        reading.set()
        release.wait(60)
        raise RuntimeRegistryError("registry busy")

    repository = SimpleNamespace(load=RuntimeCatalog, observe=RuntimeCatalog)
    panel = LlamaCppRuntimeControls(
        repository, executable_path=lambda: "", on_selection=lambda: None
    )
    panel._install_panel._installer = SimpleNamespace(
        available_releases=lambda: (), recover_installs=lambda: None
    )
    app = App()
    async with app.run_test() as pilot:
        try:
            await app.screen.mount(panel)
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert panel._ready
            setattr(repository, read, failing_read)
            worker = panel.run_worker(
                panel._action("reload")
                if read == "load"
                else panel._load_current_catalog(panel._catalog),
                exit_on_error=False,
            )
            await until(reading.is_set, timeout=60)
            hold_exit(panel._install_panel, gone)  # Unmount would cancel the worker.
            panel.remove()
            await until(lambda: not panel.query("#llamacpp-device-select"), timeout=60)
            release.set()
            await until(lambda: worker.is_finished, timeout=60)
            assert worker.error is None
        finally:
            release.set()
            gone.set()
