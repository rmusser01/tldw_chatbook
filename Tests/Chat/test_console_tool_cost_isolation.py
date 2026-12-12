"""TASK-33621.4: every test saves Console agent tool costs to its own file.

Review 2026-11-23 (round 6): the per-test cost file was a Tests/UI fixture,
but about 580 bootstrap-profile test files outside Tests/UI also drive the
Console (``Tests/Chat/test_console_light_surface_context_meter.py`` among
them) and share one data folder per pytest process. The fixture now lives in
``Tests/conftest.py``; this checks it from outside Tests/UI.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.bootstrap_profile


def test_a_non_ui_test_saves_tool_costs_to_its_own_file(
    console_tool_cost_file, tmp_path
) -> None:
    from tldw_chatbook import console_tool_costs as store

    assert store.tool_cost_path() == console_tool_cost_file
    assert tmp_path in console_tool_cost_file.parents
    store.save_costs({"key": 7})
    assert store.load_costs(console_tool_cost_file) == {"key": 7}


def test_save_costs_clamps_negative_values_and_keeps_larger_figures(
    console_tool_cost_file,
) -> None:
    """PR #3739 review: negative values clamp to 0 and never lower a saved figure."""
    from tldw_chatbook import console_tool_costs as store

    store.save_costs({"existing": 500, "other": 100}, console_tool_cost_file)
    store.save_costs({"existing": -10, "neg": -5}, console_tool_cost_file)
    loaded = store.load_costs(console_tool_cost_file)
    assert loaded == {"other": 100, "existing": 500, "neg": 0}
    assert list(loaded) == ["other", "existing", "neg"]


@pytest.mark.parametrize("handoff", ["ready", "fallback", "shutdown"])
@pytest.mark.asyncio
async def test_tool_cost_pending_max_merge_and_repaint_on_load(
    console_tool_cost_file, handoff, monkeypatch
) -> None:
    """Saved costs load once after startup and merge pending values before repaint."""
    import asyncio
    from types import SimpleNamespace

    from textual.app import App

    from tldw_chatbook import app_lifecycle, app_startup, console_tool_costs as store
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Console_Modules.context_spend import (
        ConsoleContextSpendController,
    )

    store.save_costs({"k1": 200, "k2": 500}, console_tool_cost_file)
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor
    submissions, publications = [], []

    def submit(executor, work):
        submissions.append(work.args[0])
        return run_in_executor(executor, work)

    monkeypatch.setattr(loop, "run_in_executor", submit)
    app = object.__new__(TldwCli)
    app._ui_ready = False
    app._post_mount_failed = False

    async def failed_setup():
        raise RuntimeError("setup failed")

    app._push_initial_screen = failed_setup
    screen = SimpleNamespace(
        app_instance=app,
        is_mounted=True,
        _sync_native_console_chat_ui=object(),
        run_worker=lambda work, **kwargs: publications.append((work, kwargs["group"])),
    )
    ctrl = object.__new__(ConsoleContextSpendController)
    ctrl._screen = screen
    ctrl._console_tool_costs_disk = None
    ctrl._console_tool_costs_pending = {}
    ctrl._console_tool_costs_busy = False
    ctrl._console_tool_costs_dirty = False

    assert ctrl._console_tool_costs_stored() == {}
    ctrl._console_store_tool_cost("k1", 350)
    ctrl._console_store_tool_cost("k1", 100)
    ctrl._console_store_tool_cost("k2", 100)
    assert ctrl._console_tool_costs_stored() == {}
    assert not submissions, "tool-cost I/O started before the startup handoff"
    assert publications == []

    if handoff == "shutdown":
        async def no_op(*_args):
            pass

        app._shutdown_app_owned_lifecycles = no_op
        app._retire_app_sqlite_handles = no_op
        monkeypatch.setattr(App, "_shutdown", no_op)
        monkeypatch.setattr(app_lifecycle, "arm_exit_watchdog", lambda **_kwargs: None)
        await app._shutdown()
        assert not hasattr(app, "_deferred_console_tool_cost_loads")
        assert not ctrl._console_tool_costs_busy
        assert ctrl._console_tool_costs_stored() == {}
        assert not hasattr(app, "_deferred_console_tool_cost_loads")
        assert submissions == []
        return

    if handoff == "fallback":
        await app._run_no_splash_post_mount_setup()
        assert app._post_mount_failed
    else:
        app._ui_ready = True
        app_startup._release_console_tool_cost_loads(app)

    for _ in range(50):
        if ctrl._console_tool_costs_disk is not None and not ctrl._console_tool_costs_busy:
            break
        await asyncio.sleep(0.02)

    assert submissions == ["load", "save"]
    assert ctrl._console_tool_costs_disk == {"k1": 350, "k2": 500}
    assert store.load_costs(console_tool_cost_file) == {"k1": 350, "k2": 500}
    assert publications == [
        (screen._sync_native_console_chat_ui, "console-context-publication")
    ]


@pytest.mark.asyncio
async def test_console_asks_the_app_accessors_not_its_flags_by_name(
    monkeypatch,
) -> None:
    """TASK-46180: TldwCli answers for its quit and boot flags; the Console asks it."""
    import asyncio
    from types import SimpleNamespace

    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.Console_Modules.context_spend import (
        ConsoleContextSpendController,
    )

    app = object.__new__(TldwCli)  # flags unset: not quitting, boot settled
    assert not app.exit_started()
    assert not app.hold_console_tool_cost_load(print)
    app._exit = True
    assert app.exit_started()
    app._exit, app._shutting_down = False, True
    assert app.exit_started()
    app._ui_ready, app._post_mount_failed = False, False
    assert app.hold_console_tool_cost_load(print)
    assert app._deferred_console_tool_cost_loads == [print]
    app._post_mount_failed = True
    assert not app.hold_console_tool_cost_load(print)

    loop = asyncio.get_running_loop()
    submissions = []

    def run_in_executor(*args):
        submissions.append(args)
        return loop.create_future()  # a started load fails the assert, not the double

    monkeypatch.setattr(loop, "run_in_executor", run_in_executor)
    ctrl = object.__new__(ConsoleContextSpendController)
    ctrl._screen = SimpleNamespace(app_instance=app)
    ctrl._console_tool_costs_busy = False
    ctrl._console_tool_costs_dirty = False
    ctrl._console_tool_costs_disk = None
    ctrl._console_tool_costs_pending = {}
    ctrl._console_tool_costs_io("load")  # the app is quitting: no load starts
    assert submissions == [] and not ctrl._console_tool_costs_busy
    assert app._deferred_console_tool_cost_loads == [print]
