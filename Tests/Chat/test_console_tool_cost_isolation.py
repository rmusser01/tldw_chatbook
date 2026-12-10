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


@pytest.mark.asyncio
@pytest.mark.parametrize("maintenance_paused", (False, True))
async def test_tool_cost_pending_max_merge_and_repaint_on_load(
    console_tool_cost_file, maintenance_paused,
) -> None:
    """PR #3739 review: pending costs keep the max before load lands, merge
    within LIMIT, and repaint both summary and control bar when mounted."""
    import asyncio
    from contextlib import nullcontext
    from functools import partial
    from types import SimpleNamespace

    from tldw_chatbook import console_tool_costs as store
    from tldw_chatbook.UI.Console_Modules.context_spend import (
        ConsoleContextSpendController,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    store.save_costs({"k1": 200, "k2": 500}, console_tool_cost_file)
    calls: list[str] = []
    screen = SimpleNamespace(
        is_mounted=True,
        app_instance=SimpleNamespace(_ui_ready=False),
        _console_derivation_scope=nullcontext,
        _console_sync_maintenance_paused=maintenance_paused,
        _request_console_control_bar_sync=lambda *, delayed: calls.append("retry"),
        _sync_console_settings_summary=lambda: calls.append("summary"),
        _sync_console_control_bar_under_config=lambda _state: calls.append("bar"),
    )
    screen._sync_console_rail_and_controls = partial(
        ChatScreen._sync_console_rail_and_controls, screen
    )
    ctrl = object.__new__(ConsoleContextSpendController)
    ctrl._screen = screen
    ctrl._console_tool_costs_disk = None
    ctrl._console_tool_costs_pending = {}
    ctrl._console_tool_costs_busy = False
    ctrl._console_tool_costs_dirty = False

    assert ctrl._console_tool_costs_stored() == {}
    assert not ctrl._console_tool_costs_busy
    screen.app_instance._ui_ready = True
    # Start load, then record higher and lower values before load lands.
    assert ctrl._console_tool_costs_stored() == {}
    ctrl._console_store_tool_cost("k1", 350)
    ctrl._console_store_tool_cost("k1", 100)  # must not lower pending 350
    ctrl._console_store_tool_cost("k2", 100)  # lower than disk 500
    for _ in range(50):
        if ctrl._console_tool_costs_disk is not None and not ctrl._console_tool_costs_busy:
            break
        await asyncio.sleep(0.02)

    assert ctrl._console_tool_costs_disk is not None
    assert ctrl._console_tool_costs_disk["k1"] == 350
    assert ctrl._console_tool_costs_disk["k2"] == 500
    if maintenance_paused:
        assert calls and set(calls) == {"retry"}
        assert screen._console_control_bar_replay_whole_sync
    else:
        assert calls == ["summary", "bar"]
