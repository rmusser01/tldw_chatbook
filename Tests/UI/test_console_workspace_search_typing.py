"""TASK-49220 / TASK-38010: typing in the rail's 'Search workspaces' box.

Two things broke typing. Every changed sync, a landed search included, replaced
this input: keys pressed during the swap went elsewhere, and the refocused
replacement had its text selected, so the next key replaced the query. And a
search that emptied the workspace tree sent focus to the Workspaces toggle even
though the tree never had it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.widgets import Button, Input

from Tests.UI.console_rail_section_helpers import (
    _wait_for_console_quiet,
    _wait_for_right_rail_condition,
    open_rail_section,
)
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_rail_filter_typing import _ScreenActionSpy
from Tests.UI.test_console_rail_reconciliation import (
    _native_workspace_tree_state,
    _RailHarness,
    _settle,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
from tldw_chatbook.Widgets.Console.console_workspace_context import (
    ConsoleWorkspaceContextTray,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import ConsoleWorkspaceTree

SEARCH = "#console-workspace-search"
TOGGLE = "#console-rail-section-toggle-workspace"


def _console_host() -> ConsoleHarness:
    app = _build_test_app()
    _configure_native_ready_console(app)
    for workspace_id, name in (("w1", "Kayak trips"), ("w2", "Beta")):
        app.workspace_registry_service.create_workspace(
            workspace_id=workspace_id, name=name
        )
    return ConsoleHarness(app)


async def _console_with_focused_search(host, pilot):
    """Return the settled Console and its tree, with the search box focused."""
    console = host.screen_stack[-1]
    await _wait_for_selector(console, pilot, SEARCH)
    await open_rail_section(console, pilot, "workspace")
    await _wait_for_console_quiet(pilot, console)
    tree = console.query_one(ConsoleWorkspaceTree)
    await _focus(pilot, console, SEARCH)
    return console, tree


async def _focus(pilot, screen, selector: str) -> None:
    screen.query_one(selector).focus()
    await _wait_for_right_rail_condition(
        pilot,
        lambda: screen.focused is screen.query_one(selector),
        description=f"focus on {selector}",
    )


async def _wait_for_results(pilot, console, query: str) -> None:
    """Wait until the results for ``query`` landed and the tray was rebuilt."""
    tray = console.query_one("#console-workspaces-context", ConsoleWorkspaceContextTray)
    lane = console._workspace._workspace_tree_search

    def landed() -> bool:
        return (
            lane.settled_query == query
            and lane.request_key is None
            and tray.state.workspace_query == query
            and not tray.state.workspace_loading
            and not tray.recompose_in_flight
            and not console.console_pending_startup_work()
        )

    await _wait_for_right_rail_condition(
        pilot,
        landed,
        description=lambda: f"{query!r} results; settled={lane.settled_query!r}",
        timeout=15.0,
        stable_polls=3,
    )


def _assert_typing_in(console, text: str) -> None:
    search = console.query_one(SEARCH, Input)
    assert (search.value, getattr(console.focused, "id", None)) == (text, search.id)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_a_key_after_the_results_land_extends_the_query(monkeypatch) -> None:
    """TASK-38010: focus never leaves the box, so no key can go elsewhere."""
    host = _console_host()
    async with host.run_test(size=(160, 44)) as pilot:
        console, tree = await _console_with_focused_search(host, pilot)
        search = console.query_one(SEARCH, Input)
        moves: list[str | None] = []
        set_focus = console.set_focus

        def record_focus(widget, *args, **kwargs) -> None:
            moves.append(getattr(widget, "id", None))
            set_focus(widget, *args, **kwargs)

        monkeypatch.setattr(console, "set_focus", record_focus)

        with _ScreenActionSpy() as spy:
            # Capitals and "y", the Trace binding: neither may change or act.
            await pilot.press("K", "a", "y")
            await _wait_for_results(pilot, console, "Kay")
            assert list(tree.workspace_nodes) == ["w1"]
            _assert_typing_in(console, "Kay")

            await pilot.press("a", "k")
            _assert_typing_in(console, "Kayak")
            await _wait_for_results(pilot, console, "Kayak")

        _assert_typing_in(console, "Kayak")
        assert console.query_one(SEARCH) is search, "a search replaced the box"
        assert moves == []
        assert spy.trace_opens == 0


@pytest.mark.asyncio
async def test_focus_returning_to_the_box_does_not_select_the_query() -> None:
    app = _RailHarness(workspace_state=_native_workspace_tree_state())
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        await _focus(pilot, app.screen, SEARCH)
        await pilot.press("k", "a", "y")
        await _focus(pilot, app.screen, TOGGLE)
        await _focus(pilot, app.screen, SEARCH)
        await pilot.press("a", "k")

        assert app.query_one(SEARCH, Input).value == "kayak"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("moved_to", [None, "#console-native-composer"])
async def test_a_search_that_empties_the_tree_leaves_focus_with_the_user(
    moved_to: str | None,
) -> None:
    """The tree has a cursor row but not focus, so there is none to recover."""
    host = _console_host()
    async with host.run_test(size=(160, 44)) as pilot:
        console, tree = await _console_with_focused_search(host, pilot)
        tree.move_cursor(tree.workspace_nodes["w1"])
        await pilot.pause()

        await pilot.press("z", "q")
        if moved_to is not None:
            await _focus(pilot, console, moved_to)
        await _wait_for_results(pilot, console, "zq")
        assert not tree.workspace_nodes

        if moved_to is not None:
            assert console.focused is console.query_one(moved_to)
            return
        await pilot.press("x")
        _assert_typing_in(console, "zqx")


@pytest.mark.asyncio
async def test_emptying_an_unfocused_tree_does_not_take_focus_from_the_box() -> None:
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        tree = app.query_one(ConsoleWorkspaceTree)
        tree.move_cursor(tree.workspace_nodes["workspace-1"])
        await _focus(pilot, app.screen, SEARCH)

        # Only the tree: no tray rebuild refocuses the box afterwards.
        tree.sync_projection((), expanded_workspace_ids=frozenset())
        await _settle(pilot)

        assert app.focused is app.query_one(SEARCH)


@pytest.mark.asyncio
async def test_focus_is_recovered_when_the_emptied_tree_loses_it_first() -> None:
    """Textual blurs a hidden widget, which can run before the rail's handler."""
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        tree = app.query_one(ConsoleWorkspaceTree)
        tree.move_cursor(tree.workspace_nodes["workspace-1"])
        await _focus(pilot, app.screen, "#console-workspace-tree")

        app.query_one(ConsoleLeftRail).sync_workspace_context(
            replace(_native_workspace_tree_state(), workspace_tree=())
        )
        tree.blur()
        assert app.focused is not tree
        await _settle(pilot)

        assert app.focused is app.query_one(TOGGLE, Button)
