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
from textual.events import AppFocus
from textual.widgets import Button, Input

from Tests.UI.console_rail_section_helpers import (
    _wait_for_console_quiet,
    _wait_for_right_rail_condition,
    open_rail_section,
)
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_rail_filter_typing import _ScreenActionSpy, _tray_state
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
from tldw_chatbook.Widgets.Console.console_bounded_section import (
    ConsoleBoundedSection,
)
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
    moved_to: str | None, monkeypatch
) -> None:
    """The tree has a cursor row but not focus, so there is none to recover."""
    host = _console_host()
    async with host.run_test(size=(160, 44)) as pilot:
        console, tree = await _console_with_focused_search(host, pilot)
        tree.move_cursor(tree.workspace_nodes["w1"])
        await pilot.pause()

        # Hold the search before it starts. Once it has set the lane's query, any
        # other sync empties the tree, perhaps before the user has moved.
        held: list[tuple[str, bool]] = []
        search = console._workspace.transition_workspace_tree_search
        with monkeypatch.context() as patch:
            patch.setattr(
                console._workspace,
                "transition_workspace_tree_search",
                lambda query, disabled: held.append((query, disabled)),
            )
            await pilot.press("z")
            await _wait_for_right_rail_condition(
                pilot, lambda: bool(held), description="the held search"
            )
            if moved_to is not None:
                await _focus(pilot, console, moved_to)
            assert tree.workspace_nodes, "the tree emptied before the move"
        assert held == [("z", False)]
        search(*held[0])
        await _wait_for_results(pilot, console, "z")
        assert not tree.workspace_nodes

        if moved_to is not None:
            assert console.focused is console.query_one(moved_to)
            return
        await pilot.press("x")
        _assert_typing_in(console, "zx")


@pytest.mark.asyncio
async def test_the_caret_stays_at_the_end_when_a_late_sync_rewrites_the_box() -> None:
    """A sync built before the last key shortens the query, the next restores it."""
    app = _RailHarness(workspace_state=_native_workspace_tree_state())
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        search = app.query_one(SEARCH, Input)
        await _focus(pilot, app.screen, SEARCH)
        await pilot.press("k", "a", "y")
        await _focus(pilot, app.screen, TOGGLE)
        for query in ("ka", "kay"):
            rail.sync_workspace_context(
                replace(_native_workspace_tree_state(), workspace_query=query)
            )
            await _wait_for_right_rail_condition(
                pilot,
                lambda query=query: search.value == query,
                description=f"box {query!r}",
            )
        await _focus(pilot, app.screen, SEARCH)
        await pilot.press("x")

        assert search.value == "kayx"


@pytest.mark.asyncio
async def test_rows_around_the_kept_box_stay_in_order_and_fit_the_tray() -> None:
    plain = replace(_native_workspace_tree_state(), workspace_query="q")
    failed = replace(
        plain, workspace_error="Search failed.", workspace_retry_available=True
    )
    loading = replace(plain, workspace_loading=True)
    status, retry = "console-workspace-search-status", "console-workspace-search-retry"
    app = _RailHarness(workspace_state=plain)
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        tray = app.query_one("#console-workspaces-context", ConsoleWorkspaceContextTray)
        search = app.query_one(SEARCH)
        for state, below in (
            (loading, [status]),
            (failed, [status, retry]),
            (plain, []),
        ):
            app.query_one(ConsoleLeftRail).sync_workspace_context(state)

            def shown() -> list[str | None]:
                ids = [child.id for child in tray.children if child.display]
                return ids[ids.index(search.id) + 1 :]

            def fits() -> bool:
                last = [child for child in tray.children if child.display][-1]
                return tray.region.height == last.virtual_region.bottom

            await _wait_for_right_rail_condition(
                pilot,
                lambda below=below: shown()[: len(below) or None] == below and fits(),
                description=lambda below=below: (
                    f"{below}; got {shown()}, {tray.region}"
                ),
                stable_polls=3,
            )
            assert app.query_one(SEARCH) is search


def _failed_search_states():
    plain = replace(_native_workspace_tree_state(), workspace_query="q")
    return plain, replace(
        plain, workspace_error="Search failed.", workspace_retry_available=True
    )


def _more_conversations_states():
    return _tray_state("", ("Alpha",)), _tray_state("", ("Alpha", "Beta", "Gamma"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section_id", "tray_id", "states"),
    [
        ("workspace", "console-workspaces-context", _failed_search_states),
        ("conversations", "console-workspace-context", _more_conversations_states),
    ],
)
async def test_rows_added_while_a_section_is_collapsed_fit_when_it_reopens(
    section_id: str, tray_id: str, states, monkeypatch
) -> None:
    """A collapsed tray has no size, so its rebuild cannot be measured yet."""
    before, after = states()
    app = _RailHarness(workspace_state=before)
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        rail = app.query_one(ConsoleLeftRail)
        tray = app.query_one(f"#{tray_id}", ConsoleWorkspaceContextTray)
        section = app.query_one(
            f"#console-bounded-section-{section_id}", ConsoleBoundedSection
        )

        def bottom() -> int:
            shown = [child for child in tray.children if child.display]
            return shown[-1].virtual_region.bottom

        def section_shows_all() -> bool:
            # The Workspaces viewport is the tree, which sits below the tray.
            return all(
                section.region.contains_region(widget.region)
                for widget in (tray, section.viewport)
            )

        async def wait_until(condition, description: str) -> None:
            await _wait_for_right_rail_condition(
                pilot,
                condition,
                description=lambda: (
                    f"{description}; {tray.region}, content {bottom()}, "
                    f"height {tray.styles.height}, section {section.region}, "
                    f"viewport {section.viewport.region}"
                ),
                stable_polls=3,
            )

        await wait_until(
            lambda: tray.region.height == bottom() > 1 and section_shows_all(),
            "a settled tray",
        )
        # An earlier fit can leave an explicit height; only a new fit corrects it.
        old_height = tray.region.height
        tray.set_styles(height=old_height)

        rail.apply_section_open(section_id, False)
        await wait_until(lambda: tray.region.height == 0, "a collapsed section")
        rail.sync_workspace_context(after)
        await wait_until(
            lambda: tray.state is after and tray.has_current_publication(),
            "the new rows",
        )
        # Hand the tray its resize after the layouts that follow the reopening.
        held: list = []
        with monkeypatch.context() as patch:
            patch.setattr(tray, "call_after_refresh", held.append)
            rail.apply_section_open(section_id, True)
            await wait_until(
                lambda: bool(held) and bottom() > old_height, "the rows' layout"
            )
            await _settle(pilot)
        for callback in held:
            tray.call_after_refresh(callback)

        # The section keeps its own height, so it has to measure the tray again.
        await wait_until(
            lambda: old_height < tray.region.height == bottom() and section_shows_all(),
            "the rows to fit the tray and its section",
        )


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


@pytest.mark.asyncio
async def test_focus_is_recovered_when_the_tree_empties_in_an_unfocused_window() -> (
    None
):
    """Textual parks the focus while the terminal window is in the background."""
    app = _RailHarness(
        workspace_state=_native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )
    async with app.run_test(size=(60, 60)) as pilot:
        await _settle(pilot)
        tree = app.query_one(ConsoleWorkspaceTree)
        tree.move_cursor(tree.workspace_nodes["workspace-1"])
        await _focus(pilot, app.screen, "#console-workspace-tree")
        # What `AppBlur` does, in the same step as the emptying: a pending section
        # measurement can otherwise give the tree its focus back in between.
        app.app_focus = False
        assert app.focused is None

        app.query_one(ConsoleLeftRail).sync_workspace_context(
            replace(_native_workspace_tree_state(), workspace_tree=())
        )
        app.post_message(AppFocus())
        await _settle(pilot)

        assert app.focused is app.query_one(TOGGLE, Button)
