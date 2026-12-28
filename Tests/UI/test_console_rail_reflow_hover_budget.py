"""The rail's allocation reconcile must only disturb hover when rows moved.

TASK-22221 (holistic perf review of dev ``a71e62e4b``, finding 22221).
``ConsoleLeftRail._run_allocation_reconcile`` ends every pass in
``_refresh_workspace_tree_after_reflow``, which cleared the workspace tree's
hover row and recomputed its tooltip UNCONDITIONALLY. The reconcile runs at
roughly 5 Hz while a run streams, so a user resting the pointer on a tree row
lost the hover highlight and its tooltip several times a second -- two repaints
and a tooltip write per tick, for a tree that never moved.

Clearing hover IS correct when the reflow actually shifted the rows under the
pointer, which is why the leg exists. These gates hold both halves: an
unchanged tree keeps its hover, a moved tree loses it.
"""

from __future__ import annotations

import pytest
from textual import events

from Tests.UI.console_rail_section_helpers import (
    _wait_for_console_quiet,
    open_rail_section,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_rail_reconciliation import _wait_for_rail_condition
from Tests.UI.test_console_workspace_tree_cursor_layout import (
    APP_SIZE,
    _console_with_visible_probe_tree,
    _settle,
)
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Widgets.Console.console_workspace_tree import ConsoleWorkspaceTree

pytestmark = pytest.mark.bootstrap_profile

#: Reconcile passes per probe -- more than a second of streaming at ~5 Hz.
PASSES = 8


def _count_tooltip_recomputes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every tooltip recompute the tree is asked to perform."""

    calls: list[str] = []
    original = ConsoleWorkspaceTree._update_tooltip

    def counting(tree):
        calls.append("update_tooltip")
        return original(tree)

    monkeypatch.setattr(ConsoleWorkspaceTree, "_update_tooltip", counting)
    return calls


@pytest.mark.asyncio
async def test_reconcile_passes_that_move_nothing_keep_the_hover_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 5 Hz tick must not steal a stationary pointer's hover."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=APP_SIZE) as pilot:
        console, rail, tree = await _console_with_visible_probe_tree(host, pilot)
        hovered = tree.workspace_nodes["ws-alpha"]
        tree.hover_line = int(hovered.line)
        await _settle(pilot, passes=4)
        assert tree.hover_line == int(hovered.line)

        cleared = 0
        tooltips = _count_tooltip_recomputes(monkeypatch)
        for _ in range(PASSES):
            rail.request_allocation_reconcile()
            await _settle(pilot, passes=3)
            if tree.hover_line < 0:
                cleared += 1
                tree.hover_line = int(hovered.line)
                await _settle(pilot, passes=2)

        print(
            f"\n[t22221 hover] {PASSES} no-op reconcile passes: "
            f"hover_cleared={cleared}, tooltip_recomputes={len(tooltips)}"
        )
        assert cleared == 0, (
            f"hover cleared on {cleared}/{PASSES} passes that moved nothing"
        )
        # A tree that did not move costs the leg nothing at all.
        assert tooltips == [], tooltips


@pytest.mark.asyncio
async def test_a_reflow_that_moves_the_tree_still_clears_hover() -> None:
    """The leg must keep doing its job when the rows really do shift."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=APP_SIZE) as pilot:
        console, rail, tree = await _console_with_visible_probe_tree(host, pilot)
        hovered = tree.workspace_nodes["ws-alpha"]
        tree.hover_line = int(hovered.line)
        await _settle(pilot, passes=4)
        assert tree.hover_line == int(hovered.line)
        before = tree.region

        # A real rail geometry change: the tree's own region moves with it.
        rail.styles.width = 60
        rail.request_allocation_reconcile()
        await _settle(pilot, passes=8)

        assert tree.region != before, "the probe must actually move the tree"
        assert tree.hover_line == -1


@pytest.mark.asyncio
async def test_wheel_scrolling_the_rail_clears_hover_under_a_still_pointer() -> None:
    """TASK-48992: the wheel scrolls the rail, which moves the tree's rows."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    # A short terminal with open sections, so the rail itself has to scroll.
    async with host.run_test(size=(160, 30)) as pilot:
        console, rail, tree = await _console_with_visible_probe_tree(host, pilot)
        await open_rail_section(console, pilot, "character")
        await open_rail_section(console, pilot, "model")
        outer = rail.query_one("#console-left-rail-body")
        tree.move_cursor(tree.conversation_nodes["conv-a0"])
        # Opening a section scrolls the rail to it, so let that finish first.
        await _wait_for_console_quiet(pilot, console)
        await _wait_for_rail_condition(pilot, rail, lambda: True)
        outer.scroll_to(y=0, animate=False, immediate=True, force=True)
        hovered = tree.conversation_nodes["conv-a1"]
        await _wait_for_rail_condition(
            pilot,
            rail,
            lambda: (
                outer.scroll_y == 0
                and outer.region.contains(tree.region.x, tree.region.y + hovered.line)
            ),
        )

        pointer = (tree.region.x + 8, tree.region.y + hovered.line)
        assert await pilot.hover(tree, offset=(8, hovered.line))
        await _settle(pilot)
        assert tree.hover_line == hovered.line
        assert "conversation 1" in str(tree.tooltip)
        before = tree.region

        await pilot._post_mouse_events(
            [events.MouseScrollDown], host.screen, pointer, button=0
        )
        await _settle(pilot, passes=6)

        # The rail scrolled, not the tree, and another row is under the pointer.
        assert outer.scroll_y > 0 and tree.scroll_y == 0
        assert tree.region != before
        line = host.screen.get_style_at(*pointer).meta.get("line")
        assert line is not None and line != hovered.line
        assert tree.hover_line == -1
        assert "conversation 0" in str(tree.tooltip)


@pytest.mark.asyncio
async def test_hover_survives_a_reconcile_burst_then_clears_on_a_real_move() -> None:
    """Both halves in one session: quiet ticks, then a genuine reflow."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=APP_SIZE) as pilot:
        console, rail, tree = await _console_with_visible_probe_tree(host, pilot)
        hovered = tree.workspace_nodes["ws-alpha"]
        tree.hover_line = int(hovered.line)
        await _settle(pilot, passes=4)

        for _ in range(PASSES):
            rail.request_allocation_reconcile()
            await _settle(pilot, passes=2)
        assert tree.hover_line == int(hovered.line)

        rail.styles.width = 60
        rail.request_allocation_reconcile()
        await _settle(pilot, passes=8)
        assert tree.hover_line == -1


@pytest.mark.asyncio
async def test_reflow_leg_is_safe_when_the_tree_is_gone() -> None:
    """The deferred check must tolerate a tree removed between pass and settle."""

    app = _build_test_app()
    _configure_native_ready_console(app)
    host = ConsoleHarness(app)

    async with host.run_test(size=APP_SIZE) as pilot:
        console, rail, tree = await _console_with_visible_probe_tree(host, pilot)
        rail.request_allocation_reconcile()
        await tree.remove()
        await _settle(pilot, passes=6)

        # Directly, too: the leg is reachable from the reveal path as well.
        rail._refresh_workspace_tree_after_reflow()
        await _settle(pilot, passes=3)
