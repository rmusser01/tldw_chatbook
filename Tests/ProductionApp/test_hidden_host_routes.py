"""ADR-385 rule 3: hide the application on every route and look for busy loops.

A host hidden behind the ratatui shell holds updates (``App.batch_update``).
Textual then still runs after-refresh callbacks at idle, but lays nothing out,
so code that waits for a layout by asking to run again after the next refresh
repeats without end. One such loop used a whole core and starved the message
pump (TASK-47241). Rule 6 asks for this check before the shell is offered.

What it does not see: the loops ``Tests/requeue_counter.py`` cannot count, open
dialogs, content that changes while hidden, and terminal sizes other than the
four it tries. Console's right rail once looped at a single height, which
``Tests/UI/test_console_right_rail.py`` pins.

The route walk takes minutes, so it is marked slow. ``-rP`` prints each route's
CPU time and busiest callback::

    pytest Tests/ProductionApp/test_hidden_host_routes.py --run-slow -n 7 -rP
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
import time

import pytest
from textual import events
from textual.app import App
from textual.geometry import Size

from Tests.ProductionApp.test_reactive_ownership_maturity import (
    _production_app,
    _screen_wait_seconds,
)
from Tests.requeue_counter import count_requeues, over_limit
from tldw_chatbook.UI.Console_Modules.right_rail import ConsoleInspectorRail
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.screen_registry import (
    registered_screen_route_ids,
    resolve_screen_target,
)

pytestmark = pytest.mark.bootstrap_profile

#: ADR-385 rule 3 hides each route for 10 s.
HIDDEN_SECONDS = 10.0
#: The most often one callback of one owner may be asked for while the route is
#: entered, at one size, or across the full 10 s hidden total. On 2026-12-28 no
#: healthy route asked more than 20 times; the known loops made 330 requests or
#: more.
REPEAT_LIMIT = 100
SIZE = (180, 55)
#: The terminal's sizes while hidden: wide, single-pane, and back.
HIDDEN_SIZES = ((150, 45), (120, 40), (100, 30), SIZE)
ROUTES = registered_screen_route_ids()
SHARDS = 7


def _resize(app: App, width: int, height: int) -> None:
    """Resize as the driver does; ``pilot`` would wait for a refresh."""
    size = Size(width, height)
    app.post_message(events.Resize(size, size))


async def _until(ready: Callable[[], bool], failure: str) -> None:
    """Wait without ``pilot.pause``, which forces a screen update."""
    deadline = time.monotonic() + _screen_wait_seconds()
    while not ready():
        assert time.monotonic() < deadline, failure
        await asyncio.sleep(0.05)


async def _quiet(counts: Counter[str]) -> None:
    """Wait until little is asked for any more: the route has probably mounted.

    A loop never goes quiet, so this gives up after a while; the count that
    follows reports it. A route that mounts something only after a slow worker
    can look quiet too early.
    """
    deadline = time.monotonic() + _screen_wait_seconds()
    while time.monotonic() < deadline:
        before = counts.total()
        await asyncio.sleep(1.0)
        if counts.total() - before < 10:
            return


def _taken(counts: Counter[str]) -> Counter[str]:
    """Return what was counted so far and start again from nothing."""
    taken = counts.copy()
    counts.clear()
    return taken


async def _enter(app: App, route: str, counts: Counter[str]) -> None:
    """Switch to ``route`` while hidden and wait until it has mounted."""
    target = resolve_screen_target(route)[2]
    assert target is not None, f"{route} has no screen here"
    left = app.screen
    app.post_message(NavigateToScreen(route))
    await _until(
        lambda: any(
            type(screen) is target and screen is not left for screen in app.screen_stack
        ),
        f"{route} was not entered while hidden",
    )
    await _quiet(counts)


async def _open_inspector(app: App, counts: Counter[str]) -> ConsoleInspectorRail:
    """Open Console's Inspector, closed by default, so its sections take part."""

    def sections_mounted() -> bool:
        sections = app.screen.query("ConsoleInspectorRail ConsoleBoundedSection")
        return bool(sections) and all(section.is_mounted for section in sections)

    await _until(
        lambda: app.screen.is_mounted and sections_mounted(),
        "the Inspector's sections never mounted while hidden",
    )
    app.screen._set_console_rail_preference(right_open=True)
    await _quiet(counts)
    return app.screen.query_one(ConsoleInspectorRail)


@pytest.mark.slow
@pytest.mark.timeout(900)
@pytest.mark.asyncio
@pytest.mark.parametrize("shard", range(SHARDS))
async def test_no_route_spins_while_the_application_is_hidden(
    monkeypatch: pytest.MonkeyPatch, shard: int
) -> None:
    """Enter each route hidden, resize it while hidden, and count what repeats.

    The hold opens before the switch, so the route's first layout has not
    happened: the state that started TASK-47241's loop. The resizes stand for
    the terminal changing size behind the shell. Textual lays out on a resize
    even while updates are held, once, so a section that then wants another
    height waits for a second layout that does not come: the state that
    started TASK-55037's.
    """
    routes = ROUTES[shard::SHARDS]
    counts = count_requeues(monkeypatch)
    app = _production_app(monkeypatch)
    # Start elsewhere: the route the application opens on is not entered hidden.
    app._initial_tab_value = next(
        route for route in ("home", "stats", "logs") if route not in routes
    )
    first = resolve_screen_target(app._initial_tab_value)[2]
    found: dict[str, list[str]] = {}
    visited: list[str] = []

    async with app.run_test(size=SIZE):
        await _until(lambda: type(app.screen) is first, "the application never opened")
        for route in routes:
            windows: dict[str, Counter[str]] = {}
            inspector: ConsoleInspectorRail | None = None
            counts.clear()
            app._begin_batch()
            try:
                await _enter(app, route, counts)
                if route == "chat":
                    inspector = await _open_inspector(app, counts)
                windows["entry"] = _taken(counts)
                cpu = time.process_time()
                for width, height in HIDDEN_SIZES:
                    _resize(app, width, height)
                    await asyncio.sleep(HIDDEN_SECONDS / len(HIDDEN_SIZES))
                    windows[f"{width}x{height}"] = _taken(counts)
                cpu = time.process_time() - cpu
                assert app._batch_count, f"{route} ended the hold"
                if inspector is not None:
                    assert inspector.size.height, "the Inspector was never laid out"
            finally:
                if app._batch_count:
                    app._end_batch()
                app.refresh(layout=True)
            windows["hidden_10s"] = sum(
                (window for name, window in windows.items() if name != "entry"),
                Counter(),
            )
            if loops := [
                f"{name}: {loop}"
                for name, window in windows.items()
                for loop in over_limit(window, REPEAT_LIMIT)
            ]:
                found[route] = loops
            busiest = max(
                (
                    (n, what, name)
                    for name, window in windows.items()
                    for what, n in window.most_common(1)
                ),
                default=(0, "none", "none"),
            )
            print(f"{route}: {cpu:.1f} CPU-s, busiest {busiest}")
            visited.append(route)
            await asyncio.sleep(0.5)

    assert visited == list(routes)
    assert not found, f"loops while hidden: {found}"
