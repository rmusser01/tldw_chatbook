"""ADR-385 rule 3: hide the application on every route; nothing may spin.

A host hidden behind the ratatui shell holds updates (``App.batch_update``).
Textual then still runs after-refresh callbacks at idle, but lays nothing out,
so code that waits for a layout by asking to run again after the next refresh
repeats without end. One such loop used a whole core and starved the message
pump (TASK-47241). Rule 6 asks for this check before the shell is offered.

The route walk takes minutes, so it is marked slow. Run it with::

    pytest Tests/ProductionApp/test_hidden_host_routes.py --run-slow -n 7
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
import time
from typing import Any

import pytest
from textual import events
from textual.app import App
from textual.geometry import Size
from textual.message_pump import MessagePump
from textual.screen import Screen

from Tests.ProductionApp.test_reactive_ownership_maturity import _production_app
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.Navigation.screen_registry import (
    registered_screen_route_ids,
    resolve_screen_target,
)

pytestmark = pytest.mark.bootstrap_profile

#: ADR-385 rule 3 hides each route for 10 s.
HIDDEN_SECONDS = 10.0
#: The most often one callback of one widget may be asked for from the switch
#: on. On 2026-12-28 the loops ran 2,218 times or more.
REPEAT_LIMIT = 300
SWITCH_SECONDS = 30.0
SIZE = (180, 55)
#: The terminal's sizes while hidden: wide, single-pane, and back.
HIDDEN_SIZES = ((150, 45), (120, 40), (100, 30), SIZE)
ROUTES = registered_screen_route_ids()
SHARDS = 7


def _count_requeues(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count every request to run something after refresh, next or later.

    Args:
        monkeypatch: Restores Textual's methods after the test.

    Returns:
        Requests per kind, callback and asking widget.
    """
    counts: Counter[str] = Counter()

    def count(kind: str, callback: Any, sender: Any) -> None:
        while hasattr(callback, "func"):
            callback = callback.func
        name = getattr(callback, "__qualname__", type(callback).__name__)
        counts[
            f"{kind} {name} by {type(sender).__name__}#{getattr(sender, 'id', None)}"
        ] += 1

    invoke_later = Screen._invoke_later

    def after_refresh(screen: Screen, callback: Any, sender: Any) -> None:
        count("after refresh", callback, sender)
        invoke_later(screen, callback, sender)

    monkeypatch.setattr(Screen, "_invoke_later", after_refresh)
    for kind in ("call_next", "call_later"):
        original = getattr(MessagePump, kind)

        def counted(
            pump: MessagePump,
            callback: Any,
            *args: Any,
            _original: Callable[..., Any] = original,
            _kind: str = kind,
            **kwargs: Any,
        ) -> Any:
            count(_kind, callback, pump)
            return _original(pump, callback, *args, **kwargs)

        monkeypatch.setattr(MessagePump, kind, counted)
    return counts


def _loops(counts: Counter[str]) -> list[str]:
    return [f"{n}x {what}" for what, n in counts.most_common() if n > REPEAT_LIMIT]


def _resize(app: App, width: int, height: int) -> None:
    """Resize as the driver does; ``pilot`` would wait for a refresh."""
    size = Size(width, height)
    app.post_message(events.Resize(size, size))


async def _until(ready: Callable[[], bool], failure: str) -> None:
    """Wait without ``pilot.pause``, which forces a screen update."""
    deadline = time.monotonic() + SWITCH_SECONDS
    while not ready():
        assert time.monotonic() < deadline, failure
        await asyncio.sleep(0.05)


async def _quiet(counts: Counter[str]) -> None:
    """Wait until little is asked for any more: the route has mounted.

    A loop never goes quiet, so this gives up after a while; the count that
    follows reports it.
    """
    deadline = time.monotonic() + SWITCH_SECONDS
    while time.monotonic() < deadline:
        before = counts.total()
        await asyncio.sleep(1.0)
        if counts.total() - before < 10:
            return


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
    counts = _count_requeues(monkeypatch)
    app = _production_app(monkeypatch)
    # Start elsewhere: the route the application opens on is not entered hidden.
    app._initial_tab_value = "stats" if "home" in routes else "home"
    first = resolve_screen_target(app._initial_tab_value)[2]
    found: dict[str, list[str]] = {}
    visited: list[str] = []

    async with app.run_test(size=SIZE):
        await _until(lambda: type(app.screen) is first, "the application never opened")
        for route in routes:
            counts.clear()
            app._begin_batch()
            try:
                await _enter(app, route, counts)
                if route == "chat":
                    # The Inspector is closed by default, so its sections would
                    # not take part.
                    app.screen._set_console_rail_preference(right_open=True)
                    await _quiet(counts)
                cpu = time.process_time()
                for size in HIDDEN_SIZES:
                    _resize(app, *size)
                    await asyncio.sleep(HIDDEN_SECONDS / len(HIDDEN_SIZES))
                cpu = time.process_time() - cpu
                assert app._batch_count, f"{route} ended the hold"
            finally:
                app._end_batch()
                app.refresh(layout=True)
            if loops := _loops(counts):
                found[route] = loops
            print(f"{route}: {cpu:.1f} CPU-s, busiest {counts.most_common(1)}")
            visited.append(route)
            await asyncio.sleep(0.5)

    assert visited == list(routes)
    assert not found, f"loops while hidden: {found}"


def test_the_shards_cover_every_route() -> None:
    assert sorted(r for shard in range(SHARDS) for r in ROUTES[shard::SHARDS]) == list(
        ROUTES
    )


@pytest.mark.asyncio
async def test_the_count_catches_a_wait_that_asks_again_after_every_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check itself works: a layout wait written the wrong way is reported."""

    counts = _count_requeues(monkeypatch)
    app = App()

    def wait_for_layout() -> None:
        app.call_after_refresh(wait_for_layout)

    async with app.run_test():
        counts.clear()
        with app.batch_update():
            await asyncio.sleep(0.1)
            assert _loops(counts) == []
            wait_for_layout()
            await _until(lambda: bool(_loops(counts)), "the loop was not counted")
        assert "wait_for_layout" in _loops(counts)[0]
        app.exit()
