"""TASK-55021: cancelling a task that awaits a DOM removal must not end the app.

Textual 8.2.8's ``AwaitRemove`` gathers the removed widgets' message-pump
tasks, and the App's own pump waits for the same ones. Cancelling the awaiting
task (an exclusive worker restarted by a second press, a stopped timer) cancels
those pumps; one that is still leaving then ends the App's loop with it, and
the app closes without a message.

Bare Textual apps, not the real one: this file needs no ``tldw_chatbook.app``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Static
from textual.worker import WorkerState

from Tests.UI.removal_window import hold_exit, until
from tldw_chatbook.UI.Navigation.base_app_screen import BaseAppScreen
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards

pytestmark = pytest.mark.asyncio

Removal = Callable[[Vertical], Awaitable[object]]

#: Every public way to remove widgets ends in ``App._prune``.
REMOVALS: dict[str, Removal] = {
    "remove": lambda host: host.children[0].remove(),
    "remove_children": lambda host: host.remove_children(),
    "query.remove": lambda host: host.query("*").remove(),
    "recompose": lambda host: host.recompose(),
}


class _Probe:
    def compose(self) -> ComposeResult:
        with Vertical(id="host"):
            yield Vertical(Static("old"))


class _VanillaApp(_Probe, App[None]):
    """Plain Textual app: a cancelled removal ends it."""


class _GuardedApp(TextualAppGuards, _Probe, App[None]):
    """Same app with the guards in the order ``TldwCli`` lists them."""


async def _cancel_during(app: App[None], removal: Removal) -> list[str]:
    """Cancel a worker inside ``removal`` and return what it ran afterwards."""
    host = app.query_one("#host", Vertical)
    old = host.children[0]
    gate = asyncio.Event()
    hold_exit(old.children[0], gate)
    after: list[str] = []

    async def work() -> None:
        await removal(host)
        after.append("went on")

    worker = app.run_worker(work())
    try:
        await until(lambda: not old._running, "the removal never started")
        worker.cancel()
        await until(lambda: worker.is_finished, "the worker was never cancelled")
        await asyncio.sleep(0.05)  # Let the cancel reach the pumps.
    finally:
        gate.set()
    return after


@pytest.mark.parametrize("name", REMOVALS)
async def test_a_cancelled_removal_ends_plain_textual(name: str) -> None:
    """Negative control: once this fails, Textual may no longer need the guard."""
    app = _VanillaApp()
    with pytest.raises(asyncio.CancelledError):
        async with app.run_test():
            await _cancel_during(app, REMOVALS[name])
            assert app._task is not None
            await until(app._task.done, "plain Textual survived the cancel")


@pytest.mark.parametrize("eager", [False, True], ids=["lazy", "eager"])
@pytest.mark.parametrize("name", REMOVALS)
async def test_a_cancelled_removal_finishes_and_the_app_stays_open(
    name: str, eager: bool
) -> None:
    app = _GuardedApp()
    # The real app starts its tasks eagerly; ``run_test`` does not by default.
    async with app.run_test(eager_task_factory=eager) as pilot:
        host = app.query_one("#host", Vertical)
        old = host.children[0]
        after = await _cancel_during(app, REMOVALS[name])
        await until(lambda: old not in host.children, "the old widget never left")
        assert after == [], "the cancelled worker must not go on"
        await host.mount(Static("new", id="new"))
        await pilot.pause()
        assert app._task is not None and not app._task.done()
        assert [child.id for child in host.children] == ["new"]


async def test_a_restarted_exclusive_worker_shows_only_the_last_result() -> None:
    """The shape of the real sites: remove, then mount, restarted mid-removal."""
    app = _GuardedApp()
    async with app.run_test():
        host = app.query_one("#host", Vertical)
        gate = asyncio.Event()
        old = host.children[0]
        hold_exit(old.children[0], gate)

        async def redraw(text: str) -> None:
            await host.remove_children()
            await host.mount(Static(text, id="same-id"))

        def start(text: str) -> None:
            app.run_worker(redraw(text), group="redraw", exclusive=True)

        start("first")
        await until(lambda: not old._running, "the removal never started")
        start("second")
        await asyncio.sleep(0.05)
        gate.set()
        await until(
            lambda: [str(c.render()) for c in host.query(Static)] == ["second"],
            "the second result is not the only one shown",
        )
        assert app._task is not None and not app._task.done()


async def test_a_widget_can_still_await_its_own_removal() -> None:
    """``AwaitRemove`` leaves out the task that awaits it; so must the guard."""
    done = asyncio.Event()

    class Leaver(Static):
        async def leave(self) -> None:
            await self.remove()
            done.set()

    class Host(TextualAppGuards, App[None]):
        def compose(self) -> ComposeResult:
            yield Leaver(id="leaver")

    app = Host()
    async with app.run_test():
        leaver = app.query_one(Leaver)
        leaver.call_next(leaver.leave)
        await until(done.is_set, "the widget waited for itself")
        await until(lambda: not app.query(Leaver), "the widget never left")


async def test_a_cancelled_screen_rebuild_still_fills_the_screen() -> None:
    """Without its rebuild a screen has nothing left, not even the nav bar."""

    class Screen(BaseAppScreen):
        def __init__(self) -> None:
            super().__init__(SimpleNamespace(), "probe")
            self.text = "old"

        def compose(self) -> ComposeResult:
            yield Vertical(Static(self.text), id="screen-content")

    class Host(TextualAppGuards, App[None]):
        pass

    app = Host()
    async with app.run_test():
        screen = Screen()
        await app.push_screen(screen)
        old = screen.query_one("#screen-content")
        gate = asyncio.Event()
        hold_exit(old.children[0], gate)
        worker = app.run_worker(screen.recompose())
        await until(lambda: not old._running, "the rebuild never started")
        screen.text = "new"  # What the cancelling action chose meanwhile.
        worker.cancel()
        await until(lambda: worker.is_finished, "the worker was never cancelled")
        gate.set()
        await until(
            lambda: [str(s.render()) for s in screen.query(Static)] == ["new"],
            "the screen is empty",
        )
        assert old not in screen.children


async def test_restarted_screen_rebuilds_do_not_pile_up() -> None:
    """A rebuild cancelled before its turn has removed nothing and must not run."""

    class Screen(BaseAppScreen):
        def __init__(self) -> None:
            super().__init__(SimpleNamespace(), "probe")
            self.composed = 0

        def compose(self) -> ComposeResult:
            self.composed += 1
            yield Vertical(Static("text"), id="screen-content")

    class Host(TextualAppGuards, App[None]):
        pass

    app = Host()
    async with app.run_test():
        screen = Screen()
        await app.push_screen(screen)
        old = screen.query_one("#screen-content")
        gate = asyncio.Event()
        hold_exit(old.children[0], gate)

        def restart() -> None:
            app.run_worker(screen.recompose(), group="rebuild", exclusive=True)

        screen.composed = 0
        restart()
        await until(lambda: not old._running, "the rebuild never started")
        for _ in range(5):
            restart()
            await asyncio.sleep(0.02)
        gate.set()
        await until(
            lambda: screen.composed and not screen.lock.is_locked,
            "the rebuild never finished",
        )
        await app.workers.wait_for_complete(
            [w for w in app.workers if not w.is_cancelled]
        )
        assert screen.composed == 2, "the started rebuild and the last one"
        assert len(screen.query(Static)) == 1


async def test_a_rebuild_inside_the_callers_own_batch_ends() -> None:
    """The batch holds the screen's lock for its task, so no other may wait."""

    class Screen(BaseAppScreen):
        def __init__(self) -> None:
            super().__init__(SimpleNamespace(), "probe")
            self.composed = 0

        def compose(self) -> ComposeResult:
            self.composed += 1
            yield Static("text")

    app = App[None]()
    async with app.run_test():
        screen = Screen()
        await app.push_screen(screen)

        async def work() -> None:
            async with screen.batch():
                await screen.recompose()

        worker = app.run_worker(work())
        await until(lambda: worker.is_finished, "the rebuild waited for its caller")
        assert worker.state is WorkerState.SUCCESS
        assert screen.composed == 2, "once when it opened, once for the rebuild"


async def test_a_top_level_widget_can_still_await_its_screens_rebuild() -> None:
    """Its own pump is one the rebuild waits for, so no other task may wait."""
    done = asyncio.Event()

    class Bar(Static):
        async def rebuild(self) -> None:
            await self.screen.recompose()
            done.set()

    class Screen(BaseAppScreen):
        def __init__(self) -> None:
            super().__init__(SimpleNamespace(), "probe")

        def compose(self) -> ComposeResult:
            yield Bar()

    class Host(TextualAppGuards, App[None]):
        pass

    app = Host()
    async with app.run_test():
        screen = Screen()
        await app.push_screen(screen)
        old = screen.query_one(Bar)
        old.call_next(old.rebuild)
        await until(done.is_set, "the widget waited for itself")
        await until(lambda: old not in screen.children, "the old widget never left")
        assert len(screen.query(Bar)) == 1
