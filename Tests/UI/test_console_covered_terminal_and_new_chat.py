"""The Console terminal and "New conversation" outlive a covering screen.

Textual hands a ``call_after_refresh`` callback to the screen on top, not to the
caller's. When that screen closes before its next idle, the callback goes with
it. The order is forced with a covering screen that never runs what is queued
on it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.screen import ModalScreen, Screen

from Tests.UI.test_console_terminal_integration import (
    TerminalNavigationHarness,
    _create_running_terminal,
    _terminal_app,
    _wait_until,
)
from Tests.UI.test_destination_shells import _build_test_app, _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Widgets.Console.console_terminal_workspace import TerminalViewport

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _Cover(ModalScreen):
    """Cover the Console, and close before running what is queued here."""

    async def _invoke_and_clear_callbacks(self) -> None:
        """Run nothing queued here, as a screen removed at once."""

    def holds(self, name: str) -> bool:
        return any(name in repr(callback) for callback, _ in self._callbacks)


async def _cover(host, hidden: bool) -> _Cover:
    """Cover the Console, which draws on unless a full screen is between."""
    if hidden:
        await host.push_screen(Screen())
    cover = _Cover()
    await host.push_screen(cover)
    return cover


async def _uncover(host, console) -> None:
    while host.screen is not console:
        await host.pop_screen()


covers = pytest.mark.parametrize("hidden", [False, True], ids=["in-view", "hidden"])


@covers
async def test_the_terminal_still_shows_new_output(
    tmp_path: Path, hidden: bool
) -> None:
    app, manager, _ = _terminal_app(permitted=True)
    session_id = _create_running_terminal(manager, tmp_path)

    def output(text: str) -> None:
        assert manager.offer_output(session_id, f"{text}\r\n".encode()).accepted
        assert manager.process_output(session_id, visible=True) is not None

    try:
        host = TerminalNavigationHarness(app)
        async with host.run_test(size=(160, 45)) as pilot:
            console = host.screen_stack[-1]
            await _wait_for_selector(console, pilot, "#console-native-composer")
            console.action_open_console_terminal()
            await _wait_for_selector(console, pilot, "#console-terminal-viewport")

            def shown(text: str) -> bool:
                viewport = console.query_one(
                    "#console-terminal-viewport", TerminalViewport
                )
                return text in str(viewport.renderable)

            output("before the cover")
            await _wait_until(pilot, lambda: shown("before the cover"), timeout=15)

            cover = await _cover(host, hidden)
            output("under the cover")
            await _wait_until(
                pilot,
                lambda: cover.holds("_queue_refresh") or shown("under the cover"),
                timeout=15,
            )
            await _uncover(host, console)

            output("after the cover")
            await _wait_until(pilot, lambda: shown("after the cover"), timeout=15)
            assert shown("under the cover")
    finally:
        manager.finalize_shutdown()


@covers
async def test_new_conversation_returns_after_a_rail_rebuild(hidden: bool) -> None:
    host = ConsoleHarness(_build_test_app())
    async with host.run_test(size=(211, 44)) as pilot:
        console = host.screen_stack[-1]
        control = "#console-new-workspace-conversation"
        await _wait_for_selector(console, pilot, control)
        await pilot.pause(0.5)
        before = console.query_one(control)

        def is_back() -> bool:
            return any(node is not before for node in console.query(control))

        cover = await _cover(host, hidden)
        console.query_one("#console-workspace-context").refresh(recompose=True)
        await _wait_until(
            pilot,
            lambda: (
                cover.holds("_on_console_workspace_context_recomposed") or is_back()
            ),
            timeout=15,
        )
        assert is_back() or not console.query(control)
        await _uncover(host, console)
        await _wait_until(pilot, is_back, timeout=15)
