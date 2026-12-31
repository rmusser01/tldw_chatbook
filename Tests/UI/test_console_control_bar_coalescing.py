"""task-3010: the Console control-bar sync coalesces its mount-window burst.

cProfile (post-task-3011): `_sync_console_control_bar` executed 14 times
during one screen push at ~47ms each — 0.65s of a ~1.2s settled push, every
caller individually justified, nothing deduplicating them.

What is counted is the redraw, not the call (TASK-57038). A call is no longer
always a redraw: since b5251e9a6e one that finds the config busy draws nothing,
returns False and asks for a single later run. Those refusals took the call
count to 10-14 in one push, while the redraws stayed at 3 or 4.

Both tests use the Console the app opens by itself. They used to push a second
one, which raced the first: the count then covered both, and whichever landed
last suspended the other, whose syncs never ran. They wait for the Console's own
quiet signal, not for a number of pauses: the fixed count was the flake
task-15766 described here, where a mount still under way ran one more sync
inside the measured window.
"""

from __future__ import annotations

import asyncio

import pytest

from Tests.UI.console_rail_section_helpers import _wait_for_console_quiet
from Tests.UI.test_console_workspace_context_rail import (
    _wait_for_production_chat_screen,
)
from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture()
def sync_spy(monkeypatch):
    """Count real redraws of the control bar."""
    real_sync = ChatScreen._sync_console_control_bar_under_config
    calls: list[object] = []

    def counting_sync(self, rail_state=None):
        calls.append(rail_state)
        return real_sync(self, rail_state)

    monkeypatch.setattr(
        ChatScreen, "_sync_console_control_bar_under_config", counting_sync
    )
    return calls


async def test_screen_push_runs_a_bounded_number_of_control_bar_syncs(sync_spy):
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    async with app.run_test(size=(235, 52)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot, timeout=30)
        await _wait_for_console_quiet(pilot, screen)

    # 8, not fewer: the coalescer covers the sync-pipeline burst sites, but
    # immediacy-bearing callers stay direct — the scope-refresh pair and the
    # native-sync inline call (its precomputed rail_state anchors the rail
    # cascade ordering, TASK-251/task-3010 round 2), plus the provider/model
    # Select initializers that legitimately fire once each at mount. Was 14.
    # The visible hands-free Switch added two legitimate initialization
    # synchronizations; this still keeps the pre-coalescer count of 14 nearly
    # halved while rejecting an actual mount-window burst.
    assert len(sync_spy) <= 8, (
        f"control-bar sync ran {len(sync_spy)} times during one push — "
        "the mount-window burst is back"
    )


async def test_requested_sync_still_executes(sync_spy):
    """Coalescing must not swallow the sync: a request after the mount
    storm settles still produces exactly one additional execution."""
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    async with app.run_test(size=(235, 52)) as pilot:
        screen = await _wait_for_production_chat_screen(app, pilot, timeout=30)
        await _wait_for_console_quiet(pilot, screen)

        settled = len(sync_spy)
        screen._request_console_control_bar_sync()
        screen._request_console_control_bar_sync()
        screen._request_console_control_bar_sync()
        await _wait_for_console_quiet(pilot, screen)

    assert len(sync_spy) == settled + 1, (
        f"three coalesced requests produced {len(sync_spy) - settled} runs "
        "(expected exactly 1)"
    )


async def test_a_request_made_under_another_screen_outlives_that_screen(sync_spy):
    """TASK-54387: a run asked for while Settings covers the Console is the
    Console's own. ``call_after_refresh`` queued it on the covering screen; one
    that closed before its next idle took the run along, the request stayed
    "scheduled" for good, and every later full sync deferred to that lost run."""
    from textual.screen import Screen

    from Tests.UI.app_factory import _build_test_app

    class ClosesBeforeItsNextIdle(Screen):
        async def _invoke_and_clear_callbacks(self) -> None:
            """Run nothing queued here, as a screen removed at once."""

    app = _build_test_app()
    async with app.run_test(size=(235, 52)) as pilot:
        screen = ChatScreen(app)
        await app.push_screen(screen)

        async def ran_since(count: int) -> bool:
            for _ in range(250):
                await pilot.pause(0.02)
                if len(sync_spy) > count and not (
                    screen._console_control_bar_sync_scheduled
                ):
                    return True
            return False

        for _ in range(8):
            await pilot.pause()
        assert await ran_since(0), "the mount's own run never finished"

        await app.push_screen(ClosesBeforeItsNextIdle())
        settled = len(sync_spy)
        screen._request_console_control_bar_sync()
        assert screen._console_control_bar_sync_scheduled
        # The Console has handled the request before the covering screen closes.
        handled = asyncio.Event()
        screen.call_later(handled.set)
        await asyncio.wait_for(handled.wait(), 10)
        await app.pop_screen()

        assert await ran_since(settled), "the run was lost with the covering screen"
