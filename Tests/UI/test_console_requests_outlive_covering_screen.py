"""TASK-54573: Console work asked for under another screen outlives that screen.

Textual hands a ``call_after_refresh`` callback to the screen on top, not to the
caller's. When that screen closes before its next idle, the callback goes with
it. Each request below keeps a "scheduled" flag that only its callback clears,
so one lost callback used to end that update for as long as the Console lived.

The order is forced with a covering screen that never runs what is queued on it.
Every test then makes a second, ordinary change and checks what the user sees:
a flag that merely looks clear would not be enough.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import Static

from tldw_chatbook.UI.Console_Modules.left_rail import ConsoleLeftRail
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscript
from tldw_chatbook.Widgets.Console.console_workspace_tree import ConsoleWorkspaceTree

from . import test_console_bounded_section as bounded
from . import test_console_rail_reconciliation as left
from . import test_console_transcript_selection_prune_bound as prune
from .test_console_inspector_navigation import _open_inspector
from .test_console_right_rail import make_console_pilot

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class _ClosesBeforeItsNextIdle(Screen):
    async def _invoke_and_clear_callbacks(self) -> None:
        """Run nothing queued here, as a screen removed at once."""


async def _ask_while_covered(app, owner, request) -> None:
    """Call ``request`` under another screen and close that screen at once.

    ``owner`` is the node that asks: it has handled its own queue, and so has
    passed the callback on, before the covering screen closes.
    """
    await app.push_screen(_ClosesBeforeItsNextIdle())
    request()
    handled = asyncio.Event()
    owner.call_later(handled.set)
    await asyncio.wait_for(handled.wait(), 10)
    await app.pop_screen()


async def _until(pilot, predicate, description: str) -> None:
    for _ in range(250):
        if predicate():
            return
        await pilot.pause(0.02)
    pytest.fail(f"never happened after the covering screen closed: {description}")


async def test_a_section_still_caps_long_content() -> None:
    section, content = bounded._section(3)
    app = bounded._Harness(section)
    async with app.run_test(size=(60, 30)) as pilot:
        await _until(
            pilot,
            lambda: (
                section.viewport.content_region.height == 3
                and not section._reconcile_scheduled
            ),
            "the first layout, with nothing left to run",
        )

        await _ask_while_covered(app, section, section.request_reconcile)

        content.update(bounded._lines(25))
        section.request_reconcile()
        await _until(
            pilot,
            lambda: (
                section.viewport.content_region.height == 20 and section.hint.display
            ),
            "25 lines capped at 20 rows with a hint",
        )


@pytest.mark.parametrize("covered", [False, True])
async def test_after_refresh_work_still_sees_the_new_layout(covered) -> None:
    """Moving the callback to the widget's own screen must not run it early."""
    section, content = bounded._section(3)
    app = bounded._Harness(section)
    async with app.run_test(size=(60, 30)) as pilot:
        await _until(pilot, lambda: content.region.height == 3, "the first layout")
        if covered:
            await app.push_screen(Screen())
            await pilot.pause()
        seen: list[int] = []
        content.update(bounded._lines(9))
        section.call_after_refresh(lambda: seen.append(content.region.height))
        await _until(pilot, lambda: seen, "the callback")
        assert seen == [9]


async def test_the_left_rail_still_marks_sections_below_the_fold() -> None:
    app = left._RailHarness()
    async with app.run_test(size=(60, 120)) as pilot:
        rail = app.query_one(ConsoleLeftRail)
        await left._wait_for_rail_condition(pilot, rail, lambda: True, attempts=80)
        hint = rail.query_one("#console-left-rail-outer-hint", Static)
        assert not hint.display

        await _ask_while_covered(app, rail, rail.request_allocation_reconcile)

        await pilot.resize_terminal(60, 18)
        await _until(pilot, lambda: hint.display, "the hint on a short terminal")


async def test_the_workspace_tree_still_drops_a_stale_hover() -> None:
    app = left._RailHarness(
        workspace_state=left._native_workspace_tree_state(),
        workspace_tree_expanded_ids=frozenset({"workspace-1"}),
    )
    async with app.run_test(size=(60, 60)) as pilot:
        rail = app.query_one(ConsoleLeftRail)
        await left._wait_for_rail_condition(pilot, rail, lambda: True, attempts=80)
        tree = rail.query_one(ConsoleWorkspaceTree)

        await _ask_while_covered(app, rail, rail._refresh_workspace_tree_after_reflow)

        tree.hover_line = 0
        rail._workspace_tree_reflow_state = None  # The rows have moved.
        rail._refresh_workspace_tree_after_reflow()
        await _until(pilot, lambda: tree.hover_line == -1, "the stale hover cleared")


async def test_the_inspector_still_marks_content_below_the_fold() -> None:
    async with make_console_pilot(size=(160, 60)) as pilot:
        rail = await _open_inspector(pilot)
        body = rail.query_one("#console-inspector-rail-body", VerticalScroll)
        hint = rail.query_one("#console-inspector-outer-scroll-hint", Static)
        await body.remove_children()
        await _until(
            pilot,
            lambda: not hint.display and not rail._outer_reconcile_scheduled,
            "an empty Inspector without a hint",
        )

        await _ask_while_covered(pilot.app, rail, rail.request_outer_reconcile)

        tall = Static("tall")
        tall.styles.height = 200
        await body.mount(tall)
        rail.request_outer_reconcile()
        await _until(pilot, lambda: hint.display, "the hint under 200 rows")


async def test_the_transcript_still_drops_its_oldest_rows() -> None:
    app = prune.TwoSidedHarness()
    async with app.run_test(size=(110, 30)) as pilot:
        transcript = app.query_one(ConsoleTranscript)
        transcript.set_messages(prune._messages(60))
        await transcript.refresh_messages()
        await _until(
            pilot, lambda: not transcript._prune_check_scheduled, "the first check"
        )
        trimmed = len(transcript._pruned_message_ids)  # The first window's.

        await _ask_while_covered(app, transcript, transcript._schedule_prune_check)

        marks = app.app_config["chat_defaults"]
        high = transcript.virtual_size.height - 25
        marks["prune_low_watermark"], marks["prune_high_watermark"] = high // 2, high
        transcript._schedule_prune_check()
        await _until(
            pilot, lambda: len(transcript._pruned_message_ids) > trimmed, "rows dropped"
        )


async def test_the_agent_section_still_updates(monkeypatch) -> None:
    async with make_console_pilot() as pilot:
        console = pilot.app.screen
        synced = []
        real_sync = console._sync_console_agent_section
        monkeypatch.setattr(
            console,
            "_sync_console_agent_section",
            lambda: (synced.append(None), real_sync()),
        )
        await _until(
            pilot,
            lambda: not console._console_agent_fleet_sync_scheduled,
            "the start's own update",
        )

        await _ask_while_covered(
            pilot.app, console, console._request_console_agent_fleet_sync
        )

        await _until(
            pilot,
            lambda: not console._console_agent_fleet_sync_scheduled,
            "the update asked for under the other screen",
        )
        before = len(synced)
        console._request_console_agent_fleet_sync()
        await _until(pilot, lambda: len(synced) > before, "the next update")


async def test_an_unread_reminder_is_still_acknowledged(monkeypatch) -> None:
    async with make_console_pilot() as pilot:
        session = pilot.app.screen._session
        acknowledged = []

        async def acknowledge(visit) -> bool:
            acknowledged.append(visit)
            return True

        monkeypatch.setattr(session, "_acknowledge_manual_read_visit", acknowledge)
        session._pending_manual_read_visit = "first chat"

        await _ask_while_covered(
            pilot.app, pilot.app.screen, session.schedule_manual_read_acknowledgement
        )

        session._pending_manual_read_visit = "second chat"
        session.schedule_manual_read_acknowledgement()
        await _until(
            pilot, lambda: "second chat" in acknowledged, "the next chat acknowledged"
        )
