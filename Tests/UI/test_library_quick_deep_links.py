"""TASK-55021: a second deep link into Library while the first redraws it.

The second link cancels the first one's worker inside the whole-screen rebuild.
A link that opens a conversation does no rebuild of its own, so the first one
has to finish, or Library is left without content, rail and navigation bar.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.widgets import Button

from Tests.UI.removal_window import hold_exit, until
from Tests.UI.test_library_media_export_no_freeze import _media_host
from Tests.UI.test_library_shell import (
    LIBRARY_TEST_SIZE,
    LibraryHarness,
    _active_library_screen,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_INGEST,
)
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


class GuardedLibrary(TextualAppGuards, LibraryHarness):
    """The Library host with the real app's guards; they alone leave it empty."""


async def test_a_conversation_link_during_another_links_rebuild_opens() -> None:
    host = GuardedLibrary(_media_host().app_instance)
    async with host.run_test(size=LIBRARY_TEST_SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        if screen.query("#library-rail-explore-all"):
            screen.query_one("#library-rail-explore-all", Button).press()
        await _wait_for_selector(screen, pilot, "#library-row-browse-media")
        await pilot.pause()
        await host.workers.wait_for_complete()

        old = screen.query_one("#screen-content")
        gate = asyncio.Event()
        hold_exit(old.children[0], gate)
        screen.apply_navigation_context({LIBRARY_NAV_CONTEXT_INGEST: True})
        try:
            await until(lambda: not old._running, "the rebuild never started", 15)
            first = [w for w in host.workers if w.is_running]
            screen.apply_navigation_context(
                {LIBRARY_NAV_CONTEXT_CONVERSATION_ID: "chat-2"}
            )
            await until(
                lambda: any(w.is_cancelled for w in first),
                "the second link did not cancel the first",
            )
            await asyncio.sleep(0.05)  # Let the cancel reach the pumps.
        finally:
            gate.set()
        await until(
            lambda: (
                old not in screen.children
                and screen.query("#library-conversations-canvas")
            ),
            "Library is empty",
            15,
        )
        assert screen.query("MainNavigationBar")
        assert screen._selected_conversation_id == "chat-2"
        assert host._task is not None and not host._task.done()
        await host.workers.wait_for_complete()
        await pilot.pause()
