"""A fresh profile's first Console view lists its one chat once (TASK-47885).

The 2026-12-19 walkthrough saw "Chat 1" twice in the Conversations rail on a
fresh profile's first Console view. Reproduced on dev 64e6b4b137 through both
first-run exits: the active-chat summary line under "Search all chats…" read
"Chat 1" directly above the Chats group's selected "Chat 1" row.
"""

from __future__ import annotations

import pytest

from Tests.UI.test_console_visible_turn_attention import _console_app, _reach_console

# Mounted-app tests that build app config in their body keep the
# collection-time profile (see test_console_visible_turn_attention.py).
pytestmark = pytest.mark.bootstrap_profile


def _painted_rail(app) -> list[str]:
    rail = app.screen.query_one("#console-left-rail")
    region = rail.region
    lines = [strip.text for strip in app.screen._compositor.render_strips()]
    return [
        line[region.x : region.right]
        for line in lines[region.y : region.bottom]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["start_chatting", "explore_home"])
async def test_first_console_view_lists_its_one_chat_once(route, tmp_path):
    app, _gateway = _console_app(tmp_path)
    async with app.run_test(size=(235, 52)) as pilot:
        chat = await _reach_console(app, pilot, route)
        for _ in range(10):
            await pilot.pause(0.1)
        (session,) = chat._console_chat_store.sessions()
        rail = _painted_rail(app)
        assert "Conversations" in "\n".join(rail)
        named = [line for line in rail if session.title in line]
        assert len(named) == 1, rail
