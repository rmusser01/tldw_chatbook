"""A parked citation opens only on the Read load it was waiting for.

`handle_citation_activated` parks the cited item until the Read list's load
commits. A load that fails, or a different query that commits first, must
drop it: otherwise a later, unrelated refresh or search would pull the user
back to an old citation over whatever they picked since (PR #4039 review).
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from Tests.Watchlists.test_watchlists_pagination import _item, _open_screen, _page
from tldw_chatbook.UI.Watchlists_Modules.article_list import ArticleListPane

pytestmark = pytest.mark.bootstrap_profile


def _park_citation(screen, item) -> None:
    """Park a citation exactly as `handle_citation_activated` does mid-load."""
    screen._pending_citation_item = item
    screen._pending_citation_query_key = screen._reader_item_query().context_key


def _two_rows():
    return _page([2, 1], high_water=2, snapshot_count=2)


def _selected_id(screen) -> object:
    pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
    return (pane.selected_item or {}).get("id")


async def test_a_parked_citation_opens_when_its_own_load_commits():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _two_rows()
    cited = _item(1)

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        _park_citation(screen, cited)

        assert await screen._replace_items_snapshot(reason="refresh") is True

        assert _selected_id(screen) == cited["id"]
        assert screen._pending_citation_item is None


async def test_a_citation_whose_load_failed_does_not_open_on_a_later_refresh():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _two_rows()
    cited = _item(1)

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        _park_citation(screen, cited)
        controller.list_reader_items_page.side_effect = RuntimeError("offline")
        assert await screen._replace_items_snapshot(reason="refresh") is False

        controller.list_reader_items_page.side_effect = None
        assert await screen._replace_items_snapshot(reason="refresh") is True

        assert _selected_id(screen) != cited["id"]
        assert screen._pending_citation_item is None


async def test_a_different_query_committing_first_drops_the_citation():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _two_rows()
    cited = _item(1)

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        _park_citation(screen, cited)
        screen._items_search_query = "Item"

        assert await screen._replace_items_snapshot(reason="search") is True

        assert _selected_id(screen) != cited["id"]
        assert screen._pending_citation_item is None
