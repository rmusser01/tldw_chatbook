"""Transactional cached-snapshot pagination regressions for Watchlists Read."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from textual.widgets import Input

from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_destination_shells import DestinationHarness, _static_text
from Tests.Watchlists.test_watchlists_collections_screen import (
    _settle_mount_items_load,
)
from Tests.Watchlists.waits import wait_until
from tldw_chatbook.UI.Watchlists_Modules.runs_pane import RunsPane
from tldw_chatbook.UI.Watchlists_Modules.reader_actions import mark_read_worker
from tldw_chatbook.Subscriptions.watchlist_item_page import (
    WatchlistItemCursor,
    WatchlistItemPage,
)
from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
    WatchlistsCollectionsScreen,
)
from tldw_chatbook.UI.Watchlists_Modules.article_list import (
    ArticleListPane,
    NextItemsPageRequested,
    PreviousItemsPageRequested,
)
from tldw_chatbook.UI.Watchlists_Modules.content_pane import ContentPane
from tldw_chatbook.UI.Watchlists_Modules.inspector_pane import (
    BreadcrumbScopeSelected,
    InspectorPane,
)
from tldw_chatbook.UI.Watchlists_Modules.items_pane import (
    ItemSelected,
    ItemsFilterChanged,
    RefreshItemsRequested,
)
from tldw_chatbook.UI.Watchlists_Modules.reader_item_snapshot import (
    ReaderItemSnapshot,
)
from tldw_chatbook.UI.Watchlists_Modules.region_layout import Region
from tldw_chatbook.UI.Watchlists_Modules.watchlist_tree import (
    TreeScope,
    TreeScopeChanged,
    WatchlistTree,
)

pytestmark = pytest.mark.bootstrap_profile


def _item(index: int, *, day: int = 13, status: str = "new") -> dict[str, object]:
    effective = f"2026-08-{day:02d} 12:{index % 60:02d}:00"
    return {
        "id": f"local:watchlist_item:{index}",
        "item_id": index,
        "title": f"Item {index}",
        "source_name": "Pagination feed",
        "status": status,
        "created_at": effective,
        "effective_date": effective,
        "content": f"Body {index}",
    }


def _items(ids: Iterable[int], *, day: int = 13) -> tuple[dict[str, object], ...]:
    return tuple(_item(index, day=day) for index in ids)


def _page(
    ids: Iterable[int],
    *,
    high_water: int,
    snapshot_count: int | None = None,
    has_more: bool = False,
    cursor: WatchlistItemCursor | None = None,
    day: int = 13,
) -> WatchlistItemPage:
    rows = _items(ids, day=day)
    if cursor is None and has_more and rows:
        last = rows[-1]
        cursor = WatchlistItemCursor(str(last["effective_date"]), int(last["item_id"]))
    return WatchlistItemPage(
        items=rows,
        has_more=has_more,
        snapshot_max_item_id=high_water,
        snapshot_count=snapshot_count,
        next_cursor=cursor,
    )


@asynccontextmanager
async def _open_screen(controller: AsyncMock):
    app = _build_test_app()
    host = DestinationHarness(app, "watchlists_collections")
    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        screen = host.screen_stack[-1]
        assert isinstance(screen, WatchlistsCollectionsScreen)
        # Let the mount-time workers (items, snapshot, tree, overview) finish
        # against the real controller before the mock goes in; otherwise they
        # would join or overwrite seeded test state after yield.
        await _settle_mount_items_load(screen, pilot)
        mount_groups = {"wc_items", "wc_snapshot", "wc_tree", "wc_overview"}

        def mount_workers_busy() -> bool:
            return any(
                worker.group in mount_groups and not worker.is_finished
                for worker in list(host.workers)
            )

        for _ in range(200):
            if not mount_workers_busy():
                break
            await pilot.pause(0.025)
        if mount_workers_busy():
            raise AssertionError("mount-time workers did not settle")
        controller.get_overview_data.return_value = {}
        screen._controller = controller
        yield screen, pilot


async def _wait_until(pilot, predicate: Callable[[], bool]) -> None:
    assert await wait_until(pilot, predicate), "condition did not become true"


@pytest.mark.asyncio
async def test_first_page_uses_typed_reader_query_without_cursor_or_watermark():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        range(50, 0, -1), high_water=50, snapshot_count=50
    )

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True

        controller.list_reader_items_page.assert_awaited_once_with(
            runtime_backend="local",
            limit=50,
            statuses=["new", "reviewed", "ingested"],
        )
        assert controller.list_items.await_count == 0
        assert isinstance(screen._items_snapshot, ReaderItemSnapshot)
        assert screen._items_snapshot.watermark == 50
        assert screen._items_snapshot.snapshot_count == 50
        assert [row["item_id"] for row in screen._loaded_items] == list(
            range(50, 0, -1)
        )


@pytest.mark.asyncio
async def test_next_uses_committed_watermark_and_cursor_and_deduplicates():
    controller = AsyncMock()
    first_cursor = WatchlistItemCursor("2026-08-13 12:01:00", 1)
    controller.list_reader_items_page.side_effect = [
        _page(
            range(50, 0, -1),
            high_water=50,
            snapshot_count=51,
            has_more=True,
            cursor=first_cursor,
        ),
        _page([1, 0], high_water=50, has_more=False),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        assert await screen._load_next_items_page() is True

        assert controller.list_reader_items_page.await_args_list[1].kwargs == {
            "runtime_backend": "local",
            "limit": 50,
            "statuses": ["new", "reviewed", "ingested"],
            "snapshot_max_item_id": 50,
            "after": first_cursor,
        }
        assert [row["item_id"] for row in screen._loaded_items] == [0]
        assert screen._items_snapshot.page_count == 2
        assert (
            sum(
                row["item_id"] == 1
                for page in screen._items_snapshot.pages
                for row in page
            )
            == 1
        )


@pytest.mark.asyncio
async def test_previous_and_cached_forward_present_without_io():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4, 3], high_water=4, snapshot_count=4, has_more=True),
        _page([2, 1], high_water=4),
    ]

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        assert await screen._load_next_items_page() is True
        controller.list_reader_items_page.reset_mock()

        screen.post_message(PreviousItemsPageRequested())
        await _wait_until(pilot, lambda: screen._items_page_index == 0)
        screen.post_message(NextItemsPageRequested())
        await _wait_until(pilot, lambda: screen._items_page_index == 1)

        assert controller.list_reader_items_page.await_count == 0
        assert [row["item_id"] for row in screen._loaded_items] == [2, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["failure", "cancel"])
async def test_interrupted_next_keeps_committed_page_reader_and_snapshot(interruption):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3], high_water=4, snapshot_count=4, has_more=True
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        open_item = prior_rows[0]
        screen._selected_content_item = open_item
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        content.item = open_item
        entered = asyncio.Event()
        pending: asyncio.Future[WatchlistItemPage] = (
            asyncio.get_running_loop().create_future()
        )

        async def next_page(**_kwargs):
            entered.set()
            return await pending

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = next_page
        task = asyncio.create_task(screen._load_next_items_page())
        await _wait_until(pilot, entered.is_set)
        if interruption == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            pending.set_exception(RuntimeError("unavailable"))
            assert await task is False

        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert screen._items_page_index == 0
        assert screen._selected_content_item is open_item
        assert content.item is open_item


@pytest.mark.asyncio
async def test_failed_next_presentation_rolls_back_rows_and_snapshot(monkeypatch):
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4, 3], high_water=4, snapshot_count=4, has_more=True),
        _page([2, 1], high_water=4),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        original_apply = pane.apply_page_items

        async def apply_then_fail(items, *, focus_first=False):
            await original_apply(items, focus_first=focus_first)
            if items and items[0]["item_id"] == 2:
                raise RuntimeError("presentation failed")

        monkeypatch.setattr(pane, "apply_page_items", apply_then_fail)

        assert await screen._load_next_items_page() is False
        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert pane.items is prior_rows
        assert screen._items_page_index == 0


@pytest.mark.asyncio
async def test_repeated_next_while_loading_coalesces_to_one_request():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3], high_water=4, snapshot_count=4, has_more=True
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        entered = asyncio.Event()
        release = asyncio.Event()

        async def pending(**_kwargs):
            entered.set()
            await release.wait()
            return _page([2, 1], high_water=4)

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = pending
        first = asyncio.create_task(screen._load_next_items_page())
        await _wait_until(pilot, entered.is_set)
        second = asyncio.create_task(screen._load_next_items_page())
        await pilot.pause(0.1)
        assert controller.list_reader_items_page.await_count == 1
        release.set()
        assert await first is True
        assert await second is True


@pytest.mark.asyncio
async def test_duplicate_only_continuations_are_bounded_and_not_cached_blank():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=2, has_more=True),
        _page([4], high_water=4, has_more=True),
        _page([4], high_water=4, has_more=True),
        _page([3], high_water=4),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        assert await screen._load_next_items_page() is True

        assert controller.list_reader_items_page.await_count == 4
        assert screen._items_snapshot.page_count == 2
        assert [row["item_id"] for row in screen._loaded_items] == [3]


@pytest.mark.asyncio
async def test_late_continuation_from_superseded_query_cannot_append():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=2, has_more=True
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        entered = asyncio.Event()
        old_result: asyncio.Future[WatchlistItemPage] = (
            asyncio.get_running_loop().create_future()
        )

        async def controlled(**kwargs):
            if kwargs.get("snapshot_max_item_id") is not None:
                entered.set()
                return await old_result
            return _page([9], high_water=9, snapshot_count=1)

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = controlled
        old_next = asyncio.create_task(screen._load_next_items_page())
        await _wait_until(pilot, entered.is_set)
        screen._items_search_query = "new query"
        assert await screen._replace_items_snapshot(reason="search") is True
        replacement = screen._items_snapshot
        old_result.set_result(_page([3], high_water=4))

        assert await old_next is False
        assert screen._items_snapshot is replacement
        assert [row["item_id"] for row in screen._loaded_items] == [9]


@pytest.mark.asyncio
async def test_refresh_requests_a_new_first_page_and_preserves_reader():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=2, has_more=True),
        _page([3], high_water=4),
        _page([9], high_water=9, snapshot_count=1),
    ]

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        assert await screen._load_next_items_page() is True
        open_item = screen._loaded_items[0]
        screen._selected_content_item = open_item
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        content.item = open_item
        controller.list_reader_items_page.reset_mock()

        screen.handle_refresh_items_requested(RefreshItemsRequested())
        await _wait_until(
            pilot, lambda: controller.list_reader_items_page.await_count == 1
        )
        await _wait_until(pilot, lambda: not screen._items_page_loading)

        kwargs = controller.list_reader_items_page.await_args.kwargs
        assert "snapshot_max_item_id" not in kwargs
        assert "after" not in kwargs
        assert screen._items_page_index == 0
        assert screen._selected_content_item is open_item
        assert content.item is open_item
        assert [row["item_id"] for row in screen._loaded_items] == [9]


@pytest.mark.asyncio
async def test_arrivals_use_the_committed_query_and_only_update_the_pill():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=17, has_more=True
    )
    controller.count_reader_item_arrivals.return_value = 3

    async with _open_screen(controller) as (screen, _pilot):
        screen._items_status_filter = "unread"
        screen._items_search_query = "Needle"
        assert await screen._replace_items_snapshot(reason="search") is True
        snapshot = screen._items_snapshot
        committed_kwargs = snapshot.query.as_kwargs()
        rows = screen._loaded_items
        screen._items_page_index = 2
        screen._selected_content_item = rows[0]

        # These are attempted, mutable controls. Arrival authority belongs to
        # the mounted snapshot, so none of them may leak into the count query.
        screen._items_status_filter = "all"
        screen._items_search_query = "Different attempted search"
        screen._pending_tree_scope = TreeScope(kind="source", source_id=999)

        assert await screen._refresh_items_pending_arrivals() is True

        controller.count_reader_item_arrivals.assert_awaited_once_with(
            runtime_backend="local",
            snapshot_max_item_id=snapshot.watermark,
            **committed_kwargs,
        )
        assert screen._items_snapshot is snapshot
        assert screen._loaded_items is rows
        assert screen._items_page_index == 2
        assert screen._selected_content_item is rows[0]
        assert screen._items_snapshot_count == 17
        assert screen._items_pending_arrivals == 3
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        assert pane.snapshot_count == 17
        assert pane.new_items_note == "3 new items"


@pytest.mark.asyncio
async def test_stale_arrivals_result_cannot_cross_snapshot_replacement():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        entered = asyncio.Event()
        pending: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        async def count(**_kwargs):
            entered.set()
            return await pending

        controller.count_reader_item_arrivals.side_effect = count
        task = asyncio.create_task(screen._refresh_items_pending_arrivals())
        await _wait_until(pilot, entered.is_set)
        prior = screen._items_snapshot
        controller.list_reader_items_page.return_value = _page(
            [9], high_water=9, snapshot_count=1
        )
        assert await screen._replace_items_snapshot(reason="refresh") is True
        assert screen._items_snapshot is not prior
        pending.set_result(7)

        assert await task is False
        assert screen._items_pending_arrivals == 0


@pytest.mark.asyncio
async def test_only_the_latest_arrivals_reconciliation_can_publish():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pending = [
            asyncio.get_running_loop().create_future(),
            asyncio.get_running_loop().create_future(),
        ]
        started = 0

        async def count(**_kwargs):
            nonlocal started
            index = started
            started += 1
            return await pending[index]

        controller.count_reader_item_arrivals.side_effect = count
        old = asyncio.create_task(screen._refresh_items_pending_arrivals())
        await _wait_until(pilot, lambda: started == 1)
        newest = asyncio.create_task(screen._refresh_items_pending_arrivals())
        await _wait_until(pilot, lambda: started == 2)
        pending[1].set_result(2)
        assert await newest is True
        pending[0].set_result(7)
        assert await old is False
        assert screen._items_pending_arrivals == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_name", "replacement"),
    [("_reactive_active_section", "sources"), ("_reactive_runtime_backend", "server")],
)
async def test_arrivals_cannot_publish_after_section_or_backend_changes(
    state_name, replacement
):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        entered = asyncio.Event()
        pending: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        async def count(**_kwargs):
            entered.set()
            return await pending

        controller.count_reader_item_arrivals.side_effect = count
        task = asyncio.create_task(screen._refresh_items_pending_arrivals())
        await _wait_until(pilot, entered.is_set)
        screen.__dict__[state_name] = replacement
        pending.set_result(4)

        assert await task is False
        assert screen._items_pending_arrivals == 0


@pytest.mark.asyncio
async def test_refresh_failure_keeps_arrival_notice_and_success_clears_it():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=17
    )

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        screen._items_pending_arrivals = 3
        screen._push_items_pager_state()
        prior = screen._items_snapshot
        controller.list_reader_items_page.side_effect = RuntimeError("offline")

        assert await screen._replace_items_snapshot(reason="refresh") is False
        assert screen._items_snapshot is prior
        assert screen._items_snapshot_count == 17
        assert screen._items_pending_arrivals == 3

        controller.list_reader_items_page.side_effect = None
        controller.list_reader_items_page.return_value = _page(
            [9], high_water=9, snapshot_count=21
        )
        assert await screen._replace_items_snapshot(reason="refresh") is True
        assert screen._items_snapshot.watermark == 9
        assert screen._items_snapshot_count == 21
        assert screen._items_pending_arrivals == 0
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        assert pane.snapshot_count == 21
        assert pane.new_items_note == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failure", "cancel", "success"])
async def test_refresh_preserves_search_authority_until_transactional_outcome(
    outcome,
):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        screen._items_search_query = "server-only-match"
        assert await screen._replace_items_snapshot(reason="search") is True
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane._filtered_items()] == [4]
        entered = asyncio.Event()
        pending: asyncio.Future[WatchlistItemPage] = (
            asyncio.get_running_loop().create_future()
        )

        async def refresh_page(**_kwargs):
            entered.set()
            return await pending

        controller.list_reader_items_page.side_effect = refresh_page
        screen._supersede_items_query_intent()
        task = asyncio.create_task(screen._replace_items_snapshot(reason="refresh"))
        await _wait_until(pilot, entered.is_set)

        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert screen._items_search_results_authoritative is True
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane._filtered_items()] == [4]

        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "failure":
            pending.set_exception(RuntimeError("offline"))
            assert await task is False
        else:
            pending.set_result(_page([9], high_water=9, snapshot_count=1))
            assert await task is True

        if outcome == "success":
            assert screen._items_snapshot is not prior_snapshot
            assert [row["item_id"] for row in screen._loaded_items] == [9]
        else:
            assert screen._items_snapshot is prior_snapshot
            assert screen._loaded_items is prior_rows
        assert screen._items_search_results_authoritative is True
        assert pane.search_results_authoritative is True
        expected_id = 9 if outcome == "success" else 4
        assert [row["item_id"] for row in pane._filtered_items()] == [expected_id]


@pytest.mark.asyncio
async def test_typed_search_never_presents_the_unfiltered_page_as_its_results():
    """TASK-45982: typing a term drops the old page's search authority.

    The committed page answers the empty query. Typing re-seeds the pane
    from screen state twice before the debounced reload commits
    (`_supersede_items_query_intent`, then the reload's own start), and both
    pushes used to restore the old page's authority: the pane skipped its
    client-side filter and showed every old row as the term's result. The
    reload is held so the pane is read before it commits.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        assert pane.search_results_authoritative is True
        entered = asyncio.Event()
        release = asyncio.Event()

        async def held_search(**_kwargs):
            entered.set()
            await release.wait()
            return _page([3], high_water=4, snapshot_count=1)

        controller.list_reader_items_page.side_effect = held_search
        try:
            pane.query_one("#items-search-input", Input).value = "Item 3"
            await _wait_until(pilot, entered.is_set)

            assert screen._items_search_query == "Item 3"
            assert [row["item_id"] for row in screen._loaded_items] == [4, 3, 2], (
                "precondition: the search reload has not committed"
            )
            assert pane.search_results_authoritative is False, (
                "the unfiltered page must not be presented as the search result"
            )
            assert [row["item_id"] for row in pane.displayed_items()] == [3]
        finally:
            release.set()
        await _wait_until(pilot, lambda: not screen._items_page_loading)

        assert screen._items_search_results_authoritative is True
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane.displayed_items()] == [3]


@pytest.mark.asyncio
async def test_superseded_presentation_rollback_keeps_a_typed_search_filtering():
    """TASK-45982: a rollback restores the old rows, not their old authority.

    A refresh is mounting its rows when a term is typed. The term supersedes
    the refresh, so `_publish_items_rows` rolls back to the committed page,
    and it used to restore the authority it read before the term existed:
    the old page came back as the term's result until the debounced reload
    landed. The debounce is stretched so nothing but the typed term
    supersedes the refresh.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        assert pane.search_results_authoritative is True
        screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 3600.0
        real_apply = pane.apply_page_items
        presenting = asyncio.Event()
        release = asyncio.Event()
        applied: list[list[object]] = []

        async def held_apply(items, *, focus_first=False):
            if not presenting.is_set():
                presenting.set()
                await release.wait()
            await real_apply(items, focus_first=focus_first)
            applied.append([row["item_id"] for row in items])

        pane.apply_page_items = held_apply
        controller.list_reader_items_page.return_value = _page(
            [5, 4, 3, 2], high_water=5, snapshot_count=4
        )
        try:
            screen.post_message(RefreshItemsRequested())
            await _wait_until(pilot, presenting.is_set)
            pane.query_one("#items-search-input", Input).value = "Item 3"
            await _wait_until(pilot, lambda: screen._items_search_query == "Item 3")
        finally:
            release.set()
        await _wait_until(pilot, lambda: len(applied) == 2)

        assert applied == [[5, 4, 3, 2], [4, 3, 2]], (
            "the refresh mounted, then rolled back"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [4, 3, 2]
        assert pane.search_results_authoritative is False, (
            "the rollback must not restore the old page's authority over the new term"
        )
        assert [row["item_id"] for row in pane.displayed_items()] == [3]

        del screen._ITEMS_SEARCH_DEBOUNCE_SECONDS
        controller.list_reader_items_page.return_value = _page(
            [3], high_water=5, snapshot_count=1
        )
        screen._request_items_search_reload()
        await _wait_until(pilot, lambda: not screen._items_page_loading)
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane.displayed_items()] == [3]


@pytest.mark.asyncio
@pytest.mark.parametrize("held_at", ["fetch", "rollback"])
async def test_status_then_search_ends_on_the_final_query_whichever_reload_runs(
    held_at,
):
    """TASK-45984: a same-key reload never waits on the run it cancelled.

    A status change, then a search edit, both handled before the status
    reload's first step: that reload reads the final query, and the debounced
    search reload asks for the same key. Starting the search reload as an
    exclusive `wc_items` worker cancels the status reload. Parked in its
    fetch, the cancelled run clears its in-flight entry at once (the usual
    order). Parked in `_publish_items_rows`' rollback, it is still in flight
    when the search reload starts; the dedupe used to await its completion,
    which resolves False, so nothing committed the final query's page. The
    debounce is stretched, then re-armed, so the search reload starts while
    the status reload is parked.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 3600.0
        real_apply = pane.apply_page_items
        parked = asyncio.Event()
        rolling_back = asyncio.Event()
        # Only cancellation ends the first park; this releases the rollback
        # park, and every park at teardown.
        release = asyncio.Event()
        fetches = 0
        applies = 0

        async def list_page(**_kwargs):
            nonlocal fetches
            fetches += 1
            if held_at == "fetch" and fetches == 1:
                parked.set()
                await release.wait()
            return _page([3], high_water=4, snapshot_count=1)

        async def apply(items, *, focus_first=False):
            nonlocal applies
            applies += 1
            if held_at == "rollback" and applies == 1:
                parked.set()
                await release.wait()
            elif held_at == "rollback" and applies == 2:
                rolling_back.set()
                await release.wait()
            await real_apply(items, focus_first=focus_first)

        def running_reloads() -> list:
            return [
                worker
                for worker in list(screen.workers)
                if worker.node is screen
                and worker.group == "wc_items"
                and not worker.is_finished
            ]

        controller.list_reader_items_page.side_effect = list_page
        pane.apply_page_items = apply
        try:
            # No await between the two handlers, so the status reload's
            # first step reads the final query.
            pane.set_reactive(ArticleListPane.status_filter, "unread")
            pane.set_reactive(ArticleListPane.search_query, "Item 3")
            screen.handle_items_filter_changed(ItemsFilterChanged("unread", ""))
            screen.handle_items_filter_changed(ItemsFilterChanged("unread", "Item 3"))
            final_key = screen._reader_item_query().context_key
            await _wait_until(pilot, parked.is_set)
            status_reload = screen._items_inflight_replacement
            assert status_reload is not None and status_reload[0] == final_key

            # The search reload's debounce elapses now, through its own timer.
            # The wrapper marks the search reload's first step; the test only
            # resumes once that step has decided between joining and fetching.
            real_replace = screen._replace_items_snapshot
            search_started = asyncio.Event()

            async def replace(**kwargs):
                search_started.set()
                return await real_replace(**kwargs)

            screen._replace_items_snapshot = replace
            screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 0.01
            screen._request_items_search_reload()
            if held_at == "rollback":
                await _wait_until(pilot, rolling_back.is_set)
                await _wait_until(pilot, search_started.is_set)
                assert not status_reload[1].done(), (
                    "forced order: the cancelled status reload is still in "
                    "flight after the same-key search reload's first step"
                )
                inflight = screen._items_inflight_replacement
                assert fetches == 2 and inflight is not None, (
                    "the search reload must fetch for itself, not join the "
                    "status reload its own start cancelled"
                )
                assert inflight[2] is not status_reload[2]
        finally:
            release.set()
        await _wait_until(
            pilot, lambda: not running_reloads() and not screen._items_page_loading
        )

        assert screen._items_snapshot.query.context_key == final_key, (
            "the Read pane must end on the page for the final query"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [3]
        assert [row["item_id"] for row in pane.items] == [3]
        assert screen._items_search_results_authoritative is True


@pytest.mark.asyncio
async def test_a_search_reload_joined_to_a_refresh_cancelled_later_still_commits():
    """TASK-45984 review: a join that ends in a cancellation fetches after all.

    Mark-all-read's refresh runs in its own worker group, so the debounced
    search reload for the same key joins it rather than cancelling it. Then
    `a`/`u` start an exclusive worker in that group, which cancels the
    refresh after the join. The join used to resolve False, and nothing
    committed the typed query's page.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 3600.0
        pane.set_reactive(ArticleListPane.search_query, "Item 3")
        screen.handle_items_filter_changed(ItemsFilterChanged("all", "Item 3"))
        final_key = screen._reader_item_query().context_key
        parked = asyncio.Event()
        release = asyncio.Event()
        fetches = 0

        async def list_page(**_kwargs):
            nonlocal fetches
            fetches += 1
            if fetches == 1:
                parked.set()
                await release.wait()
            return _page([3], high_water=4, snapshot_count=1)

        real_replace = screen._replace_items_snapshot
        search_started = asyncio.Event()

        async def replace(**kwargs):
            search_started.set()
            return await real_replace(**kwargs)

        def busy() -> bool:
            return any(
                worker.node is screen
                and worker.group in {"wc_items", "wl-mark-all-read"}
                and not worker.is_finished
                for worker in list(screen.workers)
            )

        controller.list_reader_items_page.side_effect = list_page
        try:
            refresh = screen.run_worker(
                screen._replace_items_snapshot(reason="refresh"),
                exclusive=True,
                group="wl-mark-all-read",
            )
            await _wait_until(pilot, parked.is_set)
            refresh_entry = screen._items_inflight_replacement
            assert refresh_entry is not None and refresh_entry[0] == final_key

            screen._replace_items_snapshot = replace
            screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 0.01
            screen._request_items_search_reload()
            await _wait_until(pilot, search_started.is_set)
            assert fetches == 1, "precondition: the search reload joined the refresh"
            assert screen._items_inflight_replacement is refresh_entry

            # Every pager push from here records whether loading was shown.
            real_push = screen._push_items_pager_state
            loading_at_push: list[bool] = []

            def record_push() -> None:
                loading_at_push.append(screen._items_page_loading)
                real_push()

            screen._push_items_pager_state = record_push
            # What `a` and `u` do to the group: an exclusive start cancels it.
            screen.run_worker(
                asyncio.sleep(0), exclusive=True, group="wl-mark-all-read"
            )
            await _wait_until(pilot, lambda: refresh.is_finished)
        finally:
            release.set()
        await _wait_until(pilot, lambda: not busy() and not screen._items_page_loading)

        assert screen._items_snapshot.query.context_key == final_key, (
            "the typed query's page must commit once the joined refresh is cancelled"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [3]
        assert fetches == 2
        assert loading_at_push and loading_at_push[0] is True, (
            "loading must stay shown from the cancellation until the joiner's "
            f"own fetch commits; pushes saw {loading_at_push}"
        )


@pytest.mark.asyncio
async def test_a_cancelled_scope_reload_with_a_joiner_still_clears_its_pending_scope():
    """TASK-45984 re-review: a joiner takes over loading, not the pending scope.

    A scope reload for the current scope is parked in its fetch, and
    mark-all-read's refresh joins it. The debounced search reload, a
    `wc_items` start that does not supersede, then cancels it. The joiner
    has no scope to apply and the new reload commits without one, so only
    the cancelled run can clear the pending scope; it used to skip that
    whenever a joiner was waiting.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        scope = screen.tree_scope
        parked = asyncio.Event()
        release = asyncio.Event()
        fetches = 0

        async def list_page(**_kwargs):
            nonlocal fetches
            fetches += 1
            if fetches == 1:
                parked.set()
                await release.wait()
            return _page([4, 3], high_water=4, snapshot_count=2)

        real_replace = screen._replace_items_snapshot
        refresh_started = asyncio.Event()

        async def replace(**kwargs):
            refresh_started.set()
            return await real_replace(**kwargs)

        def busy() -> bool:
            return any(
                worker.node is screen
                and worker.group in {"wc_items", "wl-mark-all-read"}
                and not worker.is_finished
                for worker in list(screen.workers)
            )

        controller.list_reader_items_page.side_effect = list_page
        try:
            screen._request_tree_scope(scope)
            await _wait_until(pilot, parked.is_set)
            assert screen._pending_tree_scope == scope, "precondition"
            scope_reload = screen._items_inflight_replacement
            assert scope_reload is not None

            screen._replace_items_snapshot = replace
            screen.run_worker(
                screen._replace_items_snapshot(reason="refresh"),
                exclusive=True,
                group="wl-mark-all-read",
            )
            screen._replace_items_snapshot = real_replace
            await _wait_until(pilot, refresh_started.is_set)
            assert scope_reload[1] in screen._items_inflight_joined, (
                "precondition: the refresh joined the scope reload"
            )

            screen._ITEMS_SEARCH_DEBOUNCE_SECONDS = 0.01
            screen._request_items_search_reload()
            await _wait_until(pilot, lambda: fetches >= 2)
        finally:
            release.set()
        await _wait_until(pilot, lambda: not busy() and not screen._items_page_loading)

        assert screen._pending_tree_scope is None, (
            "the cancelled scope reload must clear its pending scope"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [4, 3]


@pytest.mark.asyncio
async def test_a_joined_reload_ended_by_a_stray_cancelled_error_still_ends_loading():
    """TASK-45984 re-review: only a cancelled task hands loading to a joiner.

    The joiner fetches for itself only when the run it waited on had its
    task cancelled. A `CancelledError` that reaches the run some other way
    (here its fetch raises one) leaves the joiner returning False, so the
    run must end loading itself; it used to skip that whenever a joiner
    was waiting, and loading stayed shown with no reload left.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        parked = asyncio.Event()
        release = asyncio.Event()

        async def list_page(**_kwargs):
            parked.set()
            await release.wait()
            raise asyncio.CancelledError()

        real_replace = screen._replace_items_snapshot
        joiner_started = asyncio.Event()

        async def replace(**kwargs):
            joiner_started.set()
            return await real_replace(**kwargs)

        def busy() -> bool:
            return any(
                worker.node is screen
                and worker.group in {"wc_items", "wl-mark-all-read"}
                and not worker.is_finished
                for worker in list(screen.workers)
            )

        controller.list_reader_items_page.side_effect = list_page
        try:
            screen.post_message(RefreshItemsRequested())
            await _wait_until(pilot, parked.is_set)
            reload = screen._items_inflight_replacement
            assert reload is not None

            screen._replace_items_snapshot = replace
            screen.run_worker(
                screen._replace_items_snapshot(reason="refresh"),
                exclusive=True,
                group="wl-mark-all-read",
            )
            screen._replace_items_snapshot = real_replace
            await _wait_until(pilot, joiner_started.is_set)
            assert reload[1] in screen._items_inflight_joined, (
                "precondition: the second refresh joined the first"
            )
        finally:
            release.set()
        await _wait_until(pilot, lambda: not busy())

        assert screen._items_page_loading is False, (
            "no reload is left, so loading must not stay shown"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["next", "previous"])
async def test_paging_after_a_failed_search_reload_keeps_the_typed_term_filtering(
    direction,
):
    """TASK-45982 review: paging grants authority only over the typed term.

    The committed snapshot answers the empty query and has two pages. The
    typed term's reload fails, so that snapshot stays committed under the
    term. Paging it used to set authority again, and the pane showed the old
    query's page unfiltered as the term's result.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4, 3], high_water=4, snapshot_count=4, has_more=True),
        _page([2, 1], high_water=4),
    ]

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        if direction == "previous":
            assert await screen._load_next_items_page() is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        searches: list[dict[str, object]] = []

        async def list_page(**kwargs):
            if "after" in kwargs:
                return _page([2, 1], high_water=4)
            searches.append(kwargs)
            raise RuntimeError("search unavailable")

        controller.list_reader_items_page.side_effect = list_page
        pane.query_one("#items-search-input", Input).value = "Item 3"
        await _wait_until(
            pilot, lambda: len(searches) == 1 and not screen._items_page_loading
        )
        assert searches[0].get("search") == "Item 3"
        assert screen._items_search_results_authoritative is False, (
            "precondition: the failed reload left the old page parked"
        )

        if direction == "next":
            screen.post_message(NextItemsPageRequested())
            await _wait_until(pilot, lambda: screen._items_page_index == 1)
            expected: list[int] = []
        else:
            screen.post_message(PreviousItemsPageRequested())
            await _wait_until(pilot, lambda: screen._items_page_index == 0)
            expected = [3]

        assert screen._items_search_results_authoritative is False
        assert pane.search_results_authoritative is False, (
            "the old query's page must not be presented as the term's result"
        )
        assert [row["item_id"] for row in pane.displayed_items()] == expected


@pytest.mark.asyncio
async def test_a_whitespace_or_case_only_search_edit_keeps_the_committed_results():
    """TASK-45982 review: the query's own normalisation decides a term change.

    Backend search results can match on text the client-side filter does
    not see. An edit that only adds whitespace or changes case leaves the
    query, and those results, as they were: no re-query, and the authority
    the pane dropped on the keystroke comes back.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        search = pane.query_one("#items-search-input", Input)
        search.value = "Item Body"
        await _wait_until(pilot, lambda: screen._items_search_query == "Item Body")
        await _wait_until(pilot, lambda: not screen._items_page_loading)
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane.displayed_items()] == [4, 3, 2], (
            "precondition: the backend matched rows the substring filter would hide"
        )

        search.value = "item body "
        await _wait_until(pilot, lambda: screen._items_search_query == "item body ")

        assert screen._items_page_loading is False, "the query did not change"
        assert screen._items_search_results_authoritative is True
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane.displayed_items()] == [4, 3, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("committed", "typed"), [("STRASSE", "straße"), ("ÉLAN", "élan")]
)
async def test_a_non_ascii_case_edit_is_a_new_query(committed, typed):
    """TASK-45982 review: only what both search modes fold is one query.

    FTS5's default tokenizer folds case but not `ß` to `ss`, and the LIKE
    fallback folds ASCII case only, so each pair here can return different
    rows. A casefolded comparison called them one query: no re-query, and
    the committed page was pushed back as the new term's results.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        search = pane.query_one("#items-search-input", Input)
        search.value = committed
        await _wait_until(pilot, lambda: screen._items_search_query == committed)
        await _wait_until(pilot, lambda: not screen._items_page_loading)
        assert pane.search_results_authoritative is True
        requested: list[object] = []
        release = asyncio.Event()

        async def held(**kwargs):
            requested.append(kwargs.get("search"))
            await release.wait()
            return _page([3], high_water=4, snapshot_count=1)

        controller.list_reader_items_page.side_effect = held
        try:
            search.value = typed
            await _wait_until(pilot, lambda: screen._items_search_query == typed)
            assert screen._items_page_loading is True, "a different query re-fetches"
            assert pane.search_results_authoritative is False, (
                "the committed page must not be presented as the new term's result"
            )
            assert [row["item_id"] for row in pane.displayed_items()] == []
            await _wait_until(pilot, lambda: requested == [typed])
        finally:
            release.set()
        await _wait_until(pilot, lambda: not screen._items_page_loading)
        assert pane.search_results_authoritative is True
        assert [row["item_id"] for row in pane.displayed_items()] == [3]


@pytest.mark.asyncio
async def test_a_rollback_before_the_keystrokes_filter_message_keeps_the_pane_reset():
    """TASK-45982 review: a rollback keeps the reset the pane made on a keystroke.

    `ArticleListPane.on_input_changed` drops authority at once and queues
    `ItemsFilterChanged`; the screen drops its own only when that message
    is handled. A refresh rolled back in between used to restore authority
    from the screen's not-yet-updated flag. The refresh is cancelled and the
    keystroke delivered with no await between them, so its rollback runs
    before the screen handles the message.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3, 2], high_water=4, snapshot_count=3
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        search = pane.query_one("#items-search-input", Input)
        real_apply = pane.apply_page_items
        presenting = asyncio.Event()
        release = asyncio.Event()
        at_rollback: list[tuple[bool, bool]] = []

        async def held_apply(items, *, focus_first=False):
            if not presenting.is_set():
                presenting.set()
                await release.wait()
            else:
                at_rollback.append(
                    (
                        screen._items_search_results_authoritative,
                        pane.search_results_authoritative,
                    )
                )
            await real_apply(items, focus_first=focus_first)

        pane.apply_page_items = held_apply
        controller.list_reader_items_page.return_value = _page(
            [5, 4, 3, 2], high_water=5, snapshot_count=4
        )
        try:
            screen.post_message(RefreshItemsRequested())
            await _wait_until(pilot, presenting.is_set)
            refresh = next(
                worker
                for worker in list(screen.workers)
                if worker.node is screen
                and worker.group == "wc_items"
                and not worker.is_finished
            )
            refresh.cancel()
            with search.prevent(Input.Changed):
                search.value = "Item 3"
            pane.on_input_changed(Input.Changed(search, "Item 3"))
            await _wait_until(pilot, lambda: bool(at_rollback))
        finally:
            release.set()

        screen_authority, pane_authority = at_rollback[0]
        assert screen_authority is True, (
            "forced order: the rollback ran before the screen handled the keystroke"
        )
        assert pane_authority is False, (
            "the rollback must keep the pane's reset for the typed term"
        )
        await _wait_until(pilot, lambda: screen._items_search_query == "Item 3")
        await _wait_until(pilot, lambda: not screen._items_page_loading)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_filter", "search", "reason"),
    [("unread", "", "filter"), ("all", "needle", "search")],
)
async def test_query_replacement_keeps_old_rows_and_reader_until_commit(
    status_filter, search, reason
):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4, 3], high_water=4, snapshot_count=2
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        prior_rows = screen._loaded_items
        open_item = prior_rows[0]
        screen._selected_content_item = open_item
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        content.item = open_item
        entered = asyncio.Event()
        release = asyncio.Event()

        async def pending(**_kwargs):
            entered.set()
            await release.wait()
            return _page([8], high_water=8, snapshot_count=1)

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = pending
        if reason == "filter":
            screen.handle_items_filter_changed(
                ItemsFilterChanged(status_filter, search)
            )
        else:
            screen._items_search_query = search
            task = asyncio.create_task(screen._replace_items_snapshot(reason="search"))
        await _wait_until(pilot, entered.is_set)

        assert screen._loaded_items is prior_rows
        assert screen._selected_content_item is open_item
        assert content.item is open_item
        release.set()
        await _wait_until(pilot, lambda: not screen._items_page_loading)
        if reason == "search":
            assert await task is True

        assert screen._items_page_index == 0
        assert screen._items_snapshot.query.context_key[-2:] == (
            status_filter,
            search.casefold(),
        )
        assert open_item in screen._loaded_items, "filter/search pins the open article"


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["filter", "search"])
async def test_query_pin_is_cached_and_deduplicated_across_page_replay(reason):
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=1),
        _page([3], high_water=4, snapshot_count=2, has_more=True),
        _page([4, 2], high_water=4),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        open_item = screen._loaded_items[0]
        screen._selected_content_item = open_item
        if reason == "filter":
            screen._items_status_filter = "unread"
        else:
            screen._items_search_query = "needle"

        assert await screen._replace_items_snapshot(reason=reason) is True
        assert [row["item_id"] for row in screen._items_snapshot.page(0)] == [4, 3]
        assert 4 in screen._items_snapshot.seen_ids
        assert await screen._load_next_items_page() is True
        assert [row["item_id"] for row in screen._loaded_items] == [2]
        assert (
            sum(
                row["item_id"] == 4
                for page in screen._items_snapshot.pages
                for row in page
            )
            == 1
        )

        controller.list_reader_items_page.reset_mock()
        assert await screen._present_cached_items_page(0) is True
        assert [row["item_id"] for row in screen._loaded_items] == [4, 3]
        assert await screen._load_next_items_page() is True
        assert [row["item_id"] for row in screen._loaded_items] == [2]
        assert controller.list_reader_items_page.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["filter", "search"])
async def test_full_query_pin_caches_displaced_terminal_row(reason):
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([100], high_water=100, snapshot_count=1),
        _page(range(50, 0, -1), high_water=100, snapshot_count=50),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        screen._selected_content_item = screen._loaded_items[0]
        if reason == "filter":
            screen._items_status_filter = "unread"
        else:
            screen._items_search_query = "needle"

        assert await screen._replace_items_snapshot(reason=reason) is True
        snapshot = screen._items_snapshot
        assert len(snapshot.page(0)) == 50
        assert snapshot.page_count == 1
        assert snapshot.has_next(0) is True
        assert snapshot.cursor is None
        assert snapshot.has_more is False
        assert [row["item_id"] for row in snapshot.pending_items] == [1]
        assert snapshot.seen_ids == frozenset({100, *range(2, 51)})

        controller.list_reader_items_page.reset_mock()
        assert await screen._load_next_items_page() is True
        assert [row["item_id"] for row in screen._loaded_items] == [1]
        assert screen._items_snapshot.pending_items == ()
        assert (
            sum(
                row["item_id"] == 1
                for page in screen._items_snapshot.pages
                for row in page
            )
            == 1
        )
        assert await screen._load_next_items_page() is False
        assert controller.list_reader_items_page.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["filter", "search"])
async def test_query_pin_merges_displaced_row_with_service_continuation(reason):
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([100], high_water=100, snapshot_count=1, day=10),
        _page(
            range(50, 0, -1),
            high_water=100,
            snapshot_count=51,
            has_more=True,
            day=13,
        ),
        _page([0], high_water=100, day=12),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        screen._selected_content_item = screen._loaded_items[0]
        if reason == "filter":
            screen._items_status_filter = "unread"
        else:
            screen._items_search_query = "needle"

        assert await screen._replace_items_snapshot(reason=reason) is True
        assert screen._loaded_items[-1]["item_id"] == 100

        controller.list_reader_items_page.reset_mock()
        assert await screen._load_next_items_page() is True
        assert [row["item_id"] for row in screen._loaded_items] == [1, 0]
        assert controller.list_reader_items_page.await_count == 1


@pytest.mark.asyncio
async def test_early_undo_targets_pending_search_instead_of_previous_batch():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [21], high_water=21, snapshot_count=1
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed_mark(**kwargs):
        started.set()
        await release.wait()
        return [21]

    controller.mark_all_read.side_effect = delayed_mark
    controller.restore_items_new.return_value = [21]
    async with _open_screen(controller) as (screen, pilot):
        screen._items_search_query = "ice"
        assert await screen._replace_items_snapshot(reason="search")
        screen._last_mark_all_read_batch = [1, 2, 3]
        screen.action_mark_all_read()
        await _wait_until(pilot, started.is_set)
        screen.action_undo_mark_all_read()
        controller.restore_items_new.assert_not_awaited()
        release.set()
        await _wait_until(pilot, lambda: screen._reader_batch_state is None)
        controller.mark_all_read.assert_awaited_once_with(
            runtime_backend="local", snapshot_max_item_id=21, search="ice"
        )
        controller.restore_items_new.assert_awaited_once_with(
            runtime_backend="local", item_ids=[21]
        )
        assert not screen._last_mark_all_read_batch
        assert "Restored 1" in screen._reader_batch_receipt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [[], RuntimeError("locked")], ids=["no match", "failed write"]
)
async def test_a_second_mark_read_that_writes_nothing_keeps_the_undo(outcome):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [21], high_water=21, snapshot_count=1
    )
    controller.mark_all_read.side_effect = [outcome]
    controller.restore_items_new.return_value = [1, 2, 3]
    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="search")
        screen._last_mark_all_read_batch = [1, 2, 3]
        screen.action_mark_all_read()
        await _wait_until(pilot, lambda: screen._reader_batch_state is None)
        controller.mark_all_read.assert_awaited_once()
        screen.action_undo_mark_all_read()
        await _wait_until(pilot, lambda: not screen._last_mark_all_read_batch)
        controller.restore_items_new.assert_awaited_once_with(
            runtime_backend="local", item_ids=[1, 2, 3]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("section, toasts", [("runs", 0), ("rules", 1)])
async def test_a_failed_rules_load_toasts_on_rules_and_shows_inline_on_runs(
    section, toasts
):
    controller = AsyncMock()
    controller.list_alert_rules.side_effect = RuntimeError("locked")
    async with _open_screen(controller) as (screen, pilot):
        screen.app_instance.notify = Mock()
        screen.active_section = section
        await _wait_until(pilot, lambda: screen._rendered_section == section)
        rule = {"id": 1, "name": "Quiet", "enabled": True}
        screen._loaded_rules = screen._runs_rules = [rule]
        for pane in screen.query(RunsPane):
            pane.check_rules = [rule]
        screen.app_instance.notify.reset_mock()
        await screen._load_rules()
        assert screen.app_instance.notify.call_count == toasts
        # The last good list stays for Rules, which must not claim to be empty.
        assert screen._loaded_rules == [rule]
        for pane in screen.query(RunsPane):
            assert pane.check_rules is None
        assert bool(screen.query(RunsPane)) is (section == "runs")


@pytest.mark.asyncio
async def test_partial_undo_repaints_restored_rows_when_the_reload_fails():
    controller = AsyncMock()
    page = _page([2, 1], high_water=2, snapshot_count=2)
    for row in page.items:
        row["status"] = "reviewed"
    controller.list_reader_items_page.side_effect = [page, RuntimeError("locked")]
    controller.restore_items_new.return_value = [1]
    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial")
        screen._last_mark_all_read_batch = [1, 2]
        screen.action_undo_mark_all_read()
        await _wait_until(pilot, lambda: screen._reader_batch_state is None)
        assert "Restored 1 unread · 1 skipped" in screen._reader_batch_receipt
        assert {row["item_id"]: row["status"] for row in screen._loaded_items} == {
            1: "new",
            2: "reviewed",
        }


@pytest.mark.asyncio
async def test_mark_all_read_rebuilds_multi_page_unread_snapshot():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page(
            range(60, 10, -1),
            high_water=60,
            snapshot_count=60,
            has_more=True,
        ),
        _page([], high_water=60, snapshot_count=0),
    ]
    controller.mark_all_read.return_value = list(range(1, 61))

    async with _open_screen(controller) as (screen, _pilot):
        screen._items_status_filter = "unread"
        assert await screen._replace_items_snapshot(reason="filter") is True
        assert screen._items_snapshot.snapshot_count == 60
        assert screen._items_snapshot.has_next(0) is True

        await mark_read_worker(screen, screen._items_snapshot)

        assert controller.list_reader_items_page.await_count == 2
        assert screen._items_snapshot.snapshot_count == 0
        assert screen._loaded_items == []
        assert screen._items_snapshot.has_next(0) is False
        assert await screen._load_next_items_page() is False


@pytest.mark.asyncio
async def test_mark_all_read_closes_uncached_tail_when_rebuild_fails():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page(
            range(60, 10, -1),
            high_water=60,
            snapshot_count=60,
            has_more=True,
        ),
        RuntimeError("offline"),
    ]
    controller.mark_all_read.return_value = list(range(1, 61))

    async with _open_screen(controller) as (screen, _pilot):
        screen._items_status_filter = "unread"
        assert await screen._replace_items_snapshot(reason="filter") is True

        await mark_read_worker(screen, screen._items_snapshot)

        assert controller.list_reader_items_page.await_count == 2
        assert screen._items_snapshot.snapshot_count == 50
        assert screen._items_snapshot.has_next(0) is False
        assert await screen._load_next_items_page() is False


@pytest.mark.asyncio
async def test_failed_query_replacement_keeps_committed_query_rows_and_reader():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        open_item = prior_rows[0]
        screen._selected_content_item = open_item
        controller.list_reader_items_page.side_effect = RuntimeError("offline")
        screen._items_search_query = "new"

        assert await screen._replace_items_snapshot(reason="search") is False

        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert screen._selected_content_item is open_item


@pytest.mark.asyncio
async def test_same_query_pane_rebuild_uses_cache_and_preserves_selected_article():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=2, has_more=True),
        _page([3], high_water=4),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        assert await screen._load_next_items_page() is True
        selected = screen._loaded_items[0]
        screen._selected_content_item = selected
        screen._items_pending_arrivals = 3
        screen._push_items_pager_state()
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        pane.selected_item = selected
        controller.list_reader_items_page.reset_mock()

        await screen.query_one("#wl-workbench").refresh_region_content(Region.ITEMS)
        replacement = screen.query_one("#watchlists-items-pane", ArticleListPane)

        assert controller.list_reader_items_page.await_count == 0
        assert replacement.items is screen._loaded_items
        assert replacement.selected_item is selected
        assert replacement.page_number == 2
        assert replacement.snapshot_count == 2
        assert replacement.new_items_note == "3 new items"


@pytest.mark.asyncio
async def test_explicit_refresh_removes_an_out_of_predicate_pinned_row():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=1),
        _page([3], high_water=4, snapshot_count=1),
        _page([3], high_water=4, snapshot_count=1),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        pinned = screen._loaded_items[0]
        screen._selected_content_item = pinned
        screen._items_search_query = "needle"
        assert await screen._replace_items_snapshot(reason="search") is True
        assert [row["item_id"] for row in screen._loaded_items] == [4, 3]

        assert await screen._replace_items_snapshot(reason="refresh") is True
        assert [row["item_id"] for row in screen._loaded_items] == [3]
        assert screen._selected_content_item is pinned


@pytest.mark.asyncio
async def test_selection_records_committed_query_while_detail_fetch_is_pending():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        committed_query = screen._items_snapshot.query
        item = screen._loaded_items[0]
        started = asyncio.Event()
        detail: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        async def pending_content(**_kwargs):
            started.set()
            return await detail

        controller.get_item_content.side_effect = pending_content
        screen._mark_item_read_on_open = Mock()
        task = asyncio.create_task(screen.handle_item_selected(ItemSelected(item)))
        await _wait_until(pilot, started.is_set)
        screen._items_search_query = "pending"
        detail.set_result("Fetched")
        await task
        await _wait_until(pilot, lambda: screen._selected_content_item is item)

        assert screen._selected_content_item is item
        assert screen._selected_content_page_key == committed_query.context_key


@pytest.mark.asyncio
async def test_detail_result_cannot_select_from_replaced_snapshot():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=1),
        _page([9], high_water=9, snapshot_count=1),
    ]

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        stale_item = screen._loaded_items[0]
        started = asyncio.Event()
        detail: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        async def pending_content(**_kwargs):
            started.set()
            return await detail

        controller.get_item_content.side_effect = pending_content
        screen._mark_item_read_on_open = Mock()
        selection = asyncio.create_task(
            screen.handle_item_selected(ItemSelected(stale_item))
        )
        await _wait_until(pilot, started.is_set)
        old_snapshot = screen._items_snapshot
        screen._items_search_query = "replacement"
        assert await screen._replace_items_snapshot(reason="search") is True
        assert screen._items_snapshot is not old_snapshot
        assert [row["item_id"] for row in screen._loaded_items] == [9]

        detail_workers = [
            worker for worker in screen.workers if worker.group == "wc_item_detail"
        ]
        detail.set_result("Fetched stale body")
        await selection
        await screen.workers.wait_for_complete(detail_workers)

        content = screen.query_one("#watchlists-content-pane", ContentPane)
        assert screen._selected_content_item is None
        assert screen._selected_content_page_key is None
        assert content.item is None
        screen._mark_item_read_on_open.assert_not_called()


@asynccontextmanager
async def _held_open(pages: list[WatchlistItemPage]):
    """A Read screen whose page loads and article bodies finish on request.

    ``load`` starts one reload and returns once its query is waiting;
    ``commit`` lets it answer and mount. ``body`` lets the article body arrive
    and waits for that open to publish or be dropped. The first of ``pages`` is
    already committed. No order depends on timing.
    """
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = pages[0]
    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        controller.get_item_status.return_value = "new"
        screen._mark_item_read_on_open = Mock(wraps=screen._mark_item_read_on_open)
        remaining = iter(pages[1:])
        asked, answer = asyncio.Event(), asyncio.Event()
        reading, detail = asyncio.Event(), asyncio.Event()

        async def next_page(**_kwargs):
            page = next(remaining)
            asked.set()
            await answer.wait()
            return page

        async def content(**_kwargs):
            reading.set()
            await detail.wait()
            return "Fetched"

        controller.list_reader_items_page.side_effect = next_page
        controller.get_item_content.side_effect = content

        class Held:
            pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
            reader = screen.query_one("#watchlists-content-pane", ContentPane)

            async def load(self, start: Callable[[], None]) -> None:
                asked.clear()
                answer.clear()
                start()
                await _wait_until(pilot, asked.is_set)

            async def commit(self) -> None:
                before = screen._items_snapshot
                answer.set()
                await _wait_until(
                    pilot,
                    lambda: (
                        screen._items_snapshot is not before
                        and not screen._items_page_loading
                    ),
                )

            async def open(self, item_id: str) -> None:
                reading.clear()
                self.pane.select_item_by_id(item_id)
                await _wait_until(pilot, reading.is_set)

            async def body(self) -> None:
                detail.set()
                await _wait_until(
                    pilot,
                    lambda: (
                        not any(
                            worker.group == "wc_item_detail" and not worker.is_finished
                            for worker in list(screen.workers)
                        )
                    ),
                )

            def shown(self) -> str | None:
                assert screen._selected_content_item is self.reader.item
                return (self.reader.item or {}).get("id")

            def marked_read(self) -> list[str]:
                # Clearing the reader reports "no article", which marks nothing.
                calls = screen._mark_item_read_on_open.call_args_list
                return [call.args[0]["id"] for call in calls if call.args[0]]

        yield screen, pilot, controller, Held()


def _change_filter(screen) -> None:
    screen.query_one("#watchlists-items-pane", ArticleListPane).status_filter = "unread"


def _change_search(screen) -> None:
    screen.query_one("#items-search-input", Input).value = "Item"


def _press_refresh(screen) -> None:
    screen.handle_refresh_items_requested(RefreshItemsRequested())


_ROW = "local:watchlist_item:4"


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [[4], [5, 4]], ids=["one-row", "two-rows"])
@pytest.mark.parametrize("opened_first", [True, False])
@pytest.mark.parametrize("reload", [_change_filter, _change_search, _press_refresh])
async def test_an_open_survives_a_reload_that_still_lists_the_article(
    reload, opened_first, ids
):
    page = _page(ids, high_water=5, snapshot_count=len(ids))
    later = replace(
        page, items=tuple({**row, "title": "Corrected"} for row in page.items)
    )
    async with _held_open([page, later]) as (screen, pilot, controller, held):
        if opened_first:
            await held.open(_ROW)
        await held.load(lambda: reload(screen))
        if not opened_first:
            await held.open(_ROW)
        await held.commit()
        await held.body()

        assert held.shown() == _ROW
        assert held.reader.item is screen._loaded_items[-1], "the reloaded row"
        assert held.reader.item["title"] == "Corrected"
        assert held.reader.item["content"] == "Fetched"
        assert screen._selected_content_page_key == (
            screen._items_snapshot.query.context_key
        )
        assert held.marked_read() == [_ROW]
        await _wait_until(
            pilot, lambda: screen._loaded_items[-1]["status"] == "reviewed"
        )
        controller.update_item_status.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_open_does_not_wait_for_a_slow_reload():
    page = _page([4], high_water=4, snapshot_count=1)
    async with _held_open([page, page]) as (screen, _pilot, _controller, held):
        await held.open(_ROW)
        await held.load(lambda: _change_filter(screen))
        await held.body()
        assert held.shown() == _ROW
        await held.commit()
        assert held.shown() == _ROW
        assert held.marked_read() == [_ROW]


@pytest.mark.asyncio
async def test_a_filter_that_closes_the_old_article_keeps_the_one_being_opened():
    """All to Ignored closes a read article, but not the ignored one just pressed."""
    ignored = {**_item(4), "status": "ignored"}
    first = _page([5], high_water=5, snapshot_count=1)
    second = WatchlistItemPage(
        items=(ignored,),
        has_more=False,
        snapshot_max_item_id=5,
        snapshot_count=1,
        next_cursor=None,
    )
    async with _held_open([first, second]) as (screen, _pilot, _controller, held):
        old = screen._loaded_items[0]
        old["status"] = "reviewed"
        screen._selected_content_item = held.reader.item = old
        # The pane still lists the ignored row, as a page loaded before it did.
        screen._loaded_items.append(ignored)
        await held.load(lambda: setattr(held.pane, "status_filter", "dismissed"))
        await held.open(_ROW)
        await held.commit()
        assert held.shown() is None, "the old article does not belong in Ignored"
        await held.body()
        assert held.shown() == _ROW


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["before-commit", "after-commit"])
@pytest.mark.parametrize("opened_first", [True, False])
async def test_a_scope_change_drops_an_open_even_when_the_new_scope_lists_it(
    opened_first, finish
):
    page = _page([4], high_water=4, snapshot_count=1)
    scope = TreeScope(kind="source", source_id=9)
    async with _held_open([page, page]) as (screen, _pilot, _controller, held):
        if opened_first:
            await held.open(_ROW)
        await held.load(lambda: screen._request_tree_scope(scope))
        if not opened_first:
            await held.open(_ROW)
        if finish == "before-commit":
            await held.body()
            assert held.shown() == (None if opened_first else _ROW)
        await held.commit()
        assert screen.tree_scope == scope
        await held.body()
        # The commit itself retires opens, before the list reports its cleared row.
        before = screen._item_detail_generation
        screen._apply_tree_scope(scope)
        assert screen._item_detail_generation > before

        assert held.shown() is None
        if opened_first or finish == "after-commit":
            assert held.marked_read() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["section", "backend", "page"])
async def test_leaving_the_list_and_returning_drops_an_open(change):
    pages = [
        _page([4], high_water=4, snapshot_count=2, has_more=True),
        _page([3], high_water=4),
        _page([4], high_water=4, snapshot_count=2),
    ]
    async with _held_open(pages) as (screen, pilot, controller, held):
        await held.open(_ROW)
        controller.list_reader_items_page.side_effect = None
        controller.list_reader_items_page.return_value = pages[
            1 if change == "page" else 2
        ]
        if change == "page":
            assert await screen._load_next_items_page() is True
            assert await screen._present_cached_items_page(0) is True
        elif change == "section":
            screen.active_section = "sources"
            screen.active_section = "items"
        else:
            screen.runtime_backend = "server"
            screen.runtime_backend = "local"
        await _wait_until(
            pilot,
            lambda: (
                not screen._items_page_loading
                and [row["id"] for row in screen._loaded_items] == [_ROW]
            ),
        )
        await held.body()

        assert screen._selected_content_item is None
        assert held.marked_read() == []


def _press_next(screen) -> None:
    screen.run_worker(screen._load_next_items_page)


@pytest.mark.asyncio
@pytest.mark.parametrize("leave", [_change_search, _press_next])
async def test_a_page_without_the_article_drops_its_open_for_good(leave):
    with_it = _page([4], high_water=9, snapshot_count=2, has_more=True)
    without = _page([3], high_water=9, snapshot_count=2)
    async with _held_open([with_it, without, with_it]) as (screen, _p, _c, held):
        # Next drops an open that was already running, so press during its load.
        await held.load(lambda: leave(screen))
        await held.open(_ROW)
        await held.commit()
        assert _ROW not in [row["id"] for row in screen._loaded_items]
        await held.load(lambda: _press_refresh(screen))
        await held.commit()
        assert [row["id"] for row in screen._loaded_items] == [_ROW]
        await held.body()
        assert held.shown() is None
        assert held.marked_read() == []


@pytest.mark.asyncio
async def test_a_refresh_that_lost_the_old_article_keeps_the_one_being_opened():
    """The list was hidden and shown again while the refresh ran."""
    first = _page([5, 4], high_water=5, snapshot_count=2)
    second = _page([4], high_water=5, snapshot_count=1)
    async with _held_open([first, second]) as (screen, _pilot, _controller, held):
        old = screen._loaded_items[0]
        held.pane.set_reactive(ArticleListPane.selected_item, old)
        screen._selected_content_item = held.reader.item = old
        held.pane.focus_first_row_without_selecting()
        await held.load(lambda: _press_refresh(screen))
        screen._capture_items_view_state()
        assert screen._items_view_anchor_id == old["id"]
        await held.open(_ROW)
        await held.commit()
        assert held.shown() is None, "the old article left the list"
        await held.body()
        assert held.shown() == _ROW


@pytest.mark.asyncio
@pytest.mark.parametrize("typing", [True, False])
async def test_a_slow_open_never_takes_the_one_pane_from_a_typed_search(typing):
    page = _page([4], high_water=4, snapshot_count=1)
    async with _held_open([page, page]) as (screen, pilot, _controller, held):
        await pilot.resize_terminal(80, 30)
        await _wait_until(pilot, lambda: screen.has_class("wl-single"))
        await held.open(_ROW)
        if typing:
            search = screen.query_one("#items-search-input", Input)
            search.focus()
            await _wait_until(pilot, lambda: screen.focused is search)
        await held.body()
        await pilot.pause()

        assert held.shown() == (None if typing else _ROW)
        assert screen.has_class("wl-show-content") is not typing
        assert held.marked_read() == ([] if typing else [_ROW])

        if typing:
            # Clearing the selection interrupts nothing, so it still goes through.
            screen.selected_entity = screen._loaded_items[0]
            held.pane.selected_item = None
            await _wait_until(pilot, lambda: screen.selected_entity is None)
            assert screen.focused is search


@pytest.mark.asyncio
async def test_repeated_presses_load_the_article_once():
    page = _page([4], high_water=4, snapshot_count=1)
    async with _held_open([page]) as (screen, pilot, controller, held):
        assert not screen.has_class("wl-single")
        held.pane.focus_first_row_without_selecting()
        await pilot.press("enter")
        await _wait_until(pilot, lambda: controller.get_item_content.await_count)
        await pilot.press("enter", "enter")
        await held.body()
        assert held.shown() == _ROW
        assert controller.get_item_content.await_count == 1
        assert held.marked_read() == [_ROW]


@pytest.mark.asyncio
async def test_pressing_the_selected_row_opens_it_only_when_the_reader_lacks_it():
    """A one-row list has no other row to move to, so the press must recover."""
    held_row = _page([4], high_water=9, snapshot_count=1)
    without = _page([9], high_water=9, snapshot_count=1)
    async with _held_open([held_row, without, held_row]) as (
        screen,
        pilot,
        controller,
        held,
    ):
        await held.open(_ROW)
        await held.load(lambda: _press_refresh(screen))
        await held.commit()
        await held.body()
        assert held.shown() is None, "a page without the article drops its open"
        await held.load(lambda: _press_refresh(screen))
        await held.commit()

        assert not screen.has_class("wl-single")
        held.pane.focus_first_row_without_selecting()
        await pilot.pause()
        assert str(held.pane.selected_item["id"]) == _ROW
        assert held.shown() is None
        await pilot.press("enter")
        await _wait_until(pilot, lambda: held.shown() == _ROW)
        assert held.marked_read() == [_ROW]

        reads = controller.get_item_content.await_count
        await pilot.press("enter")
        await pilot.pause()
        assert controller.get_item_content.await_count == reads
        assert held.marked_read() == [_ROW]


@pytest.mark.asyncio
async def test_one_mutation_path_patches_every_cached_projection_without_query():
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4, 3], high_water=4, snapshot_count=3, has_more=True),
        _page([2], high_water=4),
    ]

    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        selected = screen._loaded_items[0]
        screen._selected_content_item = selected
        assert await screen._load_next_items_page() is True
        controller.list_reader_items_page.reset_mock()

        screen._patch_committed_items_after_mutation(
            4, status="reviewed", is_flagged=True
        )

        cached = screen._items_snapshot.page(0)[0]
        assert cached["status"] == "reviewed"
        assert cached["is_flagged"] is True
        assert selected["status"] == "reviewed"
        assert selected["is_flagged"] is True
        assert controller.list_reader_items_page.await_count == 0


@pytest.mark.parametrize(
    ("scope", "expected"),
    (
        (
            TreeScope(kind="source", source_id=9, parent_context="all"),
            {"source_id": 9},
        ),
        (
            TreeScope(kind="source", source_id=9, parent_context="unassigned"),
            {"source_id": 9, "unassigned_only": True},
        ),
        (
            TreeScope(kind="source", source_id=9, parent_context="unread"),
            {"source_id": 9, "status": "new"},
        ),
        (
            TreeScope(
                kind="source",
                source_id=9,
                watchlist_id=7,
                parent_context="watchlist",
            ),
            {"source_id": 9, "watchlist_id": 7},
        ),
    ),
)
def test_contextual_source_scope_emits_its_exact_reader_predicates(
    scope: TreeScope, expected: dict[str, object]
) -> None:
    screen = WatchlistsCollectionsScreen(Mock())

    assert screen._items_scope_query(scope) == expected


def test_query_identity_uses_explicit_contextual_scope_and_omits_page_index():
    screen = WatchlistsCollectionsScreen(Mock())
    screen.__dict__["_reactive_runtime_backend"] = "local"
    scope = TreeScope(
        kind="source",
        source_id=9,
        watchlist_id=7,
        parent_context="watchlist",
    )

    first = screen._items_page_key(scope=scope, status="unread", search=" Needle ")
    second = screen._items_page_key(scope=scope, status="unread", search="needle")

    assert first == second
    assert first == (
        "local",
        "source",
        "watchlist",
        7,
        9,
        "unread",
        "needle",
    )


def test_same_source_under_different_parents_has_distinct_query_identity():
    screen = WatchlistsCollectionsScreen(Mock())
    screen.__dict__["_reactive_runtime_backend"] = "local"
    scopes = (
        TreeScope(kind="source", source_id=9, parent_context="all"),
        TreeScope(kind="source", source_id=9, parent_context="unassigned"),
        TreeScope(kind="source", source_id=9, parent_context="unread"),
        TreeScope(
            kind="source",
            source_id=9,
            watchlist_id=7,
            parent_context="watchlist",
        ),
    )

    keys = {
        screen._items_page_key(scope=scope, status="all", search="") for scope in scopes
    }

    assert len(keys) == len(scopes)


def test_production_has_no_legacy_items_loader_or_offset_reader_calls():
    source = inspect.getsource(WatchlistsCollectionsScreen)

    assert "def _load_items(" not in source
    assert "self._load_items(" not in source
    assert "offset=" not in source[source.index("def _items_page_key") :]
    assert "list_reader_items_page" in source


@pytest.mark.asyncio
async def test_atomic_scope_keeps_committed_reader_until_first_page_mounts(
    monkeypatch,
):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        screen._wc_loaded = True
        screen._local_watchlist_count = 1
        screen._refresh_centre_header_for_scope()
        await _wait_until(pilot, lambda: bool(screen.query("#wc-watchlists-summary")))
        prior_scope = screen.tree_scope
        prior_rows = screen._loaded_items
        open_item = prior_rows[0]
        screen._selected_content_item = open_item
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        content.item = open_item
        content.position = "1 of 1"
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        screen._items_status_filter = "all"
        pane.status_filter = "all"
        pane.selected_item = open_item
        inspector = screen.query_one("#watchlists-entity-inspector", InspectorPane)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def replacement(**_kwargs):
            entered.set()
            await release.wait()
            return _page([9], high_water=9, snapshot_count=23, has_more=True)

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = replacement
        candidate_source_id = screen._watchlist_bundle_service()._db.add_subscription(
            name="Candidate feed",
            type="rss",
            source="https://atomic-candidate.example/feed",
        )
        await screen._load_tree_data().wait()
        candidate = TreeScope(
            kind="source",
            source_id=candidate_source_id,
            parent_context="unread",
        )
        screen._tree_all_source_rows = [
            {"id": candidate_source_id, "name": "Candidate feed"}
        ]
        tree = screen.query_one("#wl-tree", WatchlistTree)
        screen.post_message(TreeScopeChanged(candidate))
        await _wait_until(pilot, entered.is_set)

        assert screen.tree_scope == prior_scope
        assert tree.active_scope == prior_scope
        assert screen._loaded_items is prior_rows
        assert screen._selected_content_item is open_item
        assert content.item is open_item

        committed_paint: dict[str, object] = {}
        original_publish = screen._publish_items_rows

        async def observe_atomic_paint(*args, **kwargs):
            result = await original_publish(*args, **kwargs)
            if kwargs.get("atomic_batch"):
                committed_paint.update(
                    heading=_static_text(screen.query_one("#wc-watchlists-summary")),
                    inspector_scope=inspector.scope,
                    inspector_labels=list(inspector.breadcrumb_labels),
                    tree_scope=screen.query_one("#wl-tree", WatchlistTree).active_scope,
                    rows=[row["item_id"] for row in pane.items],
                    snapshot_count=screen._items_snapshot_count,
                    page_number=pane.page_number,
                    has_next=pane.has_next,
                    page_loading=pane.page_loading,
                    reader=content.item,
                )
            return result

        monkeypatch.setattr(screen, "_publish_items_rows", observe_atomic_paint)
        release.set()
        await _wait_until(pilot, lambda: bool(committed_paint))
        assert "All Unread / Candidate feed" in str(committed_paint["heading"])
        assert committed_paint["inspector_scope"] == candidate
        assert committed_paint["inspector_labels"] == [
            "All Unread",
            "Candidate feed",
        ]
        assert committed_paint["tree_scope"] == candidate
        assert committed_paint["rows"] == [9]
        assert committed_paint["snapshot_count"] == 23
        assert committed_paint["page_number"] == 1
        assert committed_paint["has_next"] is True
        assert committed_paint["page_loading"] is False
        assert committed_paint["reader"] is None
        assert screen.query_one("#wl-tree", WatchlistTree).active_scope == candidate
        assert [row["item_id"] for row in screen._loaded_items] == [9]
        assert screen._items_snapshot_count == 23
        assert screen._selected_content_item is None
        assert content.item is None
        assert content.position == ""
        assert pane.selected_item is None
        assert screen._items_status_filter == "all"
        assert pane.status_filter == "unread"
        assert pane.status_filter_disabled_reason == (
            "All Unread always shows unread items."
        )

        controller.list_reader_items_page.side_effect = None
        controller.list_reader_items_page.return_value = _page(
            [11], high_water=11, snapshot_count=1
        )
        restored_scope = TreeScope(kind="all")
        screen.post_message(TreeScopeChanged(restored_scope))
        await _wait_until(pilot, lambda: screen.tree_scope == restored_scope)

        assert screen._items_status_filter == "all"
        assert pane.status_filter == "all"
        assert pane.status_filter_disabled_reason is None


@pytest.mark.asyncio
async def test_pending_scope_failure_retains_committed_scope_and_names_both():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=17, has_more=True
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        screen._wc_loaded = True
        screen._local_watchlist_count = 1
        screen._refresh_centre_header_for_scope()
        await _wait_until(pilot, lambda: bool(screen.query("#wc-watchlists-summary")))
        prior_scope = screen.tree_scope
        prior_selected_scope = screen.selected_scope
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        prior_count = screen._items_snapshot_count
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        inspector = screen.query_one("#watchlists-entity-inspector", InspectorPane)
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        open_item = prior_rows[0]
        screen._selected_content_item = open_item
        screen._selected_content_page_key = prior_snapshot.query.context_key
        pane.selected_item = open_item
        content.item = open_item
        content.position = "1 of 17"
        await pilot.pause()
        prior_inspector_scope = inspector.scope
        prior_inspector_labels = list(inspector.breadcrumb_labels)
        prior_page_number = pane.page_number
        prior_has_next = pane.has_next
        prior_content_position = content.position
        screen._items_status_filter = "all"
        pane.status_filter = "all"
        candidate_source_id = screen._watchlist_bundle_service()._db.add_subscription(
            name="Candidate [A]",
            type="rss",
            source="https://failed-candidate.example/feed",
        )
        await screen._load_tree_data().wait()
        screen._tree_all_source_rows = [
            {"id": candidate_source_id, "name": "Candidate [A]"}
        ]
        tree = screen.query_one("#wl-tree", WatchlistTree)
        await _wait_until(
            pilot,
            lambda: (
                "1 source" in _static_text(screen.query_one("#wc-watchlists-summary"))
            ),
        )
        prior_heading = _static_text(screen.query_one("#wc-watchlists-summary"))
        screen.app_instance.notify = Mock()
        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = RuntimeError("offline")

        screen.post_message(
            TreeScopeChanged(
                TreeScope(
                    kind="source",
                    source_id=candidate_source_id,
                    parent_context="unread",
                )
            )
        )
        await _wait_until(
            pilot, lambda: controller.list_reader_items_page.await_count == 1
        )
        await _wait_until(pilot, lambda: not screen._items_page_loading)

        assert screen.tree_scope == prior_scope
        assert screen.selected_scope == prior_selected_scope
        assert tree.active_scope == prior_scope
        assert screen._items_status_filter == "all"
        assert pane.status_filter == "all"
        assert pane.status_filter_disabled_reason is None
        assert _static_text(screen.query_one("#wc-watchlists-summary")) == prior_heading
        assert inspector.scope == prior_inspector_scope
        assert list(inspector.breadcrumb_labels) == prior_inspector_labels
        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert pane.items is prior_rows
        assert screen._items_snapshot_count == prior_count == 17
        assert pane.page_number == prior_page_number == 1
        assert pane.has_next == prior_has_next is True
        assert pane.page_loading is False
        assert screen._selected_content_item is open_item
        assert pane.selected_item is open_item
        assert content.item is open_item
        assert content.position == prior_content_position
        screen.app_instance.notify.assert_called_once_with(
            "Couldn't open Candidate [A] under All Unread; still showing All Sources.",
            severity="error",
            markup=False,
        )


@pytest.mark.asyncio
async def test_pending_scope_presentation_failure_does_not_commit(monkeypatch):
    controller = AsyncMock()
    controller.list_reader_items_page.side_effect = [
        _page([4], high_water=4, snapshot_count=1),
        _page([9], high_water=9, snapshot_count=1),
    ]

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        prior_snapshot = screen._items_snapshot
        prior_rows = screen._loaded_items
        screen._tree_watchlists = [{"id": 7, "name": "Candidate [A]"}]
        screen.app_instance.notify = Mock()
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        original_apply = pane.apply_page_items

        async def fail_candidate(items, *, focus_first=False):
            await original_apply(items, focus_first=focus_first)
            if items and items[0]["item_id"] == 9:
                raise RuntimeError("paint failed")

        monkeypatch.setattr(pane, "apply_page_items", fail_candidate)
        screen.post_message(
            BreadcrumbScopeSelected(TreeScope(kind="watchlist", watchlist_id=7))
        )
        await _wait_until(
            pilot, lambda: controller.list_reader_items_page.await_count == 2
        )
        await _wait_until(pilot, lambda: not screen._items_page_loading)

        assert screen.tree_scope == TreeScope(kind="all")
        assert screen._items_snapshot is prior_snapshot
        assert screen._loaded_items is prior_rows
        assert pane.items is prior_rows
        screen.app_instance.notify.assert_called_once_with(
            "Couldn't open Candidate [A]; still showing All Sources.",
            severity="error",
            markup=False,
        )


@pytest.mark.asyncio
async def test_non_scope_replacement_supersedes_orphaned_pending_scope():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, _pilot):
        orphaned = TreeScope(kind="watchlist", watchlist_id=7)
        screen._pending_tree_scope = orphaned

        screen._supersede_items_query_intent()

        assert screen._pending_tree_scope is None


@pytest.mark.asyncio
async def test_management_scope_invalidates_reader_without_hidden_item_io():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        open_item = screen._loaded_items[0]
        screen._selected_content_item = open_item
        screen._selected_content_page_key = ("page", 1)
        screen._items_pending_arrivals = 3
        content = screen.query_one("#watchlists-content-pane", ContentPane)
        content.item = open_item
        pane = screen.query_one("#watchlists-items-pane", ArticleListPane)
        pane.selected_item = open_item
        pane.show_new_items_pill(3)

        screen.__dict__["_reactive_active_section"] = "sources"
        controller.list_reader_items_page.reset_mock()
        candidate = TreeScope(
            kind="source",
            source_id=9,
            parent_context="unassigned",
        )
        screen._request_tree_scope(candidate)

        assert controller.list_reader_items_page.await_count == 0
        assert screen.tree_scope == candidate
        assert screen._items_snapshot is None
        assert screen._loaded_items == []
        assert screen._selected_content_item is None
        assert screen._selected_content_page_key is None
        assert screen._items_snapshot_count == 0
        assert screen._items_pending_arrivals == 0
        assert content.item is None


@pytest.mark.asyncio
async def test_pending_scope_only_newest_request_can_publish():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [4], high_water=4, snapshot_count=1
    )

    async with _open_screen(controller) as (screen, pilot):
        assert await screen._replace_items_snapshot(reason="initial") is True
        calls: list[str] = []
        returned: list[str] = []
        releases = {
            parent: asyncio.Event() for parent in ("all", "unassigned", "unread")
        }
        item_ids = {"all": 7, "unassigned": 8, "unread": 9}

        async def replacement(**kwargs):
            parent = (
                "unread"
                if kwargs.get("status") == "new"
                else "unassigned"
                if kwargs.get("unassigned_only")
                else "all"
            )
            calls.append(parent)
            while not releases[parent].is_set():
                try:
                    await releases[parent].wait()
                except asyncio.CancelledError:
                    continue
            returned.append(parent)
            item_id = item_ids[parent]
            return _page(
                [item_id],
                high_water=item_id,
                snapshot_count=item_id,
            )

        controller.list_reader_items_page.reset_mock()
        controller.list_reader_items_page.side_effect = replacement
        for parent in ("all", "unassigned", "unread"):
            screen.post_message(
                TreeScopeChanged(
                    TreeScope(kind="source", source_id=9, parent_context=parent)
                )
            )
            await _wait_until(pilot, lambda parent=parent: parent in calls)

        assert screen._pending_tree_scope == TreeScope(
            kind="source", source_id=9, parent_context="unread"
        )
        releases["unread"].set()
        await _wait_until(pilot, lambda: screen.tree_scope.parent_context == "unread")
        assert returned == ["unread"]
        assert screen._pending_tree_scope is None
        assert screen.tree_scope == TreeScope(
            kind="source", source_id=9, parent_context="unread"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [9]
        assert screen._items_snapshot_count == 9

        releases["unassigned"].set()
        releases["all"].set()
        await _wait_until(
            pilot,
            lambda: set(returned) == {"all", "unassigned", "unread"},
        )
        await pilot.pause(0.1)

        assert screen._pending_tree_scope is None
        assert screen.tree_scope == TreeScope(
            kind="source", source_id=9, parent_context="unread"
        )
        assert [row["item_id"] for row in screen._loaded_items] == [9]
        assert screen._items_snapshot_count == 9


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_filter, open_status, listed, stays_open",
    [
        ("arrivals", "reviewed", True, True),
        ("arrivals", "reviewed", False, True),
        ("arrivals", "ignored", False, False),
        ("arrivals", "error", False, False),
        ("arrivals-old", "reviewed", False, False),
        ("arrivals-same-second", "reviewed", False, True),
        ("arrivals-undated", "reviewed", False, False),
        ("dismissed", "ignored", True, True),
        ("dismissed", "ignored", False, True),
        ("dismissed", "reviewed", False, False),
        ("all", "ignored", False, False),
        ("unread", "reviewed", False, True),
    ],
)
async def test_a_filter_change_closes_only_an_article_the_new_list_should_not_hold(
    status_filter, open_status, listed, stays_open
):
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [2, 1], high_water=2, snapshot_count=2
    )
    status_filter, _, case = status_filter.partition("-")
    async with _open_screen(controller) as (screen, _pilot):
        assert await screen._replace_items_snapshot(reason="initial")
        # Received on 13 August. Unlisted here also covers "on a later page".
        screen._arrival_floor = {
            "old": "2026-08-14T00:00:00+00:00",
            "same-second": "2026-08-13T12:02:00.500000+00:00",
        }.get(case, "2026-08-13T00:00:00+00:00")
        opened = next(row for row in screen._loaded_items if row["item_id"] == 2)
        opened["status"] = open_status
        if case == "undated":
            opened["created_at"] = None
        screen._selected_content_item = opened
        controller.list_reader_items_page.return_value = _page(
            [2, 1] if listed else [1], high_water=2, snapshot_count=2
        )
        screen._items_status_filter = status_filter
        screen._selected_content_page_key = screen._items_page_key(
            scope=screen.tree_scope,
            status="new" if status_filter == "unread" else status_filter,
            search="",
        )
        assert await screen._replace_items_snapshot(reason="filter")
        assert bool(screen._selected_content_item) is stays_open


@pytest.mark.asyncio
async def test_arrival_date_commits_only_valid_submitted_receipt_boundaries():
    controller = AsyncMock()
    controller.list_reader_items_page.return_value = _page(
        [1], high_water=1, snapshot_count=1
    )
    async with _open_screen(controller) as (screen, pilot):
        screen.query_one("#items-status-select").value = "arrivals"
        await _wait_until(
            pilot,
            lambda: (
                screen._items_status_filter == "arrivals"
                and not screen._items_page_loading
            ),
        )
        field = screen.query_one("#items-arrived-since")
        field.focus()
        field.value = "2025-02-30"
        await pilot.press("enter")
        assert screen._arrival_floor is None
        field.value = "2025-02-28"
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: screen._arrival_floor and not screen._items_page_loading
        )
        assert (
            screen._items_snapshot.query.as_kwargs()["arrived_since"]
            == "2025-02-28T00:00:00+00:00"
        )
        assert "2025-02-28" in str(screen.query_one("#items-arrival-label").renderable)
        # A second Enter repeats the applied date. Only a cleared field resets it.
        assert field.value == "2025-02-28"
        reloads = controller.list_reader_items_page.await_count
        field.focus()
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                controller.list_reader_items_page.await_count > reloads
                and not screen._items_page_loading
            ),
        )
        assert screen._arrival_floor == "2025-02-28T00:00:00+00:00"
        # A failed load keeps the old rows and label, and the date for a retry.
        page = controller.list_reader_items_page.return_value
        controller.list_reader_items_page.side_effect = RuntimeError("locked")
        field.value = "2025-01-15"
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                screen._arrival_floor == "2025-01-15T00:00:00+00:00"
                and not screen._items_page_loading
            ),
        )
        assert field.value == "2025-01-15" and screen._loaded_items
        assert "2025-02-28" in str(screen.query_one("#items-arrival-label").renderable)
        controller.list_reader_items_page.side_effect = None
        controller.list_reader_items_page.return_value = page
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: (
                "2025-01-15" in str(screen.query_one("#items-arrival-label").renderable)
            ),
        )
        field.value = ""
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: screen._arrival_floor is None and not screen._items_page_loading,
        )
        assert (
            screen._items_snapshot.query.as_kwargs()["arrived_since"]
            != "2025-02-28T00:00:00+00:00"
        )
