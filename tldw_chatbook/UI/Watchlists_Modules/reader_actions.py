"""Reader verbs for the Watchlists screen (ADR-402).

Scoped mark-read and its undo, moving on to the next unread article, restoring
an ignored one, the arrival-date filter and the compact one-pane layout. The
screen keeps the message handlers and the state; it imports this module on use,
so the screen pre-importer does not pay for it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from textual.css.query import NoMatches
from textual.widgets import Input

from ...Utils.timestamps import as_utc
from .article_list import ArticleListPane
from .content_pane import ContentPane
from .reader_item_snapshot import ReaderItemQuery, ReaderItemSnapshot
from .region_layout import (
    CENTRE_COMFORT_WIDTH,
    PANE_GRIP_WIDTH,
    PANE_MINIMUM_WIDTHS,
    READ_SIDE_PANE_ORDER,
    Region,
    RegionLayout,
)
from .screen_diagnostics import LOCAL_ERRORS, logger
from .table_selection import row_with_id

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen


def _items_pane(screen: WatchlistsCollectionsScreen) -> ArticleListPane | None:
    try:
        return screen.query_one("#watchlists-items-pane", ArticleListPane)
    except NoMatches:
        return None


# --- Compact layout ------------------------------------------------------


def focus_reader_entry(screen: WatchlistsCollectionsScreen) -> None:
    """Start on the first article, unless the user has already moved focus."""
    focused = getattr(screen.focused, "id", None)
    if screen.active_section == "items" and focused in (None, "nav-home"):
        for pane in screen.query(ArticleListPane):
            pane.focus_first_row_without_selecting()


def compact_layout(
    screen: WatchlistsCollectionsScreen,
    responsive: RegionLayout,
    *,
    width: int,
    read_mode: bool,
) -> RegionLayout:
    """Choose one pane at a time when the list and the reader do not both fit.

    Both stay mounted (ADR-402) and CSS shows one, so Back never rebuilds the
    list's cursor, scroll offset or search field.
    """
    minimum = (
        CENTRE_COMFORT_WIDTH
        + len(READ_SIDE_PANE_ORDER) * PANE_GRIP_WIDTH
        + PANE_MINIMUM_WIDTHS[Region.ITEMS]
    )
    single = (
        read_mode
        and screen.runtime_backend == "local"
        and (
            width < minimum
            or (
                # A lease means the user opened a rail; the list yields to it.
                screen._responsive_priority_lease is None
                and responsive.is_collapsed(Region.ITEMS)
                and not screen.region_layout.is_collapsed(Region.ITEMS)
            )
        )
    )
    screen.set_class(single, "wl-single")
    if single:
        screen._article_focus_active = False
    else:
        screen._compact_target = Region.ITEMS
    target = screen._compact_target
    for region in Region:
        screen.set_class(single and target == region, f"wl-show-{region.value}")
    if not single:
        return responsive
    return RegionLayout(
        collapsed=frozenset({Region.LEFT_RAIL, Region.RIGHT_RAIL} - {target})
    )


def compact_show(screen: WatchlistsCollectionsScreen, target: Region) -> None:
    """Give the one compact pane to ``target`` and move focus into it."""
    if not screen.has_class("wl-single"):
        return
    screen._compact_target = target
    screen._recompute_effective_layout(cause="explicit")
    screen.call_after_refresh(focus_compact_target, screen)


def focus_compact_target(screen: WatchlistsCollectionsScreen) -> None:
    """Focus the first usable control of the compact pane on show."""
    if not screen.has_class("wl-single") or screen.active_section != "items":
        return
    selector = {
        Region.ITEMS: "#items-table",
        Region.CONTENT: "#content-body-scroll",
        Region.LEFT_RAIL: "#wl-tree Button",
        Region.RIGHT_RAIL: "#watchlists-inspector-pane Button",
    }[screen._compact_target]
    for node in screen.query(selector):
        if node.can_focus and not node.disabled and node.display:
            node.focus()
            return


def toggle_compact_article(screen: WatchlistsCollectionsScreen) -> None:
    """Article Focus on a narrow terminal: swap the list and the open article."""
    if screen._compact_target != Region.ITEMS:
        screen.action_reader_back()
    elif screen._selected_content_item is not None:
        compact_show(screen, Region.CONTENT)
    else:
        screen.notify("Open an article first.")


# --- List state ----------------------------------------------------------


def sources_unchecked(screen: WatchlistsCollectionsScreen) -> bool:
    """Whether every source is known and none has ever been checked."""
    rows = screen._tree_all_source_rows
    return (
        bool(rows)
        and screen.tree_scope.kind == "all"
        and all(
            "last_checked" in row
            and not row.get("last_checked")
            and not row.get("last_successful_check")
            for row in rows
        )
    )


def seed_list_status(
    screen: WatchlistsCollectionsScreen, pane: ArticleListPane
) -> None:
    """Push the snapshot's unread count, arrival floor and last batch receipt."""
    snapshot = screen._items_snapshot
    pane.sources_unchecked = sources_unchecked(screen)
    pane.snapshot_unread = (
        snapshot.snapshot_unread
        if snapshot and snapshot.snapshot_count == screen._items_snapshot_count
        else None
    )
    floor = snapshot.query.as_kwargs().get("arrived_since") if snapshot else None
    pane.arrival_boundary = (
        str(floor)[:16].replace("T", " ") + " UTC" if floor else "last 30 days"
    )
    pane.arrival_date = (screen._arrival_floor or "")[:10]
    pane.batch_receipt = screen._reader_batch_receipt


def forget_missing_article(screen: WatchlistsCollectionsScreen) -> None:
    """Close an open article that has left the list it was opened from.

    It must not leave stale actions enabled, or silently mark its neighbour
    read.
    """
    screen._items_view_scroll_y = 0
    opened = screen._selected_content_item or {}
    if str(opened.get("id")) != screen._items_view_anchor_id:
        return
    if listed_row(screen, opened) is not None:
        return
    close_article(screen, keep=screen._loaded_items)
    screen._notify_watchlists(
        "Previous article no longer in this list. Choose another article or change the filter."
    )
    if screen.has_class("wl-show-content"):
        screen.action_reader_back()


def close_article(
    screen: WatchlistsCollectionsScreen, *, keep: Iterable[Mapping[str, Any]] = ()
) -> None:
    """Clear the list's selection and the reader, except an article in `keep`.

    The two can differ: the selection moves on a press, and the reader follows
    once the body has loaded.
    """
    kept = {row.get("id") for row in keep}
    for pane in screen.query("#watchlists-items-pane").results(ArticleListPane):
        if (pane.selected_item or {}).get("id") not in kept:
            pane.selected_item = None
    if (screen._selected_content_item or {}).get("id") in kept:
        return
    screen._selected_content_item = None
    screen._selected_content_page_key = None
    for content in screen.query("#watchlists-content-pane").results(ContentPane):
        content.item = None
        content.position = ""


def listed_row(
    screen: WatchlistsCollectionsScreen, item: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The current page's own row for `item`, whichever load built that page."""
    if not item:
        return None
    return row_with_id(screen._loaded_items, str(item.get("id")))


def retire_unlisted_open(screen: WatchlistsCollectionsScreen) -> None:
    """Drop an open still loading when a committed page lacks its article.

    For good: going back to a list that has it must not revive the open.
    """
    opening = screen._item_opening
    if opening and listed_row(screen, {"id": opening[0]}) is None:
        screen._item_detail_generation += 1


def row_to_publish(
    screen: WatchlistsCollectionsScreen, item: dict[str, Any]
) -> dict[str, Any]:
    """The pressed row itself, or its replacement once a reload rebuilt the page."""
    opening = screen._item_opening
    if opening is None or opening[2] is screen._items_snapshot:
        return item
    return listed_row(screen, item) or item


def closes_open_article(
    screen: WatchlistsCollectionsScreen,
    rows: list[dict[str, Any]],
    query: ReaderItemQuery,
) -> bool:
    """Whether a filter change should close the open article.

    An article the new list holds stays open, even when it sorts past the first
    page in `rows`. One it lacks is not pinned into Ignored or Arrivals, and an
    ignored one is not carried back to normal Read. A search term is not
    checked: searching never closes the open article in any view.
    """
    item = screen._selected_content_item
    if not item or any(row.get("id") == item.get("id") for row in rows):
        return False
    view = screen._effective_items_status_filter()
    ignored = item.get("status") == "ignored"
    if view == "dismissed" or ignored:
        return not (view == "dismissed" and ignored)
    if view != "arrivals":
        return False
    arrived = as_utc(item.get("created_at"))
    floor = as_utc(query.as_kwargs().get("arrived_since"))
    if arrived is None or floor is None or item.get("status") == "error":
        return True
    # The query compares whole seconds.
    return arrived.replace(microsecond=0) < floor.replace(microsecond=0)


def set_arrival_floor(
    screen: WatchlistsCollectionsScreen, event: Input.Submitted
) -> None:
    """Apply an explicit UTC receipt date, or the 30-day default when blank."""
    if (
        screen.active_section != "items"
        or screen.runtime_backend != "local"
        or screen._effective_items_status_filter() != "arrivals"
    ):
        return
    value = event.value.strip()
    floor = None
    if value:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if parsed.date().isoformat() != value or parsed > datetime.now(
                timezone.utc
            ):
                raise ValueError
            floor = parsed.isoformat()
        except ValueError:
            screen.notify(
                "Use YYYY-MM-DD in UTC, today or earlier. Results unchanged.",
                severity="warning",
            )
            return
    # A failed load keeps the old rows under their old label. The requested date
    # stays in the field and the query, so Enter or Refresh retries it.
    screen._arrival_floor = floor
    screen._supersede_items_query_intent()
    screen.run_worker(
        screen._replace_items_snapshot(reason="filter"),
        exclusive=True,
        group="wc_items",
    )


# --- Next unread ---------------------------------------------------------


def next_unread(screen: WatchlistsCollectionsScreen) -> None:
    """Open the next unread item after the current one, else say where to look.

    Walks the same displayed sequence `j`/`k` use, and hands the choice to
    `select_and_reveal` for the same reason (selection, cursor, scroll and
    reader stay in step).
    """
    pane = _items_pane(screen)
    if screen.active_section != "items" or pane is None:
        return
    items = pane.displayed_items()
    if not items:
        return
    # Navigation follows the latest intent while its body is still loading.
    current = pane.selected_item or screen._selected_content_item
    current_id = current.get("id") if current else None
    start = -1
    if current_id is not None:
        for position, candidate in enumerate(items):
            if candidate.get("id") == current_id:
                start = position
                break
    if _open_first_unread(pane, items[start + 1 :]):
        return
    if screen._items_has_next and not screen._items_page_loading:
        screen._notify_watchlists("End of this page. Checking the next page.")
        screen.run_worker(_next_unread_page(screen), exclusive=True, group="wc_items")
    elif start > 0 and any(row.get("status") == "new" for row in items[:start]):
        screen._notify_watchlists("Unread articles above. Use k to move back.")
    elif (
        screen._items_page_index > 0
        or screen._items_page_loading
        or screen._items_snapshot is None
        or screen._items_snapshot.snapshot_count > len(items)
    ):
        screen._notify_watchlists("End of this page. Check previous pages for unread.")
    elif screen._items_pending_arrivals:
        screen._notify_watchlists("New arrivals available. Refresh to read them.")
    else:
        screen._notify_watchlists("No more unread in these results.")


def _open_first_unread(pane: ArticleListPane, rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        if str(row.get("status") or "").strip().lower() == "new":
            pane.select_and_reveal(row)
            return True
    return False


async def _next_unread_page(screen: WatchlistsCollectionsScreen) -> None:
    """Advance by one page at a time without changing source scope."""
    if not await screen._load_next_items_page() or screen.active_section != "items":
        return
    pane = _items_pane(screen)
    if pane is None or _open_first_unread(pane, pane.displayed_items()):
        return
    screen._notify_watchlists(
        "No unread here. Space checks the next page."
        if screen._items_has_next
        else "End of this page. Check previous pages for unread."
    )


# --- Restore an ignored article ------------------------------------------


def restore_ignored(screen: WatchlistsCollectionsScreen) -> None:
    """Restore only an explicitly opened, currently ignored article."""
    item = screen._selected_content_item
    if (
        screen.runtime_backend != "local"
        or screen.active_section != "items"
        or screen._effective_items_status_filter() != "dismissed"
        or not item
        or item.get("status") != "ignored"
        or not item.get("id")
    ):
        screen._notify_watchlists("Open an ignored article first.")
        return
    screen.run_worker(
        _restore_ignored(screen, item["id"]),
        group=f"wl-restore-ignored-{item['id']}",
        exclusive=True,
    )


async def _restore_ignored(screen: WatchlistsCollectionsScreen, item_id: Any) -> None:
    try:
        restored = await screen._controller.restore_ignored_item(
            runtime_backend="local", item_id=item_id
        )
    except LOCAL_ERRORS:
        logger.opt(exception=True).warning("Restoring an ignored item failed.")
        screen._notify_watchlists("Restore failed. Try again.", severity="error")
        return
    screen._notify_watchlists(
        "Restored to Unread." if restored else "Article changed. Nothing restored."
    )
    if screen.runtime_backend != "local":
        return
    screen._request_tree_counts_refresh()
    if (
        screen.active_section == "items"
        and screen._effective_items_status_filter() == "dismissed"
        and (screen._selected_content_item or {}).get("id") == item_id
        and not screen._items_page_loading
    ):
        await screen._replace_items_snapshot(
            reason="refresh", clear_reader_on_commit=True
        )


# --- Scoped mark-read and undo -------------------------------------------


def batch_feedback(screen: WatchlistsCollectionsScreen, message: str) -> None:
    """Keep the last bulk-read outcome on the list until it is superseded."""
    screen._reader_batch_receipt = message
    for pane in screen.query("#watchlists-items-pane").results(ArticleListPane):
        pane.batch_receipt = message


def mark_matching_read(screen: WatchlistsCollectionsScreen) -> None:
    """Mark only unread matches in the committed Reader snapshot."""
    if screen._reader_batch_state:
        screen._notify_watchlists("Read update in progress. Wait for its result.")
        return
    snapshot = screen._items_snapshot
    if (
        snapshot is None
        or screen._items_page_loading
        or screen._items_pending_query_key is not None
        or snapshot.query.context_key != screen._reader_item_query().context_key
    ):
        screen._notify_watchlists(
            "Results not ready. Wait or refresh before marking read."
        )
        return
    screen._reader_batch_state = "mark"
    screen._reader_undo_requested = False
    batch_feedback(screen, "Marking matching unread · u to undo")
    screen.run_worker(
        mark_read_worker(screen, snapshot), exclusive=True, group="wl-mark-all-read"
    )


async def mark_read_worker(
    screen: WatchlistsCollectionsScreen, snapshot: ReaderItemSnapshot
) -> None:
    """Apply a frozen scope, then honor an undo requested during the write."""
    try:
        query = snapshot.query.as_kwargs()
        status = query.pop("status", None)
        statuses = query.pop("statuses", None)
        if (
            not snapshot.snapshot_count
            or status not in {None, "new"}
            or (statuses is not None and "new" not in statuses)
        ):
            batch_feedback(screen, "No matching unread articles.")
            return
        try:
            ids = await screen._controller.mark_all_read(
                runtime_backend="local",
                snapshot_max_item_id=snapshot.watermark,
                **query,
            )
        except LOCAL_ERRORS:
            logger.opt(exception=True).warning("Marking matching items read failed.")
            batch_feedback(screen, "Mark read failed. Refresh before retry.")
            screen._notify_watchlists(screen._reader_batch_receipt, severity="error")
            return
        if not ids:
            batch_feedback(screen, "No matching unread articles.")
            return
        screen._last_mark_all_read_batch = [int(i) for i in ids]
        batch_feedback(screen, f"Marked {len(ids)} matching read · u to undo")
        if not screen._reader_undo_requested:
            await _refresh_after_batch(screen, ids, "reviewed")
        if screen._reader_undo_requested:
            screen._reader_batch_state = "undo"
            await _undo_worker(screen)
        else:
            screen._notify_watchlists(screen._reader_batch_receipt)
    finally:
        screen._reader_batch_state = None
        screen._reader_undo_requested = False


def undo_mark_read(screen: WatchlistsCollectionsScreen) -> None:
    """Bind an early undo to the write in flight, never to an older batch."""
    if screen._reader_batch_state == "mark":
        screen._reader_undo_requested = True
        batch_feedback(screen, "Undo queued for this read update.")
        return
    if screen._reader_batch_state == "undo":
        return
    if not screen._last_mark_all_read_batch:
        screen._notify_watchlists("Nothing to undo.")
        return
    screen._reader_batch_state = "undo"
    screen.run_worker(_undo_worker(screen), exclusive=True, group="wl-mark-all-read")


async def _undo_worker(screen: WatchlistsCollectionsScreen) -> None:
    """Put the batch back to unread, except rows the user has since moved on.

    `restore_items_new`'s `status = 'reviewed'` guard leaves ingested and
    ignored rows alone; the receipt counts them as skipped.
    """
    batch = list(screen._last_mark_all_read_batch)
    try:
        try:
            restored = await screen._controller.restore_items_new(
                runtime_backend="local", item_ids=batch
            )
        except LOCAL_ERRORS:
            # The batch is the user's ONLY undo handle: a transient DB
            # failure must not consume it. Keep it so `u` can be retried
            # (Qodo review, PR #1383).
            logger.opt(exception=True).warning(
                "Undo mark-all-read failed; batch kept for retry."
            )
            batch_feedback(screen, "Undo failed — press u to retry.")
            screen._notify_watchlists(screen._reader_batch_receipt, severity="error")
            return
        screen._last_mark_all_read_batch = []
        skipped = len(batch) - len(restored)
        batch_feedback(screen, f"Restored {len(restored)} unread · {skipped} skipped")
        screen._notify_watchlists(screen._reader_batch_receipt)
        await _refresh_after_batch(screen, restored, "new")
    finally:
        screen._reader_batch_state = None


async def _refresh_after_batch(
    screen: WatchlistsCollectionsScreen, ids: list[int], status: str
) -> None:
    """Patch cached rows in one pass, then recover fresh counts and pages."""
    if screen.runtime_backend != "local":
        return
    screen._request_tree_counts_refresh()
    if screen.active_section != "items":
        return
    batch = {str(item_id) for item_id in ids}
    previous = "new" if status == "reviewed" else "reviewed"

    def includes(item: Mapping[str, Any]) -> bool:
        return (
            item.get("status") == previous
            and str(item.get("item_id") or item.get("id")) in batch
        )

    committed = screen._items_snapshot
    if committed is not None:
        committed.patch_cached_rows(includes, {"status": status})
    for item in [
        *screen._loaded_items,
        screen._selected_content_item,
        screen.selected_entity,
    ]:
        if isinstance(item, dict) and includes(item):
            item["status"] = status
    _repaint_status_cells(screen)
    # A load already in flight may have read its rows before this write landed.
    # ponytail: bounded poll; hook the snapshot commit if 10 s proves too short.
    for _ in range(100):
        if not (
            screen._items_page_loading or screen._items_pending_query_key is not None
        ):
            break
        if status == "reviewed" and screen._reader_undo_requested:
            return
        await asyncio.sleep(0.1)
    else:
        return
    if screen.runtime_backend != "local" or screen.active_section != "items":
        return
    refreshed = await screen._replace_items_snapshot(reason="refresh")
    if not refreshed and committed is not None and screen._items_snapshot is committed:
        closed = committed.close_to_cached_pages()
        screen._items_snapshot = closed
        screen._items_snapshot_count = closed.snapshot_count
        screen._items_has_next = closed.has_next(screen._items_page_index)
        screen._push_items_pager_state()


def _repaint_status_cells(screen: WatchlistsCollectionsScreen) -> None:
    """Repaint the Status column from the cached item dicts, in place.

    Bulk verbs patch `_loaded_items` without a recompose for the same reason
    mark-read-on-open does (a recompose destroys the live table). Rows not
    currently rendered are skipped inside `update_item_status_cell`.
    """
    pane = _items_pane(screen)
    for item in pane.displayed_items() if pane is not None else ():
        if item.get("id") is not None and item.get("status") is not None:
            pane.update_item_status_cell(item["id"], str(item["status"]))
