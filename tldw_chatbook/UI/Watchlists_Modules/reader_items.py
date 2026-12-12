"""Watchlists Read helpers kept outside `WatchlistsCollectionsScreen`.

Moved verbatim from `UI/Screens/watchlists_collections_screen.py`, which is
over its module size budget, so the branch that moved them adds no net lines
to it: the Reader's query normalisation, the page-row detachment its
surfaces share, and the item-status write intent. The names are unchanged;
the screen imports them back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .reader_item_snapshot import ReaderItemSnapshot


def _normalize_items_status_filter(value: Any) -> str:
    """Map any stored items-filter value onto the reader's Unread/All pair.

    TASK-3072. `ArticleListPane`'s Select only offers `unread`/`all`, but the
    screen mirrors the filter across workbench rebuilds and the pre-reader
    `ItemsPane` used per-status values (`new`, `reviewed`, `ignored`, ...).
    Seeding one of those into the two-option Select would raise, so every
    read of the mirrored value goes through here: legacy `new` is exactly
    the reader's `unread`; everything else falls back to `all`.
    """
    text = str(value or "").strip().lower()
    return "unread" if text in {"unread", "new"} else "all"


def _normalize_items_search(value: str) -> str:
    """The search term as both Reader search modes see it (TASK-45982).

    FTS5's default tokenizer folds case but not `ß` to `ss`, and the LIKE
    fallback folds ASCII case only, so this folds edge whitespace and ASCII
    case and nothing else. Some other edits match the same rows too (the
    backend splits the term on whitespace and ANDs the words, so inner
    whitespace runs and word order do not matter); they still count as a
    new query and cost one re-fetch, never a wrong result.
    """
    return "".join(c.lower() if c.isascii() else c for c in value.strip())


@dataclass(frozen=True)
class _ItemStatusIntent:
    """One desired item-status write, captured at the moment it is dispatched.

    TASK-1541 (Qodo redesign). `_dispatch_item_status` stores exactly one of
    these per item id in `WatchlistsCollectionsScreen._item_status_desired`
    -- a second dispatch for the same item before the first has been popped
    OVERWRITES this dict entry rather than queuing a second one, which is
    the whole of the "coalescing" scheme: at most one write is ever queued
    per item, and the drainer (`_drain_item_status`) always acts on
    whichever intent is current when it next looks.

    Fields mirror exactly what `_update_item_status`'s four callers used to
    pass directly (Ingest, Ignore, the unread toggle, mark-read-on-open) --
    nothing new was invented, the dispatch-time context just now has to
    travel through a dict entry instead of a function call.

    Attributes:
        status: The target `subscription_items.status` value.
        notify_toast: Whether a successful (or refused/failed) write should
            surface a toast. `False` only for the silent mark-read-on-open
            path, matching `_update_item_status`'s previous default.
        refresh: Whether a successful write should reload `ItemsPane.items`
            and refresh the overview counts via `_refresh_overview_data()`.
            `False` only for mark-read-on-open, which patches `patch_item`
            in place instead -- see `_mark_item_read_on_open`'s docstring
            for why a recompose on every item SELECTION was a CRITICAL
            regression. (TASK-2200 removed the screen-level recompose that
            made it one; `refresh=False` is kept because reloading every
            item and re-querying the overview on every arrow key is still
            work nobody asked for.)
        patch_item: The live dict object (already held by `ItemsPane.items`/
            `_selected_content_item`/`ContentPane.item`) to mutate in place
            on a successful write, or `None` when the caller relies on
            `refresh` instead. Passed by exactly two callers in the whole
            app, `_mark_item_read_on_open` and `action_toggle_read_selected`
            -- see `handle_unread_toggle_requested`'s docstring for why
            that matters (guards must not read the dispatched item dict,
            since the non-patching callers leave it stale).
        gate: Whether the drainer must re-ask the backend
            (`_blocking_status_for`) immediately before writing and refuse
            if the item already holds a terminal status
            (`_NON_READ_STATE_STATUSES`). `True` for the unread toggle and
            mark-read-on-open, which can otherwise clobber an Ingest/Ignore
            that neither of those two dispatch paths would ever see coming
            (Ingest/Ignore pass no `patch_item=`, so nothing patches the
            cache those two read from). `False` for Ingest/Ignore
            themselves -- there is nothing to protect an ingest/ignore FROM.
    """

    status: str
    notify_toast: bool = True
    refresh: bool = True
    patch_item: dict[str, Any] | None = None
    gate: bool = False


def _published_page_rows(page: tuple[Mapping[str, Any], ...]) -> list[dict[str, Any]]:
    """Detach one cached page into the mutable dicts the reader shares.

    Snapshot rows are frozen mappings shared structurally across page
    turns (task 13), but the reader surfaces -- `ItemsPane.items`,
    `_loaded_items`, `_selected_content_item`, `ContentPane.item` --
    all deliberately share ONE mutable dict per row so the in-place
    patches (TASK-15464 content backfill, `_mark_item_read_on_open`,
    `_patch_item_queued_flag`) reach every surface at once. This is the
    single boundary where a cached page enters that world: O(page)
    shallow copies per page VIEW, never per page TURN.
    """
    return [dict(row) for row in page]


def _snapshot_answers_search(snapshot: ReaderItemSnapshot, typed_search: str) -> bool:
    """Whether a snapshot's rows are backend results for the typed term.

    TASK-45982: a failed search reload leaves the old query's snapshot
    committed under the new term. Paging it must not give that term
    authority over rows its search never matched.
    """
    searched = str(snapshot.query.as_kwargs().get("search") or "")
    return _normalize_items_search(searched) == _normalize_items_search(typed_search)
