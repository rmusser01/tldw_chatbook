"""Local destination writes for the Watchlists single-source form."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any

from loguru import logger

from ...DB.Subscriptions_DB import SubscriptionError
from ...Subscriptions.db_offload import run_db_off_loop
from .sources_pane import CheckNowRequested, SourcesPane

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen


async def validate_destination(screen: WatchlistsCollectionsScreen, wid: int) -> bool:
    """Recheck a named destination before accepting and clearing a feed draft."""
    service = screen._watchlist_bundle_service()
    generation = screen._source_form_generation
    if service is None or screen._tree_write_disabled_reason():
        return False

    def exists() -> bool:
        with service.db.transaction() as conn:
            return (
                conn.execute("SELECT 1 FROM watchlists WHERE id = ?", (wid,)).fetchone()
                is not None
            )

    try:
        available = await run_db_off_loop(service.db, exists)
    except (sqlite3.Error, SubscriptionError):
        screen._notify_watchlists(
            "Could not verify the Watchlist. Try again.", severity="warning"
        )
        return False
    if (
        generation != screen._source_form_generation
        or screen._watchlist_bundle_service() is not service
        or not screen._dom_is_live
        or screen.runtime_backend != "local"
        or screen.active_section != "sources"
    ):
        return False
    if not available:
        screen._load_tree_data()
        screen._notify_watchlists(
            "Watchlist unavailable. Choose a destination before saving.",
            severity="warning",
        )
        return False
    return True


async def name_destination(
    screen: WatchlistsCollectionsScreen, generation: int
) -> None:
    """Create a separate, durable list and aim only the initiating draft at it."""
    service = screen._watchlist_bundle_service()
    if reason := screen._tree_write_disabled_reason():
        screen._notify_watchlists(reason, severity="warning")
        return
    if (
        generation != screen._source_form_generation
        or not screen._source_create_form_open
    ):
        return
    previous_choice = screen._source_create_draft_destination
    name = await screen._prompt_watchlist_name(
        dialog_title="New Watchlist for this feed", submit_label="Save Watchlist"
    )
    if name is None:
        return

    def current() -> bool:
        return (
            screen._source_form_generation == generation
            and screen._source_create_form_open
            and screen._source_create_draft_destination == previous_choice
            and screen._dom_is_live
            and screen.app.screen is screen
            and screen.active_section == "sources"
            and screen.runtime_backend == "local"
            and screen._watchlist_bundle_service() is service
        )

    if not current() or service is None:
        screen._notify_watchlists(
            "Destination changed. No Watchlist saved.", severity="warning"
        )
        return
    try:
        created = await run_db_off_loop(
            service.db,
            service.create_with_sources,
            name,
            description=None,
            tags=None,
            source_ids=(),
            if_exists="conflict",
        )
    except ValueError:
        screen._load_tree_data()
        screen._notify_watchlists(
            "That Watchlist already exists. Choose it or enter another name.",
            severity="warning",
        )
        return
    watchlist = created["watchlist"]
    await screen._load_tree_data().wait()
    pane = next(iter(screen.query(SourcesPane)), None)
    destination = int(watchlist["id"])
    if (
        current()
        and pane is not None
        and pane.show_create_form
        and any(int(row["id"]) == destination for row in pane.watchlist_choices)
    ):
        pane.select_new_destination(destination)
        message = f'Watchlist "{name}" saved. Press Create to save the feed.'
    else:
        message = (
            f'Watchlist "{name}" saved. Check the destination before saving your feed.'
        )
    screen._notify_watchlists(message, markup=False)


async def file_source(
    screen: WatchlistsCollectionsScreen,
    watchlist_id: int | None,
    source_id: int | None,
    *,
    runtime_backend: str,
) -> str:
    """Report the actual destination, including a failed membership write."""
    service = screen._watchlist_bundle_service()
    if (
        watchlist_id is None
        or source_id is None
        or service is None
        or screen._tree_write_disabled_reason(runtime_backend=runtime_backend)
    ):
        return "Unassigned"
    try:
        await run_db_off_loop(
            service.db, service.add_source, int(watchlist_id), int(source_id)
        )
    except (sqlite3.Error, SubscriptionError, KeyError, TypeError, ValueError):
        logger.opt(exception=True).warning(
            "Failed to add the new source to its watchlist."
        )
        return "Unassigned"
    return f'"{screen._watchlist_display_name(int(watchlist_id))}"'


def check_created(
    screen: WatchlistsCollectionsScreen,
    created: dict[str, Any],
    watchlist_id: int | None,
) -> None:
    """Start the first check that `Add and check` promised, or say it did not run."""
    if (
        screen.runtime_backend == "local"
        and created.get("active")
        and screen._local_source_row_id(created)
    ):
        screen.handle_check_now_requested(CheckNowRequested(created))
        guided = screen._guided_briefing() and (
            screen._briefing_watchlist_id() == watchlist_id
        )
        screen._notify_watchlists(
            "The briefing guide updates when the check finishes."
            if guided
            else "Open 3 Runs for progress, then 1 Read for articles."
        )
        return
    screen._notify_watchlists(
        "Saved without checking. Select an active local source to check now.",
        severity="warning",
    )
