"""Explicit monitoring changes affect one local feed, including shared feeds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...Subscriptions.db_offload import run_db_off_loop
from ...Widgets.confirmation_dialog import ConfirmationDialog

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen


async def review_feed_checks(
    screen: WatchlistsCollectionsScreen, source: dict[str, Any]
) -> None:
    """Name all affected Watchlists, then recheck consent at the write."""
    service = screen._local_watchlists_service()
    lists = screen._watchlist_bundle_service()
    if (
        source.get("backend") != "local"
        or source.get("entity_kind") != "subscription"
        or service is None
        or lists is None
        or screen._tree_write_disabled_reason()
    ):
        return
    sid = int(source["source_id"])

    def current() -> bool:
        return (
            screen._dom_is_live
            and screen.app.screen is screen
            and screen.runtime_backend == "local"
            and service is screen._local_watchlists_service()
            and lists is screen._watchlist_bundle_service()
        )

    try:
        impact = await run_db_off_loop(lists.db, lists.feed_check_impact, sid)
        if not current() or impact.active != source.get("active"):
            return
        verb = "Pause" if impact.active else "Resume"
        affected = ", ".join(f"“{name}”" for _, name in impact.watchlists) or "None"
        accepted = await screen.app.push_screen_wait(
            ConfirmationDialog(
                title=f"{verb} feed checks?",
                message=f"{verb} automatic checks for “{impact.name}”?\nAffected Watchlists — {affected}.\n"
                "Saved items and briefing schedules stay in place. A check already running may finish.",
                confirm_label=verb,
            )
        )
        if not accepted or not current():
            return
        await service.update_source(
            sid, {"active": not impact.active}, reviewed_impact=impact
        )
    except ValueError:
        screen._notify_watchlists(
            "Feed or membership changed. Review the source again.", severity="warning"
        )
    else:
        state = "paused" if impact.active else "resumed"
        screen._notify_watchlists(
            f"Automatic checks {state} for {impact.name}. Briefing schedules unchanged.",
            markup=False,
        )
        loop = getattr(screen.app_instance, "scheduler_loop", None)
        if loop is not None:
            loop.request_reload()
    if current():
        screen._refresh_local_wc_snapshot()
        screen._refresh_overview_data()
        screen.run_worker(
            screen._load_sources_preserving_selection(),
            exclusive=True,
            group="wc_sources",
        )
