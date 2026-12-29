"""Read-only projections for Watchlists investigation and briefing review."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...Subscriptions.db_offload import run_db_off_loop
from ...Subscriptions.html_text import strip_control_characters
from ...Utils.timestamps import utc_now_iso
from .runs_pane import RunsPane
from .screen_diagnostics import BACKEND_ERRORS, LOCAL_ERRORS, logger
from .snapshot_view_modal import SnapshotViewModal

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen


def _label(value: Any) -> str:
    return " ".join(strip_control_characters(str(value or "Untitled")).split())[:180]


def saved_briefing_inputs(db: Any, watchlist_id: int, briefing_id: int) -> str:
    """Compare what one written briefing selected with what it cited.

    `Preview inputs` covers the next briefing; this is the saved one's record.
    """
    row = db.get_briefing(briefing_id)
    if not row or row["watchlist_id"] != watchlist_id:
        return "This briefing is no longer available here."
    if row["status"] not in {"complete", "empty"}:
        return f"Briefing #{briefing_id} · no completed coverage."
    provenance = db.get_briefing_provenance_for_agent(briefing_id)
    selected = provenance["selected"]
    cited = sum(bool(item["cited"]) for item in selected)
    lines = [
        f"Briefing #{briefing_id} · {len(selected)} selected · {cited} cited"
        + (" (first 50 only)" if provenance["selected_has_more"] else ""),
        "This is what generation used then. The next briefing uses current "
        "membership and coverage.",
    ]
    for item in selected:
        state = "Cited" if item["cited"] else "Uncited"
        if item["featured"]:
            state += " · Featured"
        if item["live_item_id"] is None:
            state += " · original unavailable"
        lines.append(
            f"{state} · #{item['item_id']} · {_label(item['source_name'])} · {_label(item['item_title'])}"
        )
    return "\n".join(lines)


async def show_saved_inputs(screen: WatchlistsCollectionsScreen) -> None:
    """Open the selected briefing's inputs, unless the user has moved on."""
    db = screen._briefings_db()
    scope = screen._briefing_watchlist_id()
    briefing_id = (screen._selected_briefing or {}).get("id")
    if db is None or scope is None or briefing_id is None:
        return
    try:
        body = await run_db_off_loop(db, saved_briefing_inputs, db, scope, briefing_id)
    except LOCAL_ERRORS:
        logger.opt(exception=True).warning("Reading a briefing's inputs failed.")
        body = "Inputs unavailable. Refresh and try again."
    if (
        screen.is_current
        and screen.active_section == "artifacts"
        and scope == screen._briefing_watchlist_id()
        and briefing_id == (screen._selected_briefing or {}).get("id")
    ):
        _show(screen, "Briefing inputs · Esc returns to history", body)


async def show_notification_evidence(
    screen: WatchlistsCollectionsScreen, row: dict[str, Any]
) -> None:
    """Open a receipt's own record, keeping the inbox cursor where it is."""
    backend = screen.runtime_backend
    try:
        detail = await notification_evidence(
            row, backend, screen._controller, screen._briefings_db()
        )
    except KeyError:
        detail = "The linked record is no longer available."
    except BACKEND_ERRORS:
        logger.opt(exception=True).warning("Reading notification evidence failed.")
        detail = "Unable to read this record. Check access and refresh the inbox."
    if (
        screen.is_current
        and screen.active_section == "notifications"
        and screen.runtime_backend == backend
        and (screen.selected_notification or {}).get("id") == row.get("id")
    ):
        _show(screen, "Notification evidence · Esc returns to inbox", detail)


def _show(screen: WatchlistsCollectionsScreen, title: str, body: str) -> None:
    screen.app.push_screen(
        SnapshotViewModal(url=title, created_at=utc_now_iso(), content=body)
    )


async def notification_evidence(
    row: dict[str, Any], backend: str, controller: Any, db: Any
) -> str:
    """Follow one trusted local identity without guessing a replacement."""
    if backend != "local" or row.get("source_backend") != "local":
        return (
            "No verified local target in this backend. Check the notification's origin."
        )
    raw = str(row.get("source_entity_id") or "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19 or int(raw) <= 0:
        return "This notification has no usable target ID."
    target = int(raw)
    kind = row.get("source_entity_kind")
    if kind == "watchlist_run":
        run = await controller.get_run(runtime_backend="local", run_id=target)
        if run.get("backend") == "local" and str(run.get("run_id")) == raw:
            return f"Run #{target}\n" + RunsPane._stats_text(run)
    elif kind == "briefing":
        if db is None:
            return "Briefings are unavailable right now. Try again later."
        briefing = await run_db_off_loop(db, db.get_briefing, target)
        if briefing and briefing["id"] == target:
            return f"Briefing #{target} · {_label(briefing['status'])}\n" + (
                briefing.get("body_markdown")
                or "No saved body. Inspect the Watchlist's briefing history."
            )
    else:
        return "This event has no supported Watchlists detail view."
    return "The linked record is missing or has no stored content."


def rules_unavailable(screen: WatchlistsCollectionsScreen) -> None:
    """Say on Runs that its rule comparison is missing, not that no rule applies."""
    screen._runs_rules = None
    if not screen._dom_is_live:
        return
    for runs in screen.query("#watchlists-runs-pane").results(RunsPane):
        runs.check_rules = None
