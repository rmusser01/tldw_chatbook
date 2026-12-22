"""Local Radar actions and coverage in the Watchlists scope summary."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Button

from ...Subscriptions.watchlist_bundle_service import WatchlistBundleService
from ...Utils.input_validation import escape_markup
from .runs_pane import RunsPane
from .watchlist_tree import TreeScope


def handle_radar(screen, event: Button.Pressed) -> None:
    """Edit an academic source or preview a new local question."""
    from .radar_dialog import open_radar

    event.stop()
    if screen.runtime_backend != "local":
        return
    sid = None
    if event.button.id == "sources-edit-radar":
        row = screen.selected_source or {}
        if row.get("backend") != "local" or not str(row.get("url")).startswith(
            "radar:"
        ):
            screen._notify_watchlists(
                "Select a local academic watch to edit.", severity="warning"
            )
            return
        sid = int(row["source_id"])
    screen.run_worker(
        open_radar(
            screen,
            source=sid,
            watchlist=screen._briefing_watchlist_id(),
            local=lambda: screen.runtime_backend == "local",
            done=lambda source: _radar_saved(screen, source, created=source != sid),
        ),
        exclusive=True,
        group="wc_radar",
    )


def _radar_saved(screen, source_id: int | None, *, created: bool) -> None:
    if source_id is None or screen.runtime_backend != "local":
        return
    screen._refresh_local_wc_snapshot()
    screen._load_tree_data()
    if not created:
        screen._notify_watchlists("Academic watch updated.")
        return
    screen._request_tree_scope(TreeScope(kind="all"))
    screen.active_section = "items"
    screen._notify_watchlists("Academic watch saved. Manage checks in Sources.")


def action_radar_history(screen) -> None:
    from .radar_details import open_details

    if screen._reader_verb_blocked():
        return
    item = (screen._selected_content_item or {}).get("item_id")
    if item:
        screen.run_worker(
            open_details(screen, item=int(item)),
            group="radar-details",
            exclusive=True,
        )


def open_radar_analysis(screen, event: Button.Pressed) -> None:
    from .radar_details import open_details

    event.stop()
    if screen.runtime_backend != "local":
        return
    run = screen.query_one(RunsPane).selected_run or {}
    if run.get("backend") != "local" or not run.get("source_id"):
        screen._notify_watchlists("Select a local Radar run.")
        return
    screen.run_worker(
        open_details(screen, source=int(run["source_id"])),
        group="radar-details",
        exclusive=True,
    )


def attach_coverage(service, all_source_rows, read_branch) -> None:
    if isinstance(service, WatchlistBundleService) and any(
        row.get("type") == "api" for row in all_source_rows
    ):
        from ...Subscriptions.radar_collection import read_coverage

        coverage = read_branch("all_sources", lambda: read_coverage(service.db), {})
        for row in all_source_rows:
            if row["id"] in coverage:
                row["radar_state"] = coverage[row["id"]]


def staging_summary(screen, rows) -> Text:
    label = escape_markup(screen._tree_scope_label(rows))
    if not screen._scope_rows_known():
        return Text.from_markup(f"Local Watchlists snapshot: {label}")
    noun = "source" if len(rows) == 1 else "sources"
    prefix = ""
    if screen.runtime_backend == "local" and screen.active_section == "items":
        from ...Subscriptions.radar_collection import reader_label

        states = {
            r["id"]: r["radar_state"]
            for r in screen._tree_all_source_rows
            if "radar_state" in r
        }
        radar = reader_label(states, [row.get("id") for row in rows])
        if radar:
            prefix = radar + " · "
    return Text.from_markup(
        f"{prefix}Local Watchlists snapshot: {label} ({len(rows)} {noun})"
    )
