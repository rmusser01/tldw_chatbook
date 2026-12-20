"""An explicit, paged choice of local briefing history from All sources."""

from __future__ import annotations

from typing import Any

from loguru import logger
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Static

from ...Scheduling.services.briefing_projection import next_briefing_eligibility
from ...Subscriptions.db_offload import run_db_off_loop
from .briefing_receipts import local_schedule_time
from .watchlist_tree import TreeScope

_PAGE_SIZE = 5


def _timing(row: dict[str, Any]) -> str:
    written = local_schedule_time(row["last_written_at"])
    attempt = "Off"
    if row["briefing_cadence_seconds"] is not None or row["briefing_local_time"]:
        try:
            due = local_schedule_time(next_briefing_eligibility(row))
            attempt = f"Next attempt eligible at {due}"
        except (TypeError, ValueError, OverflowError, KeyError):
            attempt = "Next attempt unavailable · Edit schedule"
        if not row["member_count"] or row["checked_count"] == row["failed_count"]:
            attempt = "Next attempt blocked · Add and check a feed"
    return f"Last text written · {written} · {attempt}"


class BriefingChoices(Vertical):
    """Load one page off-loop and confirm the selected identity before navigating."""

    def compose(self) -> ComposeResult:
        yield Static(
            "Loading Watchlists…", id="briefing-choices-status", classes="h-auto"
        )
        yield Vertical(id="briefing-choices-page", classes="h-auto")

    def on_mount(self) -> None:
        self._load(0)

    @work(exclusive=True, group="briefing-choices")
    async def _load(self, offset: int, selected: int | None = None) -> None:
        screen = self.screen
        db = screen._briefings_db()
        original = screen.tree_scope
        page = self.query_one("#briefing-choices-page", Vertical)
        status = self.query_one("#briefing-choices-status", Static)

        def current() -> bool:
            return (
                self.is_attached
                and screen._dom_is_live
                and screen.runtime_backend == "local"
                and screen.active_section == "artifacts"
                and screen.tree_scope == original
                and screen._briefings_db() is db
            )

        message = ""
        try:
            if db is None:
                raise ValueError("Local store unavailable")
            if selected is not None:
                row = await run_db_off_loop(db, db.get_briefing_schedule, selected)
                if not current() or self.app.screen is not screen:
                    return
                if row:
                    screen._applying_navigation_context = True
                    try:
                        screen._commit_management_tree_scope(
                            TreeScope(kind="watchlist", watchlist_id=selected)
                        )
                    finally:
                        screen._applying_navigation_context = False
                    screen._open_latest_for = selected
                    screen._request_briefings_refresh(
                        watchlist_id=selected, read_only=True
                    )
                    return
                message = "Watchlist unavailable. Choose again."
                offset = 0
            rows = await run_db_off_loop(
                db, db.list_briefing_choices, _PAGE_SIZE + 1, offset
            )
        except Exception as exc:  # noqa: BLE001 - keep a failed read distinct from no lists
            logger.warning("Could not read briefing choices ({})", type(exc).__name__)
            if current():
                status.display = True
                await page.remove_children()
                status.update("Could not load Watchlists.")
                await page.mount(
                    Button("Retry", id="briefing-choices-retry", compact=True)
                )
            return
        if not current():
            return
        controls = []
        for row in rows[:_PAGE_SIZE]:
            wid = row["watchlist_id"]
            controls.extend(
                (
                    Button(
                        Text(row["name"]), id=f"briefing-choice-{wid}", compact=True
                    ),
                    Static(_timing(row), id=f"briefing-timing-{wid}", classes="h-auto"),
                )
            )
        if offset:
            controls.append(
                Button("Previous Watchlists", id="briefing-choices-prev", compact=True)
            )
        if len(rows) > _PAGE_SIZE:
            controls.append(
                Button("More Watchlists", id="briefing-choices-next", compact=True)
            )
        await page.remove_children()
        if not current():
            return
        self._page_offset = offset
        status.update(
            message
            or ("" if controls else "Create a Watchlist for your first briefing.")
        )
        status.display = bool(message or not controls)
        if controls:
            await page.mount(*controls)
            if offset or selected is not None:
                controls[0].focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        key = event.button.id or ""
        if key.startswith("briefing-choice-"):
            self._load(self._page_offset, int(key.rsplit("-", 1)[1]))
        elif key == "briefing-choices-next":
            self._load(self._page_offset + _PAGE_SIZE)
        elif key == "briefing-choices-prev":
            self._load(max(0, self._page_offset - _PAGE_SIZE))
        else:
            self._load(0)
