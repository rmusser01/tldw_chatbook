"""Read-only links to local Watchlist clocks, independent of the task queue."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING, Any, Callable

from loguru import logger
from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import HorizontalGroup
from textual.widgets import Button, Select, Static
from textual.worker import Worker

from ....Constants import TAB_LIBRARY, TAB_WATCHLISTS_COLLECTIONS
from ...Navigation.main_navigation import NavigateToScreen

if TYPE_CHECKING:
    from ....DB.Subscriptions_DB import SubscriptionsDB

_PAGE_SIZE = 25


def _read_page(
    db: SubscriptionsDB, offset: int
) -> tuple[int, dict[int, tuple[str, int]], bool]:
    """Count both clock kinds and read only one page of local identities."""
    from ....config import coerce_bool_setting, get_cli_setting

    enabled = coerce_bool_setting(
        get_cli_setting("scheduling", "briefing_schedules_enabled", True)
    )
    with db.transaction() as conn:
        rows = conn.execute(
            """SELECT COUNT(*) OVER (), id, substr(name, 1, 120), briefing_schedule_revision
               FROM watchlists
               WHERE briefing_cadence_seconds IS NOT NULL OR briefing_local_time IS NOT NULL
               ORDER BY id LIMIT ? OFFSET ?""",
            (_PAGE_SIZE, offset),
        ).fetchall()
    return (
        rows[0][0] if rows else 0,
        {wid: (name, revision) for _, wid, name, revision in rows},
        enabled,
    )


class BriefingSummary(HorizontalGroup):
    """Keep saved schedules accessible even with no editable queue rows."""

    _db: SubscriptionsDB | None = None
    _offset = 0
    _total = 0
    _pending: Worker[None] | None = None

    def __init__(
        self, scheduler_loop: Callable[[], Any], on_availability: Callable[[bool], None]
    ) -> None:
        """Take the workbench's scheduler-loop accessor (TASK-47810).

        Args:
            scheduler_loop: Returns the app's scheduler loop, or None.
            on_availability: Let the queue adapt its empty prompt to saved schedules.
        """
        super().__init__()
        self._scheduler_loop = scheduler_loop
        self._on_availability = on_availability

    def _subscriptions_db(self) -> SubscriptionsDB | None:
        """The app's Watchlist store, read live at each use."""
        return getattr(self.app, "subscriptions_db", None)

    def compose(self) -> ComposeResult:
        yield Static(
            "Local Watchlist briefings…",
            classes="w-fill",
            id="scheduling-briefing-summary",
        )
        chooser = Select(
            [],
            prompt="Choose a Watchlist",
            compact=True,
            classes="w-fill",
            id="scheduling-briefing-chooser",
        )
        chooser.display = False
        yield chooser
        yield Button(
            "Manage briefings",
            compact=True,
            classes="action-button",
            id="scheduling-manage-briefings",
            disabled=True,
        )
        yield Button("Library Reports", compact=True, id="scheduling-briefing-reports")

    def on_mount(self) -> None:
        self._choices: dict[int, tuple[str, int]] = {}
        self.reload_summary()

    def reload_summary(self) -> None:
        """Refresh on arrival and on the queue tick without interrupting selection."""
        # Mount and the first ScreenResume can overlap.
        if self._pending is not None and not self._pending.is_finished:
            return
        if not self.query_one(Select).display:
            self._pending = self._load(0)

    @work(group="briefing-summary", exclusive=True)
    async def _load(self, offset: int, *, choosing: bool = False) -> None:
        db = self._subscriptions_db()
        chooser = self.query_one(Select)
        summary = self.query_one(Static)
        manage = self.query_one("#scheduling-manage-briefings", Button)
        if db is None:
            self.display = False
            self._on_availability(False)
            return
        try:
            total, choices, enabled = await asyncio.to_thread(_read_page, db, offset)
            if offset and not choices:
                offset = 0
                total, choices, enabled = await asyncio.to_thread(
                    _read_page, db, offset
                )
        except (sqlite3.Error, RuntimeError, OSError, ValueError) as exc:
            logger.warning(
                "Could not read saved briefing schedules ({})", type(exc).__name__
            )
            if not chooser.is_attached or db is not self._subscriptions_db():
                return
            self._close_chooser()
            self._write(summary, "Local Watchlist briefings unavailable")
            manage.disabled = True
            self._on_availability(False)
            return
        if not self.is_mounted or db is not self._subscriptions_db():
            return
        if not chooser.is_attached or (not choosing and chooser.display):
            return
        self._db, self._offset, self._total, self._choices = db, offset, total, choices
        self.display = True
        running = getattr(self._scheduler_loop(), "running", False)
        status = "" if running else " · Scheduler stopped"
        if not enabled:
            status = " · Scheduling disabled"
        self._write(summary, f"Local Watchlist briefings · {total} saved{status}")
        manage.disabled = False
        self._on_availability(bool(total))
        if choosing and choices:
            self._show_chooser()

    @staticmethod
    def _write(summary: Static, text: str) -> None:
        """Repaint only a changed line: the queue clock reloads every tick."""
        if summary.content != text:
            summary.update(text)

    def _show_chooser(self) -> None:
        chooser = self.query_one(Select)
        options = [
            (Text(f"#{wid}  {' '.join(name.split())}"), wid)
            for wid, (name, _) in self._choices.items()
        ]
        if self._offset:
            options.append((Text("Previous page"), "previous"))
        if self._offset + len(self._choices) < self._total:
            options.append((Text("Next page"), "next"))
        chooser.set_options(options)
        self.query_one(Static).display = False
        self.query_one("#scheduling-manage-briefings", Button).label = "Cancel"
        chooser.display = True
        chooser.focus()
        chooser.action_show_overlay()

    def _close_chooser(self) -> None:
        self.query_one(Select).display = False
        self.query_one(Static).display = True
        self.query_one(
            "#scheduling-manage-briefings", Button
        ).label = "Manage briefings"

    @on(Button.Pressed, "#scheduling-manage-briefings")
    def _manage(self, event: Button.Pressed) -> None:
        event.stop()
        if self.query_one(Select).display:
            self._close_chooser()
        elif self._total <= 1:
            self._navigate(next(iter(self._choices), None))
        else:
            self._show_chooser()

    @on(Select.Changed, "#scheduling-briefing-chooser")
    def _choose(self, event: Select.Changed) -> None:
        event.stop()
        if not event.select.display or event.value is Select.NULL:
            return
        self._close_chooser()
        self.query_one("#scheduling-manage-briefings", Button).focus()
        if event.value in ("previous", "next"):
            step = _PAGE_SIZE if event.value == "next" else -_PAGE_SIZE
            self.query_one("#scheduling-manage-briefings", Button).disabled = True
            self._pending = self._load(self._offset + step, choosing=True)
        elif event.value in self._choices:
            self._navigate(event.value)

    def _navigate(self, wid: int | None) -> None:
        if self._db is not self._subscriptions_db():
            self.reload_summary()
            return
        context: dict[str, object] = {"section": "artifacts", "backend": "local"}
        if wid is not None:
            context.update(watchlist_id=wid, schedule_revision=self._choices[wid][1])
        self.post_message(NavigateToScreen(TAB_WATCHLISTS_COLLECTIONS, context))

    @on(Button.Pressed, "#scheduling-briefing-reports")
    def _reports(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(NavigateToScreen(TAB_LIBRARY, {"mode": "artifacts-reports"}))
