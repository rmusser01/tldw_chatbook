"""Paged sub-agent selection for the existing Console drill-in.

Its one action is for results held for the user: send them to Main, or stop
owing them (TASK-48481).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ClassVar

from loguru import logger
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Static

from ...Chat.console_held_results import HeldActions, HeldView
from ...Chat.cost_display import format_token_count
from ..modal_dismissal import SafeModalDismissMixin

PAGE_SIZE = 50


class ConsoleAgentHistoryModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Pick one saved child without loading its steps or changing run state."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "request_safe_cancel", "Close")
    ]
    SAFE_MODAL_CONTENT = "#agent-history-dialog"

    def __init__(
        self, *, load_page: Callable[..., list[dict]], held: HeldActions | None = None
    ) -> None:
        super().__init__()
        self._load_page = load_page
        self._held = held
        self._held_view = HeldView()
        self._cursors: list[tuple[str, str] | None] = [None]
        self._next_cursor: tuple[str, str] | None = None
        self._rows: dict[str, dict] = {}
        #: Every run listed so far, on any page, with the status last shown.
        self.shown: dict[str, str] = {}
        self._generation = 0

    def compose(self) -> ComposeResult:
        with Vertical(id="agent-history-dialog"):
            yield Static("Sub-agent run history", classes="console-modal-header")
            yield Static("Loading runs…", id="agent-history-state", markup=False)
            yield DataTable(
                id="agent-history-table", cursor_type="row", zebra_stripes=True
            )
            yield Static("", id="agent-history-held", markup=False)
            with Horizontal(id="agent-history-held-actions"):
                yield Button("Send to Main", id="agent-history-send")
                yield Button("Dismiss", id="agent-history-dismiss")
            with Horizontal(id="agent-history-actions"):
                yield Button("Previous", id="agent-history-previous", disabled=True)
                yield Button("Next", id="agent-history-next", disabled=True)
                yield Button("Refresh", id="agent-history-refresh")
                yield Button("Close", id="agent-history-close")

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        for name, width in (
            ("Status", 16),
            ("Task", 48),
            ("Budget tok", 11),
            ("Started", 19),
        ):
            table.add_column(name, width=width)
        self._show_held()
        self._request_page()

    def _request_page(self) -> None:
        self._generation += 1
        self._rows = {}
        table = self.query_one(DataTable)
        table.clear()
        table.disabled = True
        self.query_one("#agent-history-state", Static).update("Loading runs…")
        self.query_one("#agent-history-previous", Button).disabled = True
        self.query_one("#agent-history-next", Button).disabled = True
        self.run_worker(
            self._read_page(self._generation, self._cursors[-1]),
            exclusive=True,
            group="agent-history-page",
        )

    def _live(self, generation: int) -> bool:
        # TASK-47106: closing drops the table before Unmount cancels this
        # worker, and is_mounted never resets.
        return (
            self.is_mounted
            and not (self._pruning or self._closing)
            and generation == self._generation
        )

    async def _read_page(self, generation: int, cursor: tuple[str, str] | None) -> None:
        try:
            records = await asyncio.to_thread(
                self._load_page, before=cursor, limit=PAGE_SIZE + 1
            )
            held = await self._read_held()
        except Exception:  # noqa: BLE001 -- loader boundary must leave recovery available
            if self._live(generation):
                self.query_one("#agent-history-state", Static).update(
                    "Could not load runs. Refresh to retry."
                )
            return
        if not self._live(generation):
            return
        self._held_view = held
        self._show_held()
        page = records[:PAGE_SIZE]
        self._next_cursor = (
            (page[-1]["created_at"], page[-1]["id"])
            if len(records) > PAGE_SIZE
            else None
        )
        table = self.query_one(DataTable)
        for record in page:
            run_id = record["id"]
            self._rows[run_id] = record
            self.shown[run_id] = str(record["status"])
            budget = record.get("budget_tokens")
            table.add_row(
                Text(
                    f"{record['status']}{' · held' if run_id in held.run_ids else ''}"
                ),
                Text(str(record.get("task") or "sub-agent").replace("\n", " ")[:200]),
                Text(
                    format_token_count(budget) if budget is not None else "Unavailable"
                ),
                Text(str(record["created_at"])[:19].replace("T", " ")),
                key=run_id,
            )
        table.disabled = False
        self.query_one("#agent-history-state", Static).update(
            f"Page {len(self._cursors)} · {len(page)} shown · newest first · Enter to inspect"
            if page
            else "No saved sub-agent runs. Refresh to check again."
        )
        self.query_one("#agent-history-previous", Button).disabled = (
            len(self._cursors) == 1
        )
        self.query_one("#agent-history-next", Button).disabled = (
            self._next_cursor is None
        )
        table.focus()

    async def _read_held(self) -> HeldView:
        """Read the held results; without them the list is as useful as before."""
        try:
            return await self._held.read() if self._held else HeldView()
        except Exception as exc:  # noqa: BLE001 -- the runs are still listed
            logger.warning(
                "held results could not be read (exception_type={})",
                type(exc).__name__,
            )
            return HeldView()

    def _show_held(self, line: str | None = None, *, working: bool = False) -> None:
        """Offer the held results' two actions, or hide them when there are none."""
        view = self._held_view
        text = self.query_one("#agent-history-held", Static)
        text.update(line or view.summary)
        text.display = bool(line or view.run_ids)
        self.query_one("#agent-history-held-actions").display = bool(view.run_ids)
        if not view.run_ids:
            return
        send = self.query_one("#agent-history-send", Button)
        send.label = view.send_label
        send.disabled = working or not view.sendable or view.refusal is not None
        self.query_one("#agent-history-dismiss", Button).disabled = working

    @on(Button.Pressed, "#agent-history-send")
    @on(Button.Pressed, "#agent-history-dismiss")
    def _act_on_held(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._held_view.run_ids:
            return
        send = event.button.id == "agent-history-send"
        self._show_held("Sending to Main…" if send else "Dismissing…", working=True)
        self.run_worker(self._finish_held(send), group="agent-history-held")

    async def _finish_held(self, send: bool) -> None:
        view = self._held_view
        try:
            if send:
                line = await self._held.send(view.sendable)
            else:
                line = await self._held.dismiss(view.run_ids)
        except Exception as exc:  # noqa: BLE001 -- say so and leave the list usable
            logger.warning(
                "held results action failed (exception_type={})", type(exc).__name__
            )
            line = "That did not work. Refresh and try again."
        if not self.is_mounted or self._pruning or self._closing:
            return
        if send and line is None:
            self.dismiss_safe_once_when_on_top(None)  # Main is answering.
            return
        if line is None:
            self._request_page()
            return
        self._held_view = await self._read_held()
        if self.is_mounted and not (self._pruning or self._closing):
            self._show_held(line)

    @on(Button.Pressed)
    async def _navigate(self, event: Button.Pressed) -> None:
        button_id = event.button.id
        if button_id == "agent-history-close":
            event.stop()
            await self.request_safe_cancel(source="visible")
            return
        if button_id == "agent-history-next" and self._next_cursor is not None:
            self._cursors.append(self._next_cursor)
        elif button_id == "agent-history-previous" and len(self._cursors) > 1:
            self._cursors.pop()
        elif button_id == "agent-history-refresh":
            self._cursors = [None]
        else:
            return
        event.stop()
        self._request_page()

    @on(DataTable.RowSelected, "#agent-history-table")
    def _select(self, event: DataTable.RowSelected) -> None:
        event.stop()
        run_id = str(event.row_key.value)
        if run_id in self._rows:
            self.dismiss(run_id)
