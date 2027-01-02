"""Saved native Chat messages available for Research Quick Note capture."""

import asyncio
import sqlite3

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Select, Static

from ...DB.ChaChaNotes_DB import CharactersRAGDBError
from ...Research_Workspace import QualifiedWorkspaceRef, WorkspaceDataSource


class ResearchSavedMessagesSection(Vertical):
    """Read the selected workspace's saved conversations without activating a session.

    Synced and Console conversations stay read-only here: Grounded Chat lists
    only the conversations it owns.
    """

    class LinkRequested(Message):
        """Link one saved message to the open Quick Note."""

        def __init__(self, ref: QualifiedWorkspaceRef, message_id: str) -> None:
            super().__init__()
            self.ref = ref
            self.message_id = message_id

    def compose(self) -> ComposeResult:
        self._ref = None
        self._rows = {}
        self._offset = 0
        self._db = None
        yield Static(
            "Choose a workspace to read saved messages.",
            id="research-saved-message-status",
            classes="research-pane-summary",
        )
        yield Select(
            [],
            prompt="Choose a saved message",
            disabled=True,
            id="research-saved-message",
        )
        yield Static(
            "",
            id="research-saved-message-preview",
            markup=False,
            classes="research-pane-empty",
        )
        yield Button(
            "Link to Quick Note", id="research-saved-message-link", disabled=True
        )
        yield Button("Previous messages", id="research-saved-message-previous", disabled=True)
        yield Button("More messages", id="research-saved-message-next", disabled=True)

    def sync_workspace(self, ref: QualifiedWorkspaceRef | None, db) -> None:
        """Forget all prior content synchronously, even during a slow authority switch."""
        self._ref = ref
        self._db = db if ref and ref.data_source is WorkspaceDataSource.LOCAL else None
        self._show_page(0)

    def _show_page(self, offset: int) -> None:
        self._offset = offset
        self._rows = {}
        picker = self.query_one(Select)
        with picker.prevent(Select.Changed):
            picker.set_options([])
        picker.disabled = True
        self.query_one("#research-saved-message-preview", Static).update("")
        for button in self.query(Button):
            button.disabled = True
        status = self.query_one("#research-saved-message-status", Static)
        if self._db is None:
            status.update("Choose a local workspace to read synced Chat messages.")
            return
        status.update("Loading saved messages…")
        self._read(self._db, self._ref, offset)

    @work(exclusive=True, group="research-saved-message-page")
    async def _read(self, db, ref, offset: int) -> None:
        from ...Research_Workspace.chat_history import saved_messages

        try:
            rows, more = await asyncio.to_thread(saved_messages, db, ref, offset)
        except (CharactersRAGDBError, sqlite3.Error, OSError):
            if self.is_mounted and ref == self._ref:
                for status in self.query("#research-saved-message-status").results(Static):
                    status.update(
                        "Saved messages are unavailable."
                    )
            return
        if not self.is_mounted or (ref, db, offset) != (
            self._ref,
            self._db,
            self._offset,
        ):
            return
        try:
            self._show_rows(rows, more, offset)
        except NoMatches:
            # The region still reports mounted while its children are being removed.
            return

    def _show_rows(self, rows, more: bool, offset: int) -> None:
        self._rows = {row.message_id: row for row in rows}
        picker = self.query_one(Select)
        picker.set_options(
            (
                Text(
                    f"{row.title[:50]} · {row.sender[:30]} · {' '.join(row.text.split())[:90]}"
                ),
                row.message_id,
            )
            for row in rows
        )
        picker.disabled = not rows
        self.query_one("#research-saved-message-previous", Button).disabled = not offset
        self.query_one("#research-saved-message-next", Button).disabled = not more
        self.query_one("#research-saved-message-status", Static).update(
            f"Messages {offset + 1}–{offset + len(rows)} · Select one to read it or link it to a Quick Note."
            if rows
            else "No saved messages here. Start a conversation in Chat or sync Research workspace Chat."
        )

    @on(Button.Pressed, "#research-saved-message-previous")
    @on(Button.Pressed, "#research-saved-message-next")
    def change_page(self, event: Button.Pressed) -> None:
        from ...Research_Workspace.chat_history import PAGE_SIZE

        event.stop()
        self._show_page(
            max(
                0,
                self._offset
                + (
                    PAGE_SIZE if event.button.id == "research-saved-message-next" else -PAGE_SIZE
                ),
            )
        )

    @on(Select.Changed, "#research-saved-message")
    def selected(self, event: Select.Changed) -> None:
        event.stop()
        if self._ref is None or event.value != event.select.value:
            return
        row = self._rows.get(event.value)
        self.query_one("#research-saved-message-preview", Static).update(
            f"{row.title} · {row.sender}\n{row.text}" if row else ""
        )
        self.query_one("#research-saved-message-link", Button).disabled = row is None

    @on(Button.Pressed, "#research-saved-message-link")
    def link_selected(self, event: Button.Pressed) -> None:
        event.stop()
        row = self._rows.get(self.query_one(Select).value)
        if self._ref is not None and row is not None:
            self.post_message(self.LinkRequested(self._ref, row.message_id))
