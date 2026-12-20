"""Saved native Chat messages available for Research Quick Note capture."""

import asyncio
import sqlite3

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Button, Select, Static

from ...DB.ChaChaNotes_DB import CharactersRAGDBError
from ...Research_Workspace import QualifiedWorkspaceRef, WorkspaceDataSource


class ResearchChatRegion(VerticalScroll):
    """Read the selected workspace's saved conversations without activating a session."""

    can_focus = True

    class SelectionChanged(Message):
        def __init__(self, ref: QualifiedWorkspaceRef, message_id: str | None) -> None:
            super().__init__()
            self.ref = ref
            self.message_id = message_id

    def compose(self) -> ComposeResult:
        self._ref = None
        self._rows = {}
        self._offset = 0
        self._db = None
        yield Static(
            "Workspace Chat", id="research-chat-heading", classes="research-pane-title"
        )
        yield Static(
            "Choose a workspace to read saved messages.",
            id="research-chat-status",
            classes="research-pane-summary",
        )
        yield Select(
            [],
            prompt="Choose a saved message",
            disabled=True,
            id="research-chat-message",
        )
        yield Static(
            "", id="research-chat-preview", markup=False, classes="research-pane-empty"
        )
        yield Button("Previous messages", id="research-chat-previous", disabled=True)
        yield Button("More messages", id="research-chat-next", disabled=True)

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
        self.query_one("#research-chat-preview", Static).update("")
        for button in self.query(Button):
            button.disabled = True
        if self._ref:
            self.post_message(self.SelectionChanged(self._ref, None))
        status = self.query_one("#research-chat-status", Static)
        if self._db is None:
            status.update("Choose a local workspace to read synced Chat messages.")
            return
        status.update("Loading saved messages…")
        self._read(self._db, self._ref, offset)

    @work(exclusive=True, group="research-chat-page")
    async def _read(self, db, ref, offset: int) -> None:
        from ...Research_Workspace.chat_history import saved_messages

        try:
            rows, more = await asyncio.to_thread(saved_messages, db, ref, offset)
        except (CharactersRAGDBError, sqlite3.Error, OSError):
            if self.is_mounted and ref == self._ref:
                self.query_one("#research-chat-status", Static).update(
                    "Saved messages are unavailable."
                )
            return
        if not self.is_mounted or (ref, db, offset) != (
            self._ref,
            self._db,
            self._offset,
        ):
            return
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
        self.query_one("#research-chat-previous", Button).disabled = not offset
        self.query_one("#research-chat-next", Button).disabled = not more
        self.query_one("#research-chat-status", Static).update(
            f"Messages {offset + 1}–{offset + len(rows)} · Select one to link it in Quick Notes."
            if rows
            else "No saved messages here. Start a conversation in Chat or sync Research workspace Chat."
        )

    @on(Button.Pressed, "#research-chat-previous")
    @on(Button.Pressed, "#research-chat-next")
    def change_page(self, event: Button.Pressed) -> None:
        from ...Research_Workspace.chat_history import PAGE_SIZE

        event.stop()
        self._show_page(
            max(
                0,
                self._offset
                + (
                    PAGE_SIZE if event.button.id == "research-chat-next" else -PAGE_SIZE
                ),
            )
        )

    @on(Select.Changed, "#research-chat-message")
    def selected(self, event: Select.Changed) -> None:
        event.stop()
        if self._ref is None or event.value != event.select.value:
            return
        row = self._rows.get(event.value)
        self.query_one("#research-chat-preview", Static).update(
            f"{row.title} · {row.sender}\n{row.text}" if row else ""
        )
        self.post_message(
            self.SelectionChanged(self._ref, row.message_id if row else None)
        )
