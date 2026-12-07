"""A small modal for picking a conversation (by string id) to attach the
current entity to. Generic — used by the Roleplay Lore Attachments flow (P2e);
the dictionary flow keeps its own DictionaryAttachPicker.
"""

from __future__ import annotations

from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Label, ListItem, ListView, Static

from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

#: Debounce for the search `Input` -- mirrors the console picker family's
#: 0.2 s shape (`console_prompt_picker_modal.py`). A full refresh clears
#: and re-appends every matching `ListItem` into the `ListView`, which
#: should not happen on every keystroke (task-15476).
SEARCH_DEBOUNCE_SECONDS = 0.2


class ConversationAttachPicker(SafeModalDismissMixin, ModalScreen[str | None]):
    """Pick one conversation (by string id) to attach the current entity to.

    Args:
        conversations: ``{"conversation_id": str, "title": str}`` rows to choose from.
    """

    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#conversation-attach-dialog"

    _DIALOG_ID = "conversation-attach-dialog"
    _BODY_CLASS = "conversation-attach-body"
    _SEARCH_ID = "conversation-attach-search"
    _LIST_ID = "conversation-attach-list"
    _EMPTY_ID = "conversation-attach-empty"
    _ACTIONS_ID = "conversation-attach-actions"
    _CONFIRM_ID = "conversation-attach-confirm"
    _CANCEL_ID = "conversation-attach-cancel"

    DEFAULT_CSS = """
    $ds-grid-line: $tldw-boundary;
    ConversationAttachPicker { align: center middle; }
    ConversationAttachPicker > Vertical {
        width: 60%; max-width: 80; height: auto; max-height: 80%;
        padding: 1 2; border: round $ds-grid-line;
    }
    ConversationAttachPicker #conversation-attach-list { height: auto; max-height: 16; }
    ConversationAttachPicker #conversation-attach-empty { height: auto; padding: 1 0; color: $text-muted; }
    """

    def __init__(self, conversations: list[dict[str, Any]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._conversations = list(conversations)
        self._row_ids: list[str] = []
        self._filter_debounce_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id=self._DIALOG_ID, classes=self._BODY_CLASS):
            yield Label("Attach to conversation", markup=False)
            yield Input(placeholder="Search conversations…", id=self._SEARCH_ID)
            empty = Static(
                "No conversations available to attach.",
                id=self._EMPTY_ID,
                markup=False,
            )
            empty.display = False
            yield empty
            yield ListView(id=self._LIST_ID)
            with Horizontal(id=self._ACTIONS_ID, classes="dialog-buttons"):
                yield Button(
                    "Attach",
                    id=self._CONFIRM_ID,
                    classes="console-action-primary",
                    disabled=True,
                    tooltip="Select an item to attach.",
                )
                yield Button(
                    "Cancel",
                    id=self._CANCEL_ID,
                    classes="console-action-secondary",
                )

    def on_mount(self) -> None:
        super().on_mount()
        self._populate(self._conversations)

    def _sync_confirm_button(self) -> None:
        try:
            confirm = self.query_one(f"#{self._CONFIRM_ID}", Button)
        except Exception:
            return
        if not isinstance(confirm, Button):
            return
        has_selection = self._selected_id() is not None
        confirm.disabled = not has_selection
        confirm.tooltip = (
            "Attach to the selected conversation."
            if has_selection
            else "Select an item to attach."
        )

    def _populate(
        self, rows: list[dict[str, Any]], *, filtered: bool = False
    ) -> None:
        listing = self.query_one(f"#{self._LIST_ID}", ListView)
        listing.clear()
        self._row_ids = []
        for row in rows:
            item = ListItem(Static(str(row.get("title") or "(untitled)"), markup=False))
            listing.append(item)
            self._row_ids.append(str(row.get("conversation_id")))
        # A filter change must require an explicit re-select: don't let a
        # previously-highlighted index silently carry over onto a rebuilt,
        # differently-ordered row set.
        listing.index = None
        if isinstance(listing, ListView):
            listing.display = bool(rows)
        try:
            empty = self.query_one(f"#{self._EMPTY_ID}", Static)
        except Exception:
            empty = None
        if isinstance(empty, Static):
            empty.update(
                "No matching conversations."
                if filtered
                else "No conversations available to attach."
            )
            empty.display = not rows
        self._sync_confirm_button()

    @on(Input.Changed)
    def _filter(self, event: Input.Changed) -> None:
        if event.input.id != self._SEARCH_ID:
            return
        event.stop()
        needle = event.value
        if self._filter_debounce_timer is not None:
            self._filter_debounce_timer.stop()
        self._filter_debounce_timer = self.set_timer(
            SEARCH_DEBOUNCE_SECONDS, lambda: self._apply_filter_debounced(needle)
        )

    def _apply_filter_debounced(self, raw_value: str) -> None:
        self._filter_debounce_timer = None
        needle = raw_value.strip().lower()
        rows = (
            [
                c
                for c in self._conversations
                if needle in str(c.get("title") or "").lower()
            ]
            if needle
            else self._conversations
        )
        self._populate(rows, filtered=bool(needle))

    def _selected_id(self) -> str | None:
        listing = self.query_one(f"#{self._LIST_ID}", ListView)
        index = listing.index
        if index is None or not 0 <= index < len(self._row_ids):
            return None
        return self._row_ids[index]

    @on(ListView.Highlighted)
    def _highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id != self._LIST_ID:
            return
        event.stop()
        self._sync_confirm_button()

    @on(ListView.Selected)
    def _selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != self._LIST_ID:
            return
        event.stop()
        selected = self._selected_id()
        if selected is not None:
            self.dismiss(selected)

    @on(Button.Pressed)
    def _button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == self._CONFIRM_ID:
            self._confirm(event)
        elif event.button.id == self._CANCEL_ID:
            self._cancel(event)

    def _confirm(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_id()
        if selected is not None:
            self.dismiss(selected)

    def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)


__all__ = ["ConversationAttachPicker"]
