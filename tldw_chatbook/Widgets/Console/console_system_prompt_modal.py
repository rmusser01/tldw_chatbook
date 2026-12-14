"""Console system prompt editor modal (Console `/system`, Task 14).

Edits (or clears) the active native Console session's system prompt --
seeded from the session's current value, applied back via the caller's
session-settings plumbing (Task 13's ``ConsoleChatStore.set_session_system_
prompt``). "Save to Library" is a side action that persists the current
editor text as a brand-new Library prompt's ``system_prompt`` (never an
update to an existing one) through a caller-injected async callable, mirroring
``ConsolePromptPickerModal``'s injected ``prompt_search`` -- this widget never
reaches into the scope service directly.
"""

from __future__ import annotations

from typing import Awaitable, Callable, Optional

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static, TextArea

from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

MODAL_ID = "console-system-prompt-modal"
SCOPE_STATIC_ID = "console-system-prompt-scope"
TEXT_AREA_ID = "console-system-prompt-text"
NAME_INPUT_ID = "console-system-prompt-name"
SAVE_LIBRARY_BUTTON_ID = "console-system-prompt-save-library"
SAVE_STATUS_ID = "console-system-prompt-save-status"
APPLY_BUTTON_ID = "console-system-prompt-apply"
CLEAR_BUTTON_ID = "console-system-prompt-clear"
CANCEL_BUTTON_ID = "console-system-prompt-cancel"

SCOPE_COPY = "Applies to this session."
NAME_INPUT_PLACEHOLDER = "Prompt name"
SAVE_LIBRARY_BUTTON_LABEL = "Save to Library"
MISSING_NAME_COPY = "Enter a name to save this system prompt to Library."
MISSING_TEXT_COPY = "Enter a system prompt to save."
SAVE_TO_LIBRARY_ERROR_COPY = "Couldn't save this prompt. Try again."
SAVING_COPY = "Saving…"
CLEAR_IN_PLACE_COPY = "Cleared — press Apply to save or Cancel to discard."

# Async callable the caller binds to the scope service's create-prompt seam
# (Task 4's save flow); receives the modal's current (name, text) and
# returns outcome copy to display inline -- the modal never dismisses on
# either success or failure, it only reports the outcome.
SaveToLibrary = Callable[[str, str], Awaitable[str]]


class _SaveStatus(Static):
    """Save feedback that scrolls itself into view once its wrapped height is laid out."""

    def on_resize(self) -> None:
        if str(self.content):
            self.scroll_visible(animate=False)


class ConsoleSystemPromptModal(SafeModalDismissMixin, ModalScreen[Optional[str]]):
    """Edit (or clear) the active Console session's system prompt.

    Dismisses with:
      * ``None`` -- Cancel/Escape: no change.
      * ``str`` (possibly ``""``) -- Apply/Clear: the new session system
        prompt text (``""`` for Clear; the caller's session-settings
        plumbing already normalizes a blank string to ``None``).
    """

    SAFE_MODAL_CONTENT = "#console-system-prompt-modal"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(
        self,
        *,
        system_prompt: str | None,
        save_to_library: SaveToLibrary,
    ) -> None:
        """Initialize the system prompt editor.

        Args:
            system_prompt: Current session system prompt text (or ``None``)
                to seed the editor with.
            save_to_library: Async callable bound by the caller to the
                scope service's create-prompt seam; receives the modal's
                current (name, text) and returns outcome copy to display
                inline.
        """
        super().__init__()
        self._initial_text = system_prompt or ""
        self._save_to_library = save_to_library
        self._save_worker = None
        self._close_prompt = False

    def compose(self) -> ComposeResult:
        """Build the editor's text area, name/save row, and action buttons."""
        with VerticalScroll(id=MODAL_ID):
            yield Static("Edit system prompt", classes="console-modal-header")
            yield Static(
                SCOPE_COPY,
                id=SCOPE_STATIC_ID,
                classes="console-system-prompt-row",
                markup=False,
            )
            yield TextArea(self._initial_text, id=TEXT_AREA_ID)
            with Horizontal(classes="console-system-prompt-row"):
                yield Static("Name", classes="console-system-prompt-label")
                yield Input(placeholder=NAME_INPUT_PLACEHOLDER, id=NAME_INPUT_ID)
                yield Button(
                    SAVE_LIBRARY_BUTTON_LABEL,
                    id=SAVE_LIBRARY_BUTTON_ID,
                    compact=True,
                )
            yield _SaveStatus(
                "",
                id=SAVE_STATUS_ID,
                classes="console-system-prompt-row",
                markup=False,
            )
            with Horizontal(
                id="console-system-prompt-actions",
                classes="console-system-prompt-row console-system-prompt-actions",
            ):
                yield Button("Clear", id=CLEAR_BUTTON_ID)
                yield Button("Cancel", id=CANCEL_BUTTON_ID)
                yield Button("Apply", id=APPLY_BUTTON_ID, variant="primary")

    def on_mount(self) -> None:
        """Focus the system prompt text area so editing can start immediately."""
        try:
            self.query_one(f"#{TEXT_AREA_ID}", TextArea).focus()
        except (NoMatches, QueryError):
            pass

    def _has_unsaved_edits(self) -> bool:
        try:
            return (
                self.query_one(f"#{TEXT_AREA_ID}", TextArea).text != self._initial_text
            )
        except (NoMatches, QueryError):
            return False

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        if self._close_prompt:
            return
        if not self._has_unsaved_edits():
            self.dismiss_safe_once(None)
            return
        self._close_prompt = True

        def confirmed(choice: bool | None) -> None:
            self._close_prompt = False
            if choice and self.is_mounted:
                self.call_after_refresh(self.dismiss_safe_once_when_on_top, None)

        self.app.push_screen(
            ConfirmationDialog(
                title="Discard unsaved edits?",
                message=(
                    "Your edits to the session system prompt will be lost if "
                    "you close without applying."
                ),
                confirm_label="Discard edits",
                cancel_label="Keep editing",
            ),
            confirmed,
        )

    async def confirm_quit(self) -> bool:
        """Honor the same unsaved-edits guard during the app's quit walk."""
        if not self._has_unsaved_edits():
            return True
        from tldw_chatbook.Widgets.confirmation_dialog import (
            confirm_quit_discarding_edits,
        )

        return await confirm_quit_discarding_edits(
            self, "Quitting discards your unsaved system prompt edits."
        )

    @on(Button.Pressed, f"#{CANCEL_BUTTON_ID}")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, f"#{APPLY_BUTTON_ID}")
    def _apply(self, event: Button.Pressed) -> None:
        event.stop()
        text = self.query_one(f"#{TEXT_AREA_ID}", TextArea).text
        self.dismiss(text.strip())

    @on(Button.Pressed, f"#{CLEAR_BUTTON_ID}")
    def _clear(self, event: Button.Pressed) -> None:
        event.stop()
        area = self.query_one(f"#{TEXT_AREA_ID}", TextArea)
        area.load_text("")
        area.focus()
        self._set_save_status(CLEAR_IN_PLACE_COPY)

    @on(Button.Pressed, f"#{SAVE_LIBRARY_BUTTON_ID}")
    def _save_to_library_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        name = self.query_one(f"#{NAME_INPUT_ID}", Input).value.strip()
        text = self.query_one(f"#{TEXT_AREA_ID}", TextArea).text.strip()
        if not name:
            self._set_save_status(MISSING_NAME_COPY)
            return
        if not text:
            self._set_save_status(MISSING_TEXT_COPY)
            return
        # A save already running keeps going: its write runs in a thread, and
        # an exclusive restart would cancel it after it lands (TASK-38686).
        if self._save_worker is None or self._save_worker.is_finished:
            self._save_worker = self.run_worker(
                self._run_save_to_library(name, text),
                exclusive=True,
                group="console-system-prompt-save-library",
            )
        self._set_save_status(SAVING_COPY)

    async def _run_save_to_library(self, name: str, text: str) -> None:
        try:
            status = await self._save_to_library(name, text)
        except Exception:
            status = SAVE_TO_LIBRARY_ERROR_COPY
        try:
            current = self.query_one(f"#{NAME_INPUT_ID}", Input).value.strip()
        except (NoMatches, QueryError):
            current = name
        # The field was edited during the save: name the prompt this was for.
        self._set_save_status(
            status if current == name else f'Prompt "{name}": {status}'
        )

    def _set_save_status(self, text: str) -> None:
        try:
            status = self.query_one(f"#{SAVE_STATUS_ID}", Static)
            status.update(text)
            self.call_after_refresh(status.scroll_visible, animate=False)
        except (NoMatches, QueryError):
            pass
