"""Console chat tab rename modal."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches, QueryError
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static

from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


class ConsoleRenameSessionModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Edit the display title for the active Console chat tab."""

    DEFAULT_CSS = """
    ConsoleRenameSessionModal {
        align: center middle;
    }

    #console-rename-session-modal {
        width: 56;
        height: auto;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-rename-session-title {
        width: 100%;
        margin: 1 0 0 0;
    }

    #console-rename-session-error {
        height: auto;
        min-height: 1;
        color: $text-error;
    }

    #console-rename-session-actions {
        height: 3;
        min-height: 3;
        margin: 1 0 0 0;
        align-horizontal: right;
    }

    #console-rename-session-cancel,
    #console-rename-session-save {
        width: 10;
        min-width: 10;
        height: 3;
        min-height: 3;
    }
    """

    SAFE_MODAL_CONTENT = "#console-rename-session-modal"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(self, *, title: str) -> None:
        super().__init__()
        self._title = title
        self._close_prompt = False

    def compose(self) -> ComposeResult:
        with Vertical(id="console-rename-session-modal"):
            yield Static("Rename Chat Tab", classes="console-modal-header")
            yield Input(
                value=self._title,
                id="console-rename-session-title",
                placeholder="Chat tab name",
            )
            yield Static("", id="console-rename-session-error", markup=False)
            with Horizontal(id="console-rename-session-actions"):
                yield Button("Cancel", id="console-rename-session-cancel")
                yield Button(
                    "Save",
                    id="console-rename-session-save",
                    variant="primary",
                )

    def on_mount(self) -> None:
        rename_input = self.query_one("#console-rename-session-title", Input)
        rename_input.focus()
        rename_input.select_all()

    def _has_unsaved_edits(self) -> bool:
        try:
            return (
                self.query_one("#console-rename-session-title", Input).value
                != self._title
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
                    "Your edits to the chat tab name will be lost if you close "
                    "without saving."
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
            self, "Quitting discards your unsaved chat tab name edits."
        )

    @on(Button.Pressed, "#console-rename-session-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#console-rename-session-save")
    def _save_button(self, event: Button.Pressed) -> None:
        event.stop()
        self._save()

    @on(Input.Submitted, "#console-rename-session-title")
    def _save_input(self, event: Input.Submitted) -> None:
        event.stop()
        self._save()

    def _save(self) -> None:
        title = self.query_one("#console-rename-session-title", Input).value.strip()
        if not title:
            self.query_one("#console-rename-session-error", Static).update(
                "Name cannot be blank."
            )
            return
        self.dismiss(title)
