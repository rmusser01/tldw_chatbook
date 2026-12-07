"""Console selection feedback comment modal."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, QueryError
from textual.widgets import Button, Input, Static
from textual.screen import ModalScreen

from tldw_chatbook.Widgets.Console.console_selection_menu import (
    ConsoleSelectionFeedbackRequested,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

_ACTION_HEADERS = {
    ConsoleSelectionFeedbackRequested.ACTION_REQUEST_CHANGES: (
        "Request changes — leave a comment"
    ),
    ConsoleSelectionFeedbackRequested.ACTION_LGM: "LGTM — leave a comment",
    ConsoleSelectionFeedbackRequested.ACTION_COMMENT: "Comment on selection",
}
_DEFAULT_HEADER = "Comment on selection"

_ACTION_HELP = {
    ConsoleSelectionFeedbackRequested.ACTION_REQUEST_CHANGES: (
        "Sends this quote and feedback to the assistant now."
    ),
    ConsoleSelectionFeedbackRequested.ACTION_LGM: (
        "Sends this quote and approval to the assistant now."
    ),
    ConsoleSelectionFeedbackRequested.ACTION_COMMENT: (
        "Sends this quote and comment to the assistant now (and saves a review note)."
    ),
}
_DEFAULT_HELP = (
    "Sends this quote and comment to the assistant now (and saves a review note)."
)
EMPTY_COMMENT_ERROR = "Enter a comment before sending."

# Display cap for the read-only quote preview. The quote itself is already
# capped by ``cap_quote`` before it leaves the transcript; this keeps the
# small modal clip-safe no matter what arrives.
PREVIEW_QUOTE_CAP = 600
PREVIEW_TRUNCATION_MARKER = "… [truncated]"


def _preview_text(quote: str) -> str:
    if len(quote) <= PREVIEW_QUOTE_CAP:
        return quote
    return quote[: PREVIEW_QUOTE_CAP - len(PREVIEW_TRUNCATION_MARKER)] + (
        PREVIEW_TRUNCATION_MARKER
    )


class ConsoleFeedbackCommentModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Collect a comment for a selection feedback action.

    For ``request-changes`` and ``lgm`` the comment is optional, so an empty
    input dismisses ``""``. For ``comment``, a non-empty comment is required
    so bare ``[Comment]`` prompts are never dispatched to the LLM without
    creating a review note. ``None`` is cancel-only: Cancel/Escape/backdrop
    via ``SafeModalDismissMixin`` abandon the feedback entirely.
    """

    BUNDLED_CSS = """
    ConsoleFeedbackCommentModal {
        align: center middle;
    }

    #console-feedback-comment-modal {
        width: 64;
        max-width: 95%;
        height: auto;
        max-height: 95%;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-feedback-comment-help {
        height: auto;
        margin: 1 0 0 0;
        color: $text-muted;
    }

    #console-feedback-comment-quote-scroll {
        height: 5;
        max-height: 6;
        border: round $tldw-boundary;
        padding: 0 1;
        margin: 1 0;
    }

    #console-feedback-comment-quote {
        height: auto;
        color: $text-muted;
    }

    #console-feedback-comment-input {
        width: 100%;
        margin: 0 0 1 0;
    }

    #console-feedback-comment-error {
        height: auto;
        color: $text-error;
        margin: 0 0 1 0;
    }

    #console-feedback-comment-actions {
        height: 3;
        min-height: 3;
        margin: 1 0 0 0;
        align-horizontal: right;
    }

    #console-feedback-comment-cancel,
    #console-feedback-comment-submit {
        width: auto;
        min-width: 10;
        height: 3;
        min-height: 3;
    }
    """

    SAFE_MODAL_CONTENT = "#console-feedback-comment-modal"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    def __init__(self, *, action: str, quote: str) -> None:
        super().__init__()
        self._action = action
        self._quote = quote
        self._close_prompt = False

    def _is_comment_action(self) -> bool:
        return self._action == ConsoleSelectionFeedbackRequested.ACTION_COMMENT

    def compose(self) -> ComposeResult:
        is_comment = self._is_comment_action()
        with Vertical(id="console-feedback-comment-modal"):
            yield Static(
                _ACTION_HEADERS.get(self._action, _DEFAULT_HEADER),
                id="console-feedback-comment-header",
                markup=False,
            )
            yield Static(
                _ACTION_HELP.get(self._action, _DEFAULT_HELP),
                id="console-feedback-comment-help",
                markup=False,
            )
            with VerticalScroll(id="console-feedback-comment-quote-scroll"):
                yield Static(
                    _preview_text(self._quote),
                    id="console-feedback-comment-quote",
                    markup=False,
                )
            yield Input(
                value="",
                id="console-feedback-comment-input",
                placeholder=(
                    "Enter a comment to send" if is_comment else "Optional comment"
                ),
            )
            error = Static("", id="console-feedback-comment-error", markup=False)
            error.display = False
            yield error
            with Horizontal(id="console-feedback-comment-actions"):
                yield Button("Cancel", id="console-feedback-comment-cancel")
                yield Button(
                    "Send comment" if is_comment else "Submit",
                    id="console-feedback-comment-submit",
                    variant="primary",
                )

    def on_mount(self) -> None:
        self.query_one("#console-feedback-comment-input", Input).focus()

    def _has_unsaved_edits(self) -> bool:
        try:
            return bool(
                self.query_one("#console-feedback-comment-input", Input).value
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
                    "Your feedback comment will be lost if you close without "
                    "sending."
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
            self, "Quitting discards your unsaved feedback comment."
        )

    @on(Input.Changed, "#console-feedback-comment-input")
    def _clear_error(self, event: Input.Changed) -> None:
        if event.value.strip():
            error = self.query_one("#console-feedback-comment-error", Static)
            error.update("")
            error.display = False

    @on(Button.Pressed, "#console-feedback-comment-cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")

    @on(Button.Pressed, "#console-feedback-comment-submit")
    def _submit_button(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Input.Submitted, "#console-feedback-comment-input")
    def _submit_input(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    def _submit(self) -> None:
        comment_input = self.query_one("#console-feedback-comment-input", Input)
        comment = comment_input.value.strip()
        if self._is_comment_action() and not comment:
            error = self.query_one("#console-feedback-comment-error", Static)
            error.update(EMPTY_COMMENT_ERROR)
            error.display = True
            comment_input.focus()
            return
        # "" (not None) for optional-comment actions: submitting without a
        # comment still sends the feedback; None stays reserved for
        # Cancel/Escape/backdrop.
        self.dismiss(comment)
