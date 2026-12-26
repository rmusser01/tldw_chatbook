"""What the Console tab shows while this window may not run Console (TASK-48530).

One process at a time may run Console for a profile (ADR-244). The claim is made
here, before the Console screen is built: a refusal inside that screen's refresh
workers would close the app.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Static

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Constants import TAB_CHAT
from tldw_chatbook.DB.console_execution_owner import ConsoleExecutionBusy

from ..Navigation.base_app_screen import BaseAppScreen
from ..Navigation.main_navigation import NavigateToScreen

if TYPE_CHECKING:
    from tldw_chatbook.app import TldwCli

BUSY_COPY = (
    "Console is open in another window",
    "Only one window at a time can use Console for a profile. Close the other "
    "window, then choose Retry. Settings ▸ Agents and chats opened from Roleplay "
    "or Buddy need Console too; the rest works here.",
)
UNAVAILABLE_COPY = (
    "Console could not open its storage",
    "The log names the reason; a profile folder that other users can change is "
    "one. Settings ▸ Agents and chats opened from Roleplay or Buddy need Console "
    "too; the rest works here. Choose Retry to try again; if that keeps failing, "
    "restart the app.",
)


def _reason_code(refusal: RuntimeError) -> str:
    """Name what the lease hit, without the path it hit it on."""
    cause = refusal.__cause__
    if cause is None:
        return str(refusal)
    if isinstance(cause, RecoveryRequired):
        return str(cause)  # A bounded code, never a path.
    rule = getattr(getattr(cause, "result", None), "reason", None)
    return str(rule or f"{type(cause).__name__} errno={getattr(cause, 'errno', None)}")


def claim_console(app: Any) -> RuntimeError | None:
    """Claim Console for this process and log why when it is refused.

    Args:
        app: The application.

    Returns:
        The refusal, or ``None`` when Console may open here.
    """
    from tldw_chatbook.Chat.console_runtime import ensure_console_runtime

    refusal = ensure_console_runtime(app).claim_execution()
    if refusal is not None:
        logger.warning(
            "Console cannot open in this window ({}: {}).",
            type(refusal).__name__,
            _reason_code(refusal),
        )
    return refusal


def create_console_screen(app: TldwCli, screen_class: type) -> Any:
    """Build the Console screen, or its stand-in when this window may not run it.

    Args:
        app: The application.
        screen_class: The Console screen class from the route registry.

    Returns:
        A new, unmounted screen.
    """
    refusal = claim_console(app)
    if refusal is None:
        return screen_class(app)
    return ConsoleUnavailableScreen(app, refusal)


def forget_requested_chat(app: Any) -> None:
    """Drop what the stand-in kept for Retry, because the user asked for another chat.

    Args:
        app: The application.
    """
    if getattr(app.screen, "console_unavailable", False) is True:
        app.screen.apply_navigation_context({})


def open_console_for_new_chat(app: Any) -> None:
    """Open Console for a new chat, and say so only if Console did open.

    Args:
        app: The application.
    """

    def opened(success: bool) -> None:
        if success and getattr(app.screen, "console_unavailable", False) is not True:
            app.notify("Opened Console for a new conversation", severity="information")

    forget_requested_chat(app)
    app.post_message(NavigateToScreen(TAB_CHAT, on_completion=opened))


class ConsoleUnavailableScreen(BaseAppScreen):
    """Says why Console cannot open here and offers a retry."""

    #: Read by navigation: never keep this screen as the reusable Console.
    console_unavailable: ClassVar[bool] = True

    BUNDLED_CSS = """
    ConsoleUnavailableScreen #console-unavailable {
        height: 1fr;
        align: center middle;
    }
    ConsoleUnavailableScreen #console-unavailable > Static {
        width: 70;
        max-width: 100%;
        height: auto;
        margin-bottom: 1;
    }
    ConsoleUnavailableScreen #console-unavailable-title {
        text-style: bold;
    }
    """

    def __init__(self, app_instance: TldwCli, refusal: RuntimeError, **kwargs: Any):
        super().__init__(app_instance, TAB_CHAT, **kwargs)
        self._shown_copy = self._copy_for(refusal)
        #: What the user asked Console to open; navigation carries it on.
        self.requested_context: dict[str, object] = {}

    @staticmethod
    def _copy_for(refusal: RuntimeError) -> tuple[str, str]:
        return (
            BUSY_COPY if isinstance(refusal, ConsoleExecutionBusy) else UNAVAILABLE_COPY
        )

    @property
    def status_text(self) -> str:
        """The title and explanation now on screen."""
        return "\n".join(self._shown_copy)

    def compose_content(self) -> ComposeResult:
        """Compose the reason and the retry."""
        with Vertical(id="console-unavailable"):
            yield Static(
                self._shown_copy[0], id="console-unavailable-title", markup=False
            )
            yield Static(
                self._shown_copy[1], id="console-unavailable-body", markup=False
            )
            yield Button("Retry", id="console-unavailable-retry", variant="primary")

    def on_mount(self) -> None:
        """Put the keyboard on the one action."""
        self.query_one("#console-unavailable-retry", Button).focus()

    def apply_navigation_context(self, context: Mapping[str, object]) -> None:
        """Keep what the user asked Console to open, for the retry."""
        self.requested_context = dict(context)

    @on(Button.Pressed, "#console-unavailable-retry")
    def _retry(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.disabled:
            return  # A second press, queued before the first one was handled.
        refusal = claim_console(self.app_instance)
        if refusal is None:
            retry = event.button
            retry.disabled = True  # one press opens Console once
            self.post_message(
                NavigateToScreen(
                    TAB_CHAT,
                    self.requested_context,
                    on_completion=lambda opened: setattr(
                        retry, "disabled", bool(opened)
                    ),
                )
            )
            return
        title, body = self._copy_for(refusal)
        checked = datetime.now().astimezone().strftime("%H:%M:%S")
        self._shown_copy = (title, f"{body}\n\nStill unavailable at {checked}.")
        self.query_one("#console-unavailable-title", Static).update(self._shown_copy[0])
        self.query_one("#console-unavailable-body", Static).update(self._shown_copy[1])
