"""What the Console tab shows while this window may not run Console (TASK-48530).

One process at a time may run Console for a profile (ADR-244). The claim is made
here, before the Console screen is built: a refusal inside that screen's refresh
workers would close the app.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Mapping

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Button, Static

from tldw_chatbook.Constants import TAB_CHAT
from tldw_chatbook.DB.console_execution_owner import (
    ConsoleExecutionBusy,
    ConsoleExecutionUnavailable,
)

from ..Navigation.base_app_screen import BaseAppScreen
from ..Navigation.main_navigation import NavigateToScreen

if TYPE_CHECKING:
    from tldw_chatbook.app import TldwCli

BUSY_COPY = (
    "Console is open in another window",
    "Only one window at a time can use Console for a profile. Close the other "
    "window, then choose Retry. Every other tab works here.",
)
UNAVAILABLE_COPY = (
    "Console could not open its storage",
    "Console needs a private profile folder that only you can change. Every other "
    "tab works here. The log has the details; choose Retry to try again.",
)


def claim_console(app: Any) -> RuntimeError | None:
    """Claim Console for this process, as the Console screen would on first use.

    Args:
        app: The application.

    Returns:
        The refusal, or ``None`` when Console may open here. A profile without a
        durable chat database has no run store to claim.
    """
    from tldw_chatbook.Chat.console_runtime import ensure_console_runtime

    db_path = getattr(getattr(app, "chachanotes_db", None), "db_path", None)
    if not isinstance(db_path, (str, Path)) or str(db_path) in ("", ":memory:"):
        return None
    runtime = ensure_console_runtime(app)
    if runtime._disposed or runtime.activity_receipts is not None:
        # Shutting down, or already claimed: each run-store operation then
        # checks the lease itself.
        return None
    try:
        runtime.ensure_execution_owner(Path(db_path).parent / "agent_runs.db")
    except (ConsoleExecutionBusy, ConsoleExecutionUnavailable) as refusal:
        return refusal
    return None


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
    logger.warning(
        "Console cannot open in this window ({}: {}).", type(refusal).__name__, refusal
    )
    return ConsoleUnavailableScreen(app, refusal)


class ConsoleUnavailableScreen(BaseAppScreen):
    """Says why Console cannot open here and offers a retry."""

    #: Read by navigation: never keep this screen as the reusable Console.
    console_unavailable: ClassVar[bool] = True

    DEFAULT_CSS = """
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
        self._requested_context: dict[str, object] = {}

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
        self._requested_context = dict(context)

    @on(Button.Pressed, "#console-unavailable-retry")
    def _retry(self, event: Button.Pressed) -> None:
        event.stop()
        refusal = claim_console(self.app_instance)
        if refusal is None:
            self.post_message(NavigateToScreen(TAB_CHAT, self._requested_context))
            return
        title, body = self._copy_for(refusal)
        checked = datetime.now().astimezone().strftime("%H:%M:%S")
        self._shown_copy = (title, f"{body}\n\nStill unavailable at {checked}.")
        self.query_one("#console-unavailable-title", Static).update(self._shown_copy[0])
        self.query_one("#console-unavailable-body", Static).update(self._shown_copy[1])
