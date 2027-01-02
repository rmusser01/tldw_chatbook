"""Source-private transcript card for reopening a Canvas revision."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Button, Input, Static

from tldw_chatbook.app_keep_alive import _raise_site
from tldw_chatbook.Chat.console_chat_models import message_dom_token

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_models import ConsoleChatMessage


async def open_canvas_with_textual(gateway: Any, scope: Any, app: Any) -> Any:
    """Open Canvas through Textual and preserve a manual recovery URL.

    ``CanvasGateway.open_shell`` absorbs platform-opener failures so a terminal
    stays responsive. This adapter keeps the one-time loopback URL visible and
    copyable through Textual's notification surface when that happens.
    """

    launch = await gateway.open_shell(scope, opener=app.open_url)
    if launch.opened is False:
        app.notify(f"Could not open a browser — {launch.browser_url}", severity="error")
    return launch


@contextmanager
def canvas_open_failure_notice(app: Any) -> Iterator[None]:
    """Turn a failed Canvas open into a notice instead of an app exit.

    TASK-75319: the card and Retry stay pressable while Canvas is turned off or
    the Canvas is gone, and an exception that leaves a Console screen handler or
    its worker closes the app. Only the Canvas service's messages are written to
    be shown; any other may quote Canvas source, so it is neither shown nor logged.

    Args:
        app: The running app, whose ``notify`` shows the notice.

    Yields:
        Nothing; the caller opens the Canvas inside the block.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - leaving the handler ends the app
        from tldw_chatbook.Canvas.service import CanvasServiceError

        logger.warning(
            "Canvas open failed: {} at {}", type(exc).__name__, _raise_site(exc)
        )
        app.notify(
            str(exc)
            if isinstance(exc, CanvasServiceError)
            else "Canvas could not open. The chat may have changed, or Canvas may "
            "be turned off.",
            severity="warning",
            markup=False,
        )


@dataclass(frozen=True, slots=True)
class ConsoleCanvasCardPresentation:
    """Metadata-only projection of one Canvas revision."""

    canvas_id: str
    revision_id: str | None
    label: str
    digest: str
    reopenable: bool
    error_code: str | None


def canvas_card_presentations(
    message: ConsoleChatMessage,
) -> tuple[ConsoleCanvasCardPresentation, ...]:
    """Project validated Canvas metadata without ever accepting source bytes."""

    metadata = message.metadata
    if metadata is None:
        return ()
    return tuple(
        ConsoleCanvasCardPresentation(
            canvas_id=card.canvas_id,
            revision_id=card.revision_id,
            label=f"{card.title} · revision {card.sequence} · {card.status}",
            digest=card.digest,
            reopenable=card.reopenable,
            error_code=card.error_code,
        )
        for card in metadata.canvas_cards
    )


def canvas_card_signature(card: ConsoleCanvasCardPresentation) -> tuple:
    """Return the complete render identity for a Canvas transcript card."""

    return (
        "canvas-card",
        card.canvas_id,
        card.revision_id,
        card.label,
        card.digest,
        card.reopenable,
        card.error_code,
    )


class ConsoleCanvasCardOpenRequested(Message):
    """Request exact-revision or active-head Canvas navigation."""

    def __init__(
        self,
        *,
        session_id: str | None,
        canvas_id: str,
        revision_id: str | None,
        follow_latest: bool,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.canvas_id = canvas_id
        self.revision_id = revision_id
        self.follow_latest = follow_latest


class ConsoleCanvasOpenRetryRequested(Message):
    """Request a fresh browser bootstrap after a platform-open failure."""


class ConsoleCanvasOpenRecoveryCard(Vertical):
    """Persistent, actionable recovery surface for browser-open failures."""

    BUNDLED_CSS = """
    ConsoleCanvasOpenRecoveryCard {
        width: 100%;
        height: auto;
        border: round $warning;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    ConsoleCanvasOpenRecoveryCard Input.console-canvas-recovery-url { width: 100%; height: 3; }
    ConsoleCanvasOpenRecoveryCard .console-canvas-recovery-actions { height: 3; }
    """

    def __init__(self, browser_url: str) -> None:
        super().__init__(id="console-canvas-open-recovery")
        self.browser_url = browser_url

    def compose(self) -> ComposeResult:
        yield Static(
            "Canvas could not open your system browser. Copy this URL or retry with a fresh link."
        )
        yield Input(
            self.browser_url,
            id="console-canvas-recovery-url",
            classes="console-canvas-recovery-url",
            select_on_focus=True,
        )
        yield Horizontal(
            Button("Retry opening", id="console-canvas-retry-open"),
            classes="console-canvas-recovery-actions",
        )

    def update_url(self, browser_url: str) -> None:
        self.browser_url = browser_url
        try:
            self.query_one("#console-canvas-recovery-url", Input).value = browser_url
        except NoMatches:
            pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "console-canvas-retry-open":
            return
        event.stop()
        self.post_message(ConsoleCanvasOpenRetryRequested())


class ConsoleCanvasCard(Vertical):
    """Focused Canvas card that never carries source bytes."""

    BUNDLED_CSS = """
    ConsoleCanvasCard {
        width: 100%;
        height: auto;
        border: round $surface-lighten-1;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    ConsoleCanvasCard .console-canvas-card-label {
        height: auto;
        min-height: 1;
    }

    ConsoleCanvasCard .console-canvas-card-error {
        color: $warning;
        height: auto;
        min-height: 1;
    }

    ConsoleCanvasCard .console-canvas-card-actions {
        height: 3;
        align-vertical: middle;
    }

    ConsoleCanvasCard .console-canvas-card-actions Button.console-canvas-card-action {
        min-width: 16;
        height: 3;
        margin-right: 1;
    }
    """

    def __init__(
        self,
        presentation: ConsoleCanvasCardPresentation,
        *,
        session_id: str | None,
        message_id: str,
        card_index: int,
    ) -> None:
        super().__init__(
            id=f"console-canvas-card-{message_dom_token(message_id)}-{card_index}",
        )
        self.presentation = presentation
        self.session_id = session_id
        self._id_suffix = f"{message_dom_token(message_id)}-{card_index}"

    def compose(self) -> ComposeResult:
        # TASK-38585: the label embeds the model-authored canvas title
        # (length-validated only). Rendered through the markup parser a title
        # containing "[/]" raised MarkupError on every transcript render of
        # the persisted message, and bracketed text like "[draft]" was
        # silently swallowed. `markup=False` renders the raw string
        # literally: no bracket sequence can open a tag or crash. (Escaping
        # instead — `escape_markup` + `markup=False` — would PAINT the
        # backslash escapes on screen; the escape seams elsewhere in
        # Widgets/Console/ pair with markup parsing left ON.)
        yield Static(
            self.presentation.label,
            markup=False,
            classes="console-canvas-card-label",
        )
        if self.presentation.error_code:
            yield Static(
                f"Revision unavailable · {self.presentation.error_code}",
                classes="console-canvas-card-error",
            )
        exact = Button(
            "Open revision",
            id=f"canvas-open-revision-{self._id_suffix}",
            classes="console-canvas-card-action",
            disabled=not self.presentation.reopenable,
        )
        if not self.presentation.reopenable:
            exact.tooltip = "This exact Canvas revision is unavailable."
        yield Horizontal(
            exact,
            Button(
                "Follow latest",
                id=f"canvas-follow-latest-{self._id_suffix}",
                classes="console-canvas-card-action",
            ),
            classes="console-canvas-card-actions",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == f"canvas-open-revision-{self._id_suffix}":
            if not self.presentation.reopenable:
                return
            follow_latest = False
            revision_id = self.presentation.revision_id
        elif event.button.id == f"canvas-follow-latest-{self._id_suffix}":
            follow_latest = True
            revision_id = None
        else:
            return
        event.stop()
        self.post_message(
            ConsoleCanvasCardOpenRequested(
                session_id=self.session_id,
                canvas_id=self.presentation.canvas_id,
                revision_id=revision_id,
                follow_latest=follow_latest,
            )
        )
