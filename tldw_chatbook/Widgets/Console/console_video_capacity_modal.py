"""I/O-free Console choices for a generated video outside managed storage."""

from __future__ import annotations

from functools import partial
from typing import Literal

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.Widgets.cancel_confirmation_dialog import (
    CancelConfirmationDialog,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

CapacityReason = Literal["over_capacity", "store_failure"]
CapacityAction = Literal["keep", "save_external", "discard"]


def _format_bytes(size_bytes: int) -> str:
    """Return a compact binary-unit size for the modal copy."""
    mib = size_bytes / (1024 * 1024)
    return f"{mib:.1f} MiB"


async def confirm_quit_discarding_generated_video(screen: ModalScreen) -> bool:
    """Ask whether quitting may discard a generated video still awaiting a choice.

    The one quit prompt for every screen of the generated-video choice: the
    capacity modal itself, and (TASK-33622.15) its Save-to-disk picker and
    that picker's Replace / Destination-changed confirmations, which open
    after the capacity modal has closed. Must run inside a worker; the app's
    quit flow is one.

    Args:
        screen: The open screen of that choice.

    Returns:
        True to let the quit proceed; False to stay on that screen.
    """
    from tldw_chatbook.Widgets.confirmation_dialog import (
        confirm_quit_discarding_edits,
    )

    return await confirm_quit_discarding_edits(
        screen,
        "Quitting discards this generated video. The generated result "
        "will be lost and cannot be recovered.",
        title="Discard generated video and quit?",
        cancel_label="Stay",
    )


class ConsoleVideoCapacityModal(SafeModalDismissMixin, ModalScreen[CapacityAction]):
    """Ask where to put a generated video that is not in the managed store."""

    DEFAULT_CSS = """
    ConsoleVideoCapacityModal {
        align: center middle;
    }

    #video-capacity-dialog {
        width: 76;
        max-width: 100%;
        height: auto;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #video-capacity-summary,
    #video-capacity-guidance {
        width: 100%;
        height: auto;
    }

    #video-capacity-summary {
        margin: 1 0 0 0;
    }

    #video-capacity-guidance {
        color: $text-muted;
        margin: 1 0;
    }

    #video-capacity-actions {
        width: 100%;
        height: 3;
        align-horizontal: center;
    }

    #video-capacity-actions Button {
        width: auto;
        min-width: 10;
        height: 3;
        margin: 0 1;
    }
    """

    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]
    SAFE_MODAL_CONTENT = "#video-capacity-dialog"

    def __init__(
        self,
        *,
        reason: CapacityReason,
        size_bytes: int,
        max_bytes: int,
        evicted_count: int | None = None,
    ) -> None:
        """Initialize the modal from safe, display-only capacity facts.

        Args:
            reason: Why the result remains outside managed storage.
            size_bytes: Size of the generated payload.
            max_bytes: Configured managed-store capacity.
            evicted_count: Optional count of existing cached videos that
                keeping this video will evict from managed storage.
        """
        if reason not in ("over_capacity", "store_failure"):
            raise ValueError("Unsupported generated-video storage reason.")
        if evicted_count is not None and (
            isinstance(evicted_count, bool) or evicted_count < 0
        ):
            raise ValueError("Evicted video count must be non-negative.")
        super().__init__()
        self._reason = reason
        self._size_bytes = size_bytes
        self._max_bytes = max_bytes
        self._evicted_count = evicted_count
        self._discard_confirmation_open = False
        self._discard_confirmation_guard: CancelConfirmationDialog | None = None
        self._discard_confirmation_generation: int | None = None

    def compose(self) -> ComposeResult:
        """Compose the reason-specific copy and three terminal actions."""
        summary = (
            "Generated size: "
            f"{_format_bytes(self._size_bytes)} · Configured capacity: "
            f"{_format_bytes(self._max_bytes)}"
        )
        if self._reason == "over_capacity":
            if self._evicted_count == 0:
                summary = (
                    f"Generated size: {_format_bytes(self._size_bytes)} · "
                    f"Capacity: {_format_bytes(self._max_bytes)} · "
                    "Evicts: none"
                )
                guidance = (
                    "This generated video exceeds capacity. No other cached "
                    "videos will be evicted; keep it here, save to disk, or "
                    "discard."
                )
                keep_label: str | Text = "Keep here"
            elif self._evicted_count is not None:
                noun = "video" if self._evicted_count == 1 else "videos"
                summary = (
                    f"Generated size: {_format_bytes(self._size_bytes)} · "
                    f"Capacity: {_format_bytes(self._max_bytes)} · "
                    f"Evicts: {self._evicted_count} {noun}"
                )
                guidance = (
                    f"This generated video exceeds capacity. Keeping it evicts "
                    f"{self._evicted_count} cached {noun}; save to disk or discard."
                )
                keep_label = Text(f"Keep here (evicts {self._evicted_count})")
            else:
                guidance = (
                    "This generated video exceeds capacity. Keeping it removes "
                    "all other cached videos; save to disk or discard."
                )
                keep_label = "Keep here (remove other videos)"
            keep_variant = "default"
            save_variant = "primary"
        else:
            guidance = (
                "This generated video could not be stored here. Retry, save it to "
                "disk, or discard it."
            )
            keep_label = "Retry"
            keep_variant = "primary"
            save_variant = "default"

        with Vertical(id="video-capacity-dialog"):
            yield Static(
                "Generated video", classes="console-modal-header", markup=False
            )
            yield Static(
                summary,
                id="video-capacity-summary",
                markup=False,
            )
            yield Static(
                guidance,
                id="video-capacity-guidance",
                markup=False,
            )
            with Horizontal(id="video-capacity-actions"):
                yield Button(
                    keep_label,
                    id="video-capacity-keep",
                    variant=keep_variant,
                )
                yield Button(
                    "Save to disk",
                    id="video-capacity-save",
                    variant=save_variant,
                )
                yield Button("Discard", id="video-capacity-discard")

    def on_mount(self) -> None:
        """Focus the safest reason-specific default action."""
        self._discard_confirmation_open = False
        self._discard_confirmation_guard = None
        self._discard_confirmation_generation = None
        self._focus_safe_default()

    def _focus_safe_default(self) -> None:
        """Focus the safest action for the current storage failure."""
        button_id = (
            "video-capacity-save"
            if self._reason == "over_capacity"
            else "video-capacity-keep"
        )
        self.query_one(f"#{button_id}", Button).focus()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        """Require explicit confirmation before a generic discard request."""
        del source
        if (
            self._discard_confirmation_open
            or not self.is_mounted
            or self.app.screen is not self
        ):
            return
        generation = self._safe_mount_generation
        guard = CancelConfirmationDialog(
            title="Discard generated video?",
            message=(
                "Discard this generated video? The generated result will be "
                "lost and cannot be recovered."
            ),
            confirm_text="Discard",
            cancel_text="Continue",
        )
        if not self.is_mounted or self.app.screen is not self:
            return
        self._discard_confirmation_open = True
        self._discard_confirmation_guard = guard
        self._discard_confirmation_generation = generation
        self.app.push_screen(
            guard,
            callback=partial(
                self._apply_discard_confirmation,
                generation=generation,
                guard=guard,
            ),
        )

    async def confirm_quit(self) -> bool:
        """Ask before Ctrl+Q discards the generated video (TASK-33622.10).

        Ctrl+Q is a priority binding, so the quit flow consults this modal
        while it is open. The video exists only while this choice is pending,
        and Escape already asks before discarding it
        (``_perform_safe_cancel``), so quitting always asks the same.

        Returns:
            True to let the quit proceed; False to stay on this choice.
        """
        return await confirm_quit_discarding_generated_video(self)

    def _apply_discard_confirmation(
        self,
        confirmed: bool | None,
        *,
        generation: int,
        guard: CancelConfirmationDialog,
    ) -> None:
        """Apply only an explicit confirmation as a discard action."""
        if (
            not self.is_mounted
            or self.app.screen is not self
            or self._safe_mount_generation != generation
            or self._discard_confirmation_generation != generation
            or self._discard_confirmation_guard is not guard
        ):
            return
        self._discard_confirmation_open = False
        self._discard_confirmation_guard = None
        self._discard_confirmation_generation = None
        if confirmed is True:
            self.dismiss_safe_once("discard")
            return
        if self.is_mounted and self.app.screen is self:
            self.call_after_refresh(self._focus_safe_default)

    @on(Button.Pressed, "#video-capacity-keep")
    def _keep(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss("keep")

    @on(Button.Pressed, "#video-capacity-save")
    def _save_external(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss("save_external")

    @on(Button.Pressed, "#video-capacity-discard")
    async def _discard(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")
