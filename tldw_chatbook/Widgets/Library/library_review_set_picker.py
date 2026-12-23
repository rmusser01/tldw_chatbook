"""The Library review-set picker dialog (task-28243).

A dumb modal: it renders pre-computed ``(set_id, name, progress_label,
active)`` rows -- built by ``review_set_state.build_picker_rows`` in the
screen's worker -- and dismisses with one ``(action, set_id)`` decision:
``(PICKER_OPEN, id)`` to resume/switch, ``(PICKER_DISMISS, id)`` to
soft-delete, or ``None`` on cancel. All service and liveness work stays in
the screen.
"""

from __future__ import annotations

from collections.abc import Sequence

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_CHOICE_ACTIVE_MARKER,
    library_disabled_action_label,
)
from tldw_chatbook.Library.review_set_state import (
    READ_LATER_EMPTY_REASON,
    read_later_entry_label,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

PICKER_OPEN = "open"
"""Decision action: activate the chosen set and resume at its cursor."""

PICKER_DISMISS = "dismiss"
"""Decision action: soft-delete the chosen set."""

PICKER_READ_LATER = "read_later"
"""Decision action: build a new set from the read-later queue (task-28244)."""

PickerDecision = tuple[str, str] | None
"""``(PICKER_OPEN, set_id)`` | ``(PICKER_DISMISS, set_id)`` |
``(PICKER_READ_LATER, "")`` | ``None``."""


class LibraryReviewSetPickerDialog(
    SafeModalDismissMixin, ModalScreen[PickerDecision]
):
    """List saved review sets with resume-or-dismiss actions per row."""

    BINDINGS = (Binding("escape", "request_safe_cancel", "Cancel", show=False),)
    SAFE_MODAL_CONTENT = "#library-review-set-picker-dialog"

    BUNDLED_CSS = """
    LibraryReviewSetPickerDialog { align: center middle; }
    /* ID subject, not `... > Vertical`: an ancestor-scoped bare-type rule
     * would trip the CSS fast-path ratchet (275 > 274, UI latency CI). */
    #library-review-set-picker-dialog {
        width: 72; max-width: 96%; max-height: 90%; height: auto; padding: 1 1;
        border: tall $accent; background: $surface;
    }
    #library-review-set-picker-rows { height: auto; max-height: 20; }
    .library-review-set-row { height: auto; }
    .library-review-set-open { width: 1fr; }
    #library-review-set-picker-actions { height: auto; align-horizontal: right; }
    """

    def __init__(
        self,
        rows: Sequence[tuple[str, str, str, bool]],
        *,
        read_later_count: int | None = None,
    ) -> None:
        """Hold the pre-computed picker rows for compose.

        Args:
            rows: ``(set_id, name, progress_label, active)`` per saved set, in
                display order. Names derive from user input and are rendered
                as literal text (never markup).
            read_later_count: How many items are saved for later, shown on
                the "Review read-later (N)" action (TASK-34000.36 L-34).
                ``0`` disables the action and puts its reason above it;
                ``None`` (no counter answered) keeps the plain label.
        """
        super().__init__()
        self._rows = tuple(rows)
        self._read_later_count = read_later_count

    def compose(self) -> ComposeResult:
        """Render the title, the scrollable set rows, and the Close action.

        The rows live in their own scrolling region so a long saved-set list
        cannot push lower rows or the Close action past the dialog's height
        cap (Qodo #2337).

        Returns:
            ComposeResult for the dialog.
        """
        with Vertical(id="library-review-set-picker-dialog"):
            yield Static(
                "Review sets",
                id="library-review-set-picker-title",
                classes="destination-section",
            )
            if not self._rows:
                yield Static(
                    "No saved review sets. Use “Review these” on the "
                    "media list to start one.",
                    id="library-review-set-picker-empty",
                )
            with VerticalScroll(id="library-review-set-picker-rows"):
                for index, (set_id, name, progress, active) in enumerate(
                    self._rows
                ):
                    marker = (
                        f"{LIBRARY_CHOICE_ACTIVE_MARKER} " if active else ""
                    )
                    with Horizontal(classes="library-review-set-row"):
                        open_button = Button(
                            Text(f"{marker}{name} — {progress}"),
                            id=f"library-review-set-open-{index}",
                            classes="library-review-set-open",
                            compact=True,
                        )
                        open_button.review_set_id = set_id
                        yield open_button
                        dismiss_button = Button(
                            "Dismiss",
                            id=f"library-review-set-dismiss-{index}",
                            classes="library-review-set-dismiss",
                            compact=True,
                        )
                        dismiss_button.review_set_id = set_id
                        yield dismiss_button
            read_later_empty = self._read_later_count == 0
            if read_later_empty:
                yield Static(
                    READ_LATER_EMPTY_REASON,
                    id="library-review-set-picker-read-later-reason",
                    classes="library-disabled-reason",
                    markup=False,
                )
            with Horizontal(id="library-review-set-picker-actions"):
                yield Button(
                    Text(
                        library_disabled_action_label(
                            read_later_entry_label(self._read_later_count),
                            read_later_empty,
                        )
                    ),
                    id="library-review-set-picker-read-later",
                    compact=True,
                    disabled=read_later_empty,
                    tooltip="Build a review set from your read-later queue.",
                )
                yield Button("Close", id="library-review-set-picker-close", compact=True)

    def on_resize(self, event: events.Resize) -> None:
        """Fit the set list to the room left, on first layout and every resize.

        The screen's first layout sends a ``Resize`` as well, so this one
        hook covers opening the picker and changing the terminal's size.

        Args:
            event: The screen's resize event.
        """
        self.call_after_refresh(self._fit_rows_to_space_left)

    def _fit_rows_to_space_left(self) -> None:
        """Cap the set list at the room the dialog has left for it.

        TASK-34000.36 L-34 fix round 1: the dialog is capped at ``max-height:
        80%``, but an ``auto``-height child never shrinks to fit that cap, so
        a long list under its fixed 20-row ceiling pushed the actions row
        (Review read-later, Close) out of the dialog -- two rows sooner once
        the empty-queue reason line was added. The list now gets the dialog's
        resolved ceiling less its border and padding and every other child,
        bounded by the stylesheet's own ceiling, so the actions row always
        paints and the list scrolls instead. A short list keeps its natural
        height: this lowers a cap and never sets a height. CSS cannot say
        "the space left" here (``1fr`` fills the dialog even for one row,
        and ``max-height: 1fr`` ignores the siblings), hence the measurement.
        """
        try:
            dialog = self.query_one("#library-review-set-picker-dialog", Vertical)
            rows = self.query_one("#library-review-set-picker-rows", VerticalScroll)
        except NoMatches:
            return
        dialog_ceiling = dialog.styles.max_height
        rows_ceiling = rows.styles.base.max_height
        if dialog_ceiling is None or rows_ceiling is None:
            return
        others = sum(
            child.outer_size.height for child in dialog.children if child is not rows
        )
        space_left = (
            int(dialog_ceiling.resolve(self.size, self.app.size))
            - dialog.styles.gutter.height
            - others
        )
        ceiling = int(rows_ceiling.resolve(self.size, self.app.size))
        # Textual's setter refreshes only when the rule actually changes.
        rows.styles.max_height = max(1, min(ceiling, space_left))

    @on(Button.Pressed, ".library-review-set-open")
    def _open(self, event: Button.Pressed) -> None:
        """Dismiss with the open decision for the pressed row's set.

        Args:
            event: The row's open Button press.
        """
        event.stop()
        self.dismiss((PICKER_OPEN, str(event.button.review_set_id)))

    @on(Button.Pressed, ".library-review-set-dismiss")
    def _dismiss_set(self, event: Button.Pressed) -> None:
        """Dismiss with the soft-delete decision for the pressed row's set.

        Args:
            event: The row's Dismiss Button press.
        """
        event.stop()
        self.dismiss((PICKER_DISMISS, str(event.button.review_set_id)))

    @on(Button.Pressed, "#library-review-set-picker-read-later")
    def _read_later(self, event: Button.Pressed) -> None:
        """Dismiss with the build-from-read-later decision (task-28244).

        Args:
            event: The "Review read-later" Button press.
        """
        event.stop()
        self.dismiss((PICKER_READ_LATER, ""))

    @on(Button.Pressed, "#library-review-set-picker-close")
    async def _close(self, event: Button.Pressed) -> None:
        """Cancel the picker without a decision.

        Args:
            event: The Close Button press.
        """
        event.stop()
        await self.request_safe_cancel(source="visible")
