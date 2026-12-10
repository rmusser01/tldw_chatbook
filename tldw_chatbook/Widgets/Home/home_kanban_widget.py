"""Home screen Kanban column widget and board/column picker modal (Task 7).

Kept strictly lightweight (no top-level imports of ``Kanban_Interop``,
``tldw_api``, or ``LocalKanbanService``) to protect Home boot budget (ADR-097).
All dynamic text is rendered with ``markup=False``, ``rich.text.Text``, or
``escape_markup``, and all CSS rules use ``$ds-*`` tokens consolidated through
``BUNDLED_CSS`` (ADR-150 / ADR-161).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rich.markup import escape as escape_markup
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Select, Static

from tldw_chatbook.Home.home_kanban_state import (
    HomeKanbanCardSummary,
    HomeKanbanColumnState,
    HomeKanbanPreferences,
    coerce_home_kanban_preferences,
    pick_default_column_name,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

_MAX_HOME_KANBAN_CARD_TITLE = 44
HOME_KANBAN_PICKER_MAX_OPTIONS: tuple[int, ...] = (5, 8, 12, 20)
HOME_KANBAN_EMPTY_BOARDS_COPY = (
    "No Kanban boards available yet — open Kanban (F9) to create one or add a "
    "Backlog.md folder."
)

_DEFAULT_STATUS_COPY: dict[str, str] = {
    "loading": "Loading Kanban column…",
    "empty": "No cards in this column.",
    "unconfigured": "No Kanban column selected. Choose Select to pin one here.",
    "unavailable": "Kanban board is currently unavailable.",
}


def _truncate_card_title(title: str, max_length: int = _MAX_HOME_KANBAN_CARD_TITLE) -> str:
    """Return a single-line truncated card title safe for narrow Home panels."""
    cleaned = " ".join(str(title).split())
    if len(cleaned) <= max_length:
        return cleaned
    return f"{cleaned[: max_length - 3].rstrip()}..."


def _format_card_label(card: HomeKanbanCardSummary) -> Text:
    """Format a card button label as literal ``rich.text.Text`` (markup-safe)."""
    line_parts: list[str] = []
    display_id = str(card.display_id or "").strip()
    if display_id:
        line_parts.append(display_id)
    priority = str(card.priority or "").strip()
    if priority:
        line_parts.append(f"[{priority}]")
    title = _truncate_card_title(card.title)
    if title:
        line_parts.append(title)
    first_line = " ".join(line_parts) if line_parts else str(card.card_id)

    meta_parts: list[str] = []
    due_date = str(card.due_date or "").strip()
    if due_date:
        meta_parts.append(due_date)
    if card.checklist_total > 0:
        meta_parts.append(f"[✓ {card.checklist_done}/{card.checklist_total}]")
    if meta_parts:
        return Text(f"{first_line}\n  {' · '.join(meta_parts)}")
    return Text(first_line)


class HomeKanbanCardSelected(Message):
    """Posted when the user activates a card row inside ``HomeKanbanColumnWidget``."""

    def __init__(self, board_key: str, column_name: str, card_id: str) -> None:
        super().__init__()
        self.board_key = board_key
        self.column_name = column_name
        self.card_id = card_id


class HomeKanbanConfigureRequested(Message):
    """Posted when the user clicks Select to configure the Home Kanban column."""


class HomeKanbanOpenBoardRequested(Message):
    """Posted when the user clicks Open to jump to the Kanban board."""

    def __init__(self, board_key: str, column_name: str) -> None:
        super().__init__()
        self.board_key = board_key
        self.column_name = column_name


class HomeKanbanColumnWidget(RecomposeCaptureGuard, Vertical):
    """Compact Home panel displaying one configured Kanban column."""

    BUNDLED_CSS = """
    HomeKanbanColumnWidget {
        height: $ds-height-auto;
        border-top: solid $ds-column-line;
        padding: $ds-space-1 $ds-space-1 $ds-space-0 $ds-space-1;
        margin-top: $ds-space-1;
        background: $ds-surface-panel;
    }
    .home-kanban-header {
        width: $ds-width-full;
        height: $ds-height-auto;
        margin-bottom: $ds-space-1;
    }
    #home-kanban-title {
        width: $ds-width-full;
        min-width: $ds-size-0;
        height: $ds-height-auto;
        color: $ds-text-primary;
        text-style: $ds-text-strong;
    }
    .home-kanban-header-actions {
        width: $ds-width-full;
        height: $ds-home-control-button-height;
        min-height: $ds-home-control-button-height;
        align: left middle;
    }
    .home-kanban-header-btn {
        width: $ds-width-auto;
        min-width: $ds-size-0;
        height: $ds-home-control-button-height;
        min-height: $ds-home-control-button-height;
        margin: $ds-space-0 $ds-space-inline $ds-space-0 $ds-space-0;
        padding: $ds-space-0 $ds-space-1;
        border: none;
        background: $ds-surface-raised;
        color: $ds-text-primary;
    }
    .home-kanban-header-btn:hover {
        background: $ds-hover-bg;
        color: $ds-hover-fg;
    }
    .home-kanban-header-btn:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
    }
    .home-kanban-card-row {
        width: $ds-width-full;
        min-width: $ds-size-0;
        height: $ds-height-auto;
        min-height: $ds-size-1;
        margin: $ds-space-0 $ds-space-0 $ds-space-1 $ds-space-0;
        padding: $ds-space-0 $ds-space-1;
        text-align: left;
        content-align: left middle;
        border: none;
        background: $ds-surface-raised;
        color: $ds-text-primary;
    }
    .home-kanban-card-row:hover {
        background: $ds-hover-bg;
        color: $ds-hover-fg;
    }
    .home-kanban-card-row:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        state: HomeKanbanColumnState | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._state: HomeKanbanColumnState = (
            state if state is not None else HomeKanbanColumnState()
        )

    @property
    def state(self) -> HomeKanbanColumnState:
        """Current rendered ``HomeKanbanColumnState``."""
        return self._state

    def sync_state(self, state: HomeKanbanColumnState) -> None:
        """Update the widget state, skipping recompose when unchanged.

        Args:
            state: New immutable column state.
        """
        if state == self._state:
            return
        self._state = state
        self.refresh(recompose=True)

    def _header_title(self) -> str:
        if (
            self._state.status in ("ready", "empty")
            and self._state.board_name
            and self._state.column_name
        ):
            return (
                f"{self._state.board_name} · "
                f"{self._state.column_name} ({self._state.total_count})"
            )
        return "Kanban"

    def compose(self) -> ComposeResult:
        """Render header actions and either card rows or status copy."""
        with Vertical(classes="home-kanban-header"):
            yield Static(
                self._header_title(),
                id="home-kanban-title",
                markup=False,
            )
            with Horizontal(classes="home-kanban-header-actions"):
                yield Button(
                    "Select",
                    id="home-kanban-configure",
                    classes="home-kanban-header-btn",
                    compact=True,
                )
                yield Button(
                    "Open",
                    id="home-kanban-open-board",
                    classes="home-kanban-header-btn",
                    compact=True,
                )

        if self._state.status == "ready" and self._state.cards:
            for idx, card in enumerate(self._state.cards):
                button = Button(
                    _format_card_label(card),
                    id=f"home-kanban-card-{idx}",
                    classes="home-kanban-card-row",
                    compact=True,
                )
                button.card_id = card.card_id
                if card.title:
                    button.tooltip = escape_markup(card.title)
                yield button
            overflow = self._state.total_count - len(self._state.cards)
            if overflow > 0:
                yield Static(
                    f"+{overflow} more in Kanban",
                    id="home-kanban-more-hint",
                    classes="home-rail-empty-copy",
                    markup=False,
                )
            return

        default_copy = _DEFAULT_STATUS_COPY.get(
            self._state.status,
            _DEFAULT_STATUS_COPY["empty"],
        )
        yield Static(
            self._state.message or default_copy,
            id="home-kanban-empty-copy",
            classes="home-rail-empty-copy",
            markup=False,
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Stop all internal button presses and emit typed widget messages."""
        event.stop()
        button_id = event.button.id or ""
        if button_id == "home-kanban-configure":
            self.post_message(HomeKanbanConfigureRequested())
            return
        if button_id == "home-kanban-open-board":
            self.post_message(
                HomeKanbanOpenBoardRequested(
                    self._state.board_key,
                    self._state.column_name,
                )
            )
            return
        if button_id.startswith("home-kanban-card-"):
            card_id = str(getattr(event.button, "card_id", "") or "")
            if card_id:
                self.post_message(
                    HomeKanbanCardSelected(
                        self._state.board_key,
                        self._state.column_name,
                        card_id,
                    )
                )


@dataclass(frozen=True)
class HomeKanbanBoardOption:
    """Selectable Kanban board entry for ``HomeKanbanPickerModal``."""

    board_key: str
    label: str


class HomeKanbanPickerModal(
    SafeModalDismissMixin, ModalScreen[HomeKanbanPreferences | None]
):
    """Modal for choosing the Home Kanban board, column, and visible card cap."""

    SAFE_MODAL_CONTENT = "#home-kanban-picker-dialog"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    BUNDLED_CSS = """
    HomeKanbanPickerModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #home-kanban-picker-dialog {
        width: $ds-size-64;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-28;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #home-kanban-picker-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #home-kanban-picker-empty {
        height: $ds-height-auto;
        color: $ds-text-muted;
        margin-bottom: $ds-space-1;
    }
    #home-kanban-picker-status {
        height: $ds-height-auto;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }
    #home-kanban-picker-actions {
        margin-top: $ds-space-stack;
    }
    #home-kanban-picker-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        *,
        boards: Sequence[HomeKanbanBoardOption],
        current: HomeKanbanPreferences,
        load_columns: Callable[[str], Awaitable[tuple[str, ...]]],
    ) -> None:
        super().__init__()
        self._boards: tuple[HomeKanbanBoardOption, ...] = tuple(boards)
        self._current = coerce_home_kanban_preferences(
            {
                "board_key": current.board_key,
                "column_name": current.column_name,
                "max_items": current.max_items,
            }
        )
        self._load_columns = load_columns
        self._initial_board_key = self._resolve_initial_board_key()
        self._active_board_key = self._initial_board_key
        self._columns_request_seq = 0
        self._loaded_columns: tuple[str, ...] = ()
        self._loading_columns = False

    def _resolve_initial_board_key(self) -> str:
        if not self._boards:
            return ""
        known_keys = {board.board_key for board in self._boards}
        if self._current.board_key in known_keys:
            return self._current.board_key
        return self._boards[0].board_key

    def _max_item_options(self) -> tuple[list[tuple[Text, int]], int]:
        values = list(HOME_KANBAN_PICKER_MAX_OPTIONS)
        initial = self._current.max_items
        if initial not in values:
            values.append(initial)
            values.sort()
        return [(Text(str(count)), count) for count in values], initial

    def compose(self) -> ComposeResult:
        """Build the picker dialog with cascading board/column selects."""
        with Vertical(id="home-kanban-picker-dialog"):
            yield Static(
                "Home Kanban Column",
                id="home-kanban-picker-title",
                classes="dialog-title",
                markup=False,
            )
            if not self._boards:
                with VerticalScroll(id="home-kanban-picker-body"):
                    yield Static(
                        HOME_KANBAN_EMPTY_BOARDS_COPY,
                        id="home-kanban-picker-empty",
                        markup=False,
                    )
            else:
                board_options = [
                    (Text(board.label), board.board_key) for board in self._boards
                ]
                max_options, initial_max = self._max_item_options()
                with VerticalScroll(id="home-kanban-picker-body"):
                    with Vertical(classes="form-row"):
                        yield Label("Board", classes="form-label", markup=False)
                        yield Select(
                            board_options,
                            value=self._initial_board_key,
                            allow_blank=False,
                            id="home-kanban-picker-board",
                            classes="form-select",
                        )
                    with Vertical(classes="form-row"):
                        yield Label("Column", classes="form-label", markup=False)
                        yield Select(
                            [],
                            prompt="Loading columns…",
                            allow_blank=True,
                            disabled=True,
                            id="home-kanban-picker-column",
                            classes="form-select",
                        )
                    with Vertical(classes="form-row"):
                        yield Label("Max items", classes="form-label", markup=False)
                        yield Select(
                            max_options,
                            value=initial_max,
                            allow_blank=False,
                            id="home-kanban-picker-max",
                            classes="form-select",
                        )
                yield Static(
                    "",
                    id="home-kanban-picker-status",
                    markup=False,
                )
            with Horizontal(
                id="home-kanban-picker-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Cancel", id="home-kanban-picker-cancel")
                yield Button(
                    "Save",
                    id="home-kanban-picker-save",
                    variant="primary",
                    disabled=True,
                )

    def on_mount(self) -> None:
        """Start loading columns for the initial board or focus Cancel when empty."""
        super().on_mount()
        if not self._boards:
            self.query_one("#home-kanban-picker-cancel", Button).focus()
            return
        self.query_one("#home-kanban-picker-board", Select).focus()
        self._start_column_load(self._initial_board_key)

    def _set_status(self, message: str) -> None:
        if not self._boards or not self.is_mounted:
            return
        self.query_one("#home-kanban-picker-status", Static).update(message)

    def _start_column_load(self, board_key: str) -> None:
        self._columns_request_seq += 1
        request_seq = self._columns_request_seq
        self._loading_columns = True
        self._loaded_columns = ()

        if self.is_mounted and self._boards:
            column_select = self.query_one("#home-kanban-picker-column", Select)
            column_select.disabled = True
            column_select.set_options([])
            self.query_one("#home-kanban-picker-save", Button).disabled = True
            self._set_status("")

        self.run_worker(
            self._load_columns_worker(board_key, request_seq),
            name="home-kanban-picker-columns",
            group="home-kanban-picker-columns",
            exclusive=True,
        )

    async def _load_columns_worker(self, board_key: str, request_seq: int) -> None:
        try:
            raw_columns = await self._load_columns(board_key)
        except Exception as exc:
            if request_seq != self._columns_request_seq or not self.is_mounted:
                return
            self._loading_columns = False
            self._loaded_columns = ()
            column_select = self.query_one("#home-kanban-picker-column", Select)
            column_select.set_options([])
            column_select.disabled = True
            self.query_one("#home-kanban-picker-save", Button).disabled = True
            self._set_status(f"Could not load columns: {exc}")
            return

        if request_seq != self._columns_request_seq or not self.is_mounted:
            return

        self._loading_columns = False
        cleaned: list[str] = []
        seen: set[str] = set()
        for col in raw_columns:
            if not isinstance(col, str):
                continue
            stripped = col.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                cleaned.append(stripped)

        self._loaded_columns = tuple(cleaned)
        column_select = self.query_one("#home-kanban-picker-column", Select)
        save_button = self.query_one("#home-kanban-picker-save", Button)

        if not cleaned:
            column_select.set_options([])
            column_select.disabled = True
            save_button.disabled = True
            self._set_status("This board has no columns yet.")
            return

        if (
            board_key == self._current.board_key
            and self._current.column_name in cleaned
        ):
            selected_column = self._current.column_name
        else:
            selected_column = pick_default_column_name(cleaned)

        column_select.set_options([(Text(name), name) for name in cleaned])
        column_select.value = selected_column
        column_select.disabled = False
        save_button.disabled = False
        self._set_status("")

    @on(Select.Changed, "#home-kanban-picker-board")
    def _on_board_changed(self, event: Select.Changed) -> None:
        board_key = event.value
        if not isinstance(board_key, str) or not board_key:
            return
        if board_key == self._active_board_key:
            return
        self._active_board_key = board_key
        self._start_column_load(board_key)

    @on(Button.Pressed, "#home-kanban-picker-save")
    def _on_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._boards or self._loading_columns or not self._loaded_columns:
            return
        board_val = self.query_one("#home-kanban-picker-board", Select).value
        column_val = self.query_one("#home-kanban-picker-column", Select).value
        max_val = self.query_one("#home-kanban-picker-max", Select).value
        if not isinstance(board_val, str) or not board_val.strip():
            self._set_status("Select a board first.")
            return
        if not isinstance(column_val, str) or not column_val.strip():
            self._set_status("Select a column first.")
            return
        preferences = coerce_home_kanban_preferences(
            {
                "board_key": board_val,
                "column_name": column_val,
                "max_items": max_val,
            }
        )
        self.dismiss_safe_once(preferences)

    @on(Button.Pressed, "#home-kanban-picker-cancel")
    async def _on_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


__all__ = [
    "HOME_KANBAN_EMPTY_BOARDS_COPY",
    "HOME_KANBAN_PICKER_MAX_OPTIONS",
    "HomeKanbanBoardOption",
    "HomeKanbanCardSelected",
    "HomeKanbanColumnWidget",
    "HomeKanbanConfigureRequested",
    "HomeKanbanOpenBoardRequested",
    "HomeKanbanPickerModal",
]
