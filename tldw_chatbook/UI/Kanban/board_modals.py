"""Kanban board modal dialogs (Task 5, ADR-150 / ADR-161 / ADR-299).

All dialogs inherit ``SafeModalDismissMixin`` and ``ModalScreen`` so Escape,
backdrop clicks, and Cancel/Close buttons follow the one-shot cancellation
contract, render dynamic strings with ``markup=False`` / literal ``Text``,
and express every visual dimension through ``$ds-*`` design tokens.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ListItem, ListView, Select, Static, TextArea

from tldw_chatbook.UI.Kanban.board_models import (
    BoardCapabilities,
    BoardRef,
    CardView,
    ChecklistItemView,
)
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


def _parse_csv(raw: str) -> tuple[str, ...]:
    """Split a comma-separated string into stripped non-empty items."""
    seen: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _format_board_badge(board: BoardRef) -> str:
    """Format literal source and read-only badges for a board entry."""
    if board.source_kind == "local":
        source_badge = "Local"
    elif board.origin == "workspace":
        source_badge = "Backlog.md · Workspace"
    else:
        source_badge = "Backlog.md"
    if board.read_only:
        return f"{source_badge} · RO"
    return source_badge


@dataclass(frozen=True)
class CardEditorResult:
    """Validated form payload emitted by ``CardEditorModal``."""

    title: str
    status: str
    priority: str | None
    clear_priority: bool
    labels: tuple[str, ...]
    due_date: str | None
    clear_due_date: bool
    assignees: tuple[str, ...]
    milestone: str | None
    clear_milestone: bool
    description: str


class CardEditorModal(SafeModalDismissMixin, ModalScreen[CardEditorResult | None]):
    """Create or edit a Kanban card with source-aware optional inputs."""

    SAFE_MODAL_CONTENT = "#kanban-card-editor-dialog"
    AUTO_FOCUS = "#kanban-card-title-input"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    BUNDLED_CSS = """
    CardEditorModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #kanban-card-editor-dialog {
        width: $ds-size-84;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-40;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #kanban-card-editor-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #kanban-card-labels-hint {
        height: $ds-height-auto;
        color: $ds-text-muted;
        margin-bottom: $ds-space-stack;
    }
    #kanban-card-editor-error {
        height: $ds-height-auto;
        min-height: $ds-size-1;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }
    #kanban-card-editor-actions {
        margin-top: $ds-space-stack;
    }
    #kanban-card-editor-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        *,
        statuses: tuple[str, ...],
        default_status: str,
        capabilities: BoardCapabilities,
        available_priorities: tuple[str, ...],
        available_labels: tuple[str, ...] = (),
        card: CardView | None = None,
    ) -> None:
        super().__init__()
        self._statuses = tuple(statuses)
        self._default_status = default_status
        self._capabilities = capabilities
        self._available_priorities = tuple(available_priorities)
        self._available_labels = tuple(available_labels)
        self._card = card

    def _effective_status_options(self) -> tuple[list[tuple[Text, str]], str]:
        ordered: list[str] = list(self._statuses)
        initial = self._card.status if self._card is not None else self._default_status
        if initial and initial not in ordered:
            ordered.append(initial)
        if not ordered:
            ordered.append(initial or "To Do")
        if not initial:
            initial = ordered[0]
        return [(Text(status), status) for status in ordered], initial

    def _effective_priority_options(self) -> tuple[list[tuple[Text, str]], str]:
        ordered: list[str] = list(self._available_priorities)
        initial = ""
        if self._card is not None and self._card.priority:
            raw = self._card.priority.strip()
            if raw in ordered:
                initial = raw
            else:
                lower_map = {item.casefold(): item for item in ordered}
                matched = lower_map.get(raw.casefold())
                if matched is not None:
                    initial = matched
                else:
                    ordered.append(raw)
                    initial = raw
        options: list[tuple[Text, str]] = [(Text("None"), "")]
        options.extend((Text(priority), priority) for priority in ordered)
        return options, initial

    def compose(self) -> ComposeResult:
        card = self._card
        caps = self._capabilities
        dialog_title = (
            f"Edit {card.display_id}"
            if card is not None
            else f"New card in {self._default_status}"
        )
        status_options, initial_status = self._effective_status_options()
        priority_options, initial_priority = self._effective_priority_options()

        with Vertical(id="kanban-card-editor-dialog", classes="ds-panel"):
            yield Static(
                dialog_title,
                id="kanban-card-editor-title",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(id="kanban-card-editor-body"):
                with Vertical(classes="form-row"):
                    yield Label("Title", classes="form-label", markup=False)
                    yield Input(
                        value=card.title if card is not None else "",
                        placeholder="Card title",
                        id="kanban-card-title-input",
                        classes="form-input",
                    )

                with Vertical(classes="form-row"):
                    yield Label("Column", classes="form-label", markup=False)
                    yield Select(
                        status_options,
                        value=initial_status,
                        allow_blank=False,
                        id="kanban-card-status-select",
                        classes="form-select",
                    )

                with Vertical(classes="form-row"):
                    yield Label("Priority", classes="form-label", markup=False)
                    yield Select(
                        priority_options,
                        value=initial_priority,
                        allow_blank=False,
                        id="kanban-card-priority-select",
                        classes="form-select",
                    )

                with Vertical(classes="form-row"):
                    yield Label("Labels", classes="form-label", markup=False)
                    yield Input(
                        value=", ".join(card.labels) if card is not None else "",
                        placeholder="comma-separated labels",
                        id="kanban-card-labels-input",
                        classes="form-input",
                    )
                    if self._available_labels:
                        yield Static(
                            f"Available labels: {', '.join(self._available_labels)}",
                            id="kanban-card-labels-hint",
                            classes="ds-text-muted",
                            markup=False,
                        )

                if caps.can_edit_due_date:
                    with Vertical(classes="form-row"):
                        yield Label("Due date", classes="form-label", markup=False)
                        yield Input(
                            value=(card.due_date or "") if card is not None else "",
                            placeholder="YYYY-MM-DD",
                            id="kanban-card-due-input",
                            classes="form-input",
                        )

                if caps.can_edit_assignees:
                    with Vertical(classes="form-row"):
                        yield Label("Assignees", classes="form-label", markup=False)
                        yield Input(
                            value=", ".join(card.assignees) if card is not None else "",
                            placeholder="comma-separated assignees",
                            id="kanban-card-assignees-input",
                            classes="form-input",
                        )

                if caps.can_edit_milestone:
                    with Vertical(classes="form-row"):
                        yield Label("Milestone", classes="form-label", markup=False)
                        yield Input(
                            value=(card.milestone or "") if card is not None else "",
                            placeholder="Milestone",
                            id="kanban-card-milestone-input",
                            classes="form-input",
                        )

                with Vertical(classes="form-row"):
                    yield Label("Description", classes="form-label", markup=False)
                    yield TextArea(
                        text=card.description if card is not None else "",
                        id="kanban-card-description-input",
                        classes="form-textarea",
                    )

            yield Static(
                "",
                id="kanban-card-editor-error",
                classes="ds-text-error",
                markup=False,
            )
            with Horizontal(
                id="kanban-card-editor-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Cancel", id="kanban-card-cancel")
                yield Button(
                    "Save" if card is not None else "Create",
                    id="kanban-card-save",
                    variant="primary",
                )

    def on_mount(self) -> None:
        super().on_mount()
        self.query_one("#kanban-card-title-input", Input).focus()

    def _set_error(self, message: str) -> None:
        self.query_one("#kanban-card-editor-error", Static).update(message)

    def _submit(self) -> None:
        title_input = self.query_one("#kanban-card-title-input", Input)
        title = title_input.value.strip()
        if not title:
            self._set_error("Title is required.")
            title_input.focus()
            return

        status_val = self.query_one("#kanban-card-status-select", Select).value
        status = (
            status_val
            if isinstance(status_val, str) and status_val
            else (self._card.status if self._card is not None else self._default_status)
        )

        prio_val = self.query_one("#kanban-card-priority-select", Select).value
        priority = (
            prio_val.strip()
            if isinstance(prio_val, str) and prio_val.strip()
            else None
        )
        clear_priority = bool(
            self._card is not None and self._card.priority and priority is None
        )

        labels = _parse_csv(self.query_one("#kanban-card-labels-input", Input).value)

        if self._capabilities.can_edit_due_date:
            raw_due = self.query_one("#kanban-card-due-input", Input).value.strip()
            due_date: str | None = raw_due or None
            clear_due_date = bool(
                self._card is not None and self._card.due_date and due_date is None
            )
        else:
            due_date = self._card.due_date if self._card is not None else None
            clear_due_date = False

        if self._capabilities.can_edit_assignees:
            assignees = _parse_csv(
                self.query_one("#kanban-card-assignees-input", Input).value
            )
        else:
            assignees = self._card.assignees if self._card is not None else ()

        if self._capabilities.can_edit_milestone:
            raw_milestone = self.query_one(
                "#kanban-card-milestone-input", Input
            ).value.strip()
            milestone: str | None = raw_milestone or None
            clear_milestone = bool(
                self._card is not None and self._card.milestone and milestone is None
            )
        else:
            milestone = self._card.milestone if self._card is not None else None
            clear_milestone = False

        description = self.query_one("#kanban-card-description-input", TextArea).text

        self.dismiss_safe_once(
            CardEditorResult(
                title=title,
                status=status,
                priority=priority,
                clear_priority=clear_priority,
                labels=labels,
                due_date=due_date,
                clear_due_date=clear_due_date,
                assignees=assignees,
                milestone=milestone,
                clear_milestone=clear_milestone,
                description=description,
            )
        )

    @on(Input.Changed, "#kanban-card-title-input")
    def _clear_title_error(self, event: Input.Changed) -> None:
        if event.value.strip():
            self._set_error("")

    @on(Input.Submitted)
    def _on_any_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#kanban-card-save")
    def _on_save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._submit()

    @on(Button.Pressed, "#kanban-card-cancel")
    async def _on_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


@dataclass(frozen=True)
class BoardSwitcherAction:
    """User action returned by ``BoardSwitcherModal``."""

    kind: Literal[
        "select",
        "create_local",
        "rename_local",
        "archive_local",
        "add_backlog",
        "remove_backlog",
    ]
    board_key: str = ""
    name: str = ""
    path: str = ""


class _BoardListItem(ListItem):
    """One board row inside ``BoardSwitcherModal``."""

    def __init__(self, board_ref: BoardRef, *, is_current: bool) -> None:
        super().__init__()
        self.board_ref = board_ref
        self._is_current = is_current

    def compose(self) -> ComposeResult:
        prefix = "* " if self._is_current else "  "
        badge = _format_board_badge(self.board_ref)
        label = f"{prefix}{self.board_ref.name}  [{badge}]"
        yield Static(label, markup=False)


class BoardSwitcherModal(
    SafeModalDismissMixin, ModalScreen[BoardSwitcherAction | None]
):
    """Switch between local and Backlog.md boards and manage board sources."""

    SAFE_MODAL_CONTENT = "#kanban-board-switcher-dialog"
    AUTO_FOCUS = "#kanban-board-list"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    BUNDLED_CSS = """
    BoardSwitcherModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #kanban-board-switcher-dialog {
        width: $ds-size-84;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-36;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #kanban-board-switcher-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #kanban-board-list {
        height: $ds-height-auto;
        max-height: $ds-size-12;
        border: solid $ds-control-edge;
        margin-bottom: $ds-space-stack;
    }
    #kanban-board-list:focus {
        border: solid $ds-focus-accent;
    }
    #kanban-board-list > ListItem.--highlight {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
    }
    #kanban-board-switcher-error {
        height: $ds-height-auto;
        min-height: $ds-size-1;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }
    #kanban-board-local-actions,
    #kanban-board-backlog-actions,
    #kanban-board-footer-actions {
        margin-top: $ds-space-stack;
        height: $ds-control-height;
    }
    #kanban-board-switcher-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        boards: Sequence[BoardRef],
        current_board_key: str = "",
    ) -> None:
        super().__init__()
        self._boards = tuple(boards)
        self._current_board_key = current_board_key

    def compose(self) -> ComposeResult:
        with Vertical(id="kanban-board-switcher-dialog", classes="ds-panel"):
            yield Static(
                "Switch or manage boards",
                id="kanban-board-switcher-title",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(id="kanban-board-switcher-body"):
                with ListView(id="kanban-board-list"):
                    for board in self._boards:
                        yield _BoardListItem(
                            board,
                            is_current=board.board_key == self._current_board_key,
                        )

                with Vertical(classes="form-row"):
                    yield Label("Local board name", classes="form-label", markup=False)
                    yield Input(
                        placeholder="Board name (for New / Rename)",
                        id="kanban-new-board-name",
                        classes="form-input",
                    )
                    with Horizontal(
                        id="kanban-board-local-actions",
                        classes="dialog-buttons button-group",
                    ):
                        yield Button(
                            "New local",
                            id="kanban-create-local-board",
                            variant="primary",
                        )
                        yield Button("Rename", id="kanban-rename-local-board")
                        yield Button("Archive", id="kanban-archive-local-board")

                with Vertical(classes="form-row"):
                    yield Label(
                        "Backlog.md project folder",
                        classes="form-label",
                        markup=False,
                    )
                    yield Input(
                        placeholder="/path/to/project",
                        id="kanban-backlog-path-input",
                        classes="form-input",
                    )
                    with Horizontal(
                        id="kanban-board-backlog-actions",
                        classes="dialog-buttons button-group",
                    ):
                        yield Button("Add Backlog.md", id="kanban-add-backlog-folder")
                        yield Button(
                            "Remove folder", id="kanban-remove-backlog-folder"
                        )

            yield Static(
                "",
                id="kanban-board-switcher-error",
                classes="ds-text-error",
                markup=False,
            )
            with Horizontal(
                id="kanban-board-footer-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Close", id="kanban-board-switcher-close")
                yield Button("Open", id="kanban-open-board", variant="primary")

    def on_mount(self) -> None:
        super().on_mount()
        list_view = self.query_one("#kanban-board-list", ListView)
        if self._boards:
            initial_index = 0
            for idx, board in enumerate(self._boards):
                if board.board_key == self._current_board_key:
                    initial_index = idx
                    break
            list_view.index = initial_index
            list_view.focus()
        else:
            self.query_one("#kanban-new-board-name", Input).focus()
        self._sync_selection_controls()

    def _selected_board(self) -> BoardRef | None:
        list_view = self.query_one("#kanban-board-list", ListView)
        idx = list_view.index
        if idx is None or idx < 0 or idx >= len(self._boards):
            return None
        return self._boards[idx]

    def _sync_selection_controls(self) -> None:
        selected = self._selected_board()
        is_writable_local = bool(
            selected is not None
            and selected.source_kind == "local"
            and not selected.read_only
        )
        is_saved_backlog = bool(
            selected is not None
            and selected.source_kind == "backlog_md"
            and selected.origin == "config"
        )
        self.query_one("#kanban-open-board", Button).disabled = selected is None
        self.query_one("#kanban-rename-local-board", Button).disabled = (
            not is_writable_local
        )
        self.query_one("#kanban-archive-local-board", Button).disabled = (
            not is_writable_local
        )
        self.query_one("#kanban-remove-backlog-folder", Button).disabled = (
            not is_saved_backlog
        )

    def _set_error(self, message: str) -> None:
        self.query_one("#kanban-board-switcher-error", Static).update(message)

    def _select_board(self, board: BoardRef | None) -> None:
        if board is None:
            self._set_error("Select a board to open.")
            return
        self.dismiss_safe_once(
            BoardSwitcherAction(
                kind="select",
                board_key=board.board_key,
                name=board.name,
                path=board.project_root or "",
            )
        )

    def _create_local(self) -> None:
        name = self.query_one("#kanban-new-board-name", Input).value.strip()
        if not name:
            self._set_error("Board name is required.")
            self.query_one("#kanban-new-board-name", Input).focus()
            return
        self.dismiss_safe_once(BoardSwitcherAction(kind="create_local", name=name))

    def _add_backlog(self) -> None:
        path = self.query_one("#kanban-backlog-path-input", Input).value.strip()
        if not path:
            self._set_error("Folder path is required.")
            self.query_one("#kanban-backlog-path-input", Input).focus()
            return
        self.dismiss_safe_once(BoardSwitcherAction(kind="add_backlog", path=path))

    @on(ListView.Highlighted, "#kanban-board-list")
    def _on_board_highlighted(self, event: ListView.Highlighted) -> None:
        del event
        self._sync_selection_controls()

    @on(ListView.Selected, "#kanban-board-list")
    def _on_board_selected(self, event: ListView.Selected) -> None:
        event.stop()
        item = event.item
        board = item.board_ref if isinstance(item, _BoardListItem) else self._selected_board()
        self._select_board(board)

    @on(Button.Pressed, "#kanban-open-board")
    def _on_open_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._select_board(self._selected_board())

    @on(Button.Pressed, "#kanban-create-local-board")
    def _on_create_local_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._create_local()

    @on(Input.Submitted, "#kanban-new-board-name")
    def _on_new_board_name_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._create_local()

    @on(Button.Pressed, "#kanban-rename-local-board")
    def _on_rename_local_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_board()
        if selected is None or selected.source_kind != "local" or selected.read_only:
            self._set_error("Select a local board to rename.")
            return
        name = self.query_one("#kanban-new-board-name", Input).value.strip()
        if not name:
            self._set_error("Enter a new board name.")
            self.query_one("#kanban-new-board-name", Input).focus()
            return
        self.dismiss_safe_once(
            BoardSwitcherAction(
                kind="rename_local",
                board_key=selected.board_key,
                name=name,
            )
        )

    @on(Button.Pressed, "#kanban-archive-local-board")
    def _on_archive_local_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_board()
        if selected is None or selected.source_kind != "local" or selected.read_only:
            self._set_error("Select a local board to archive.")
            return
        self.dismiss_safe_once(
            BoardSwitcherAction(
                kind="archive_local",
                board_key=selected.board_key,
                name=selected.name,
            )
        )

    @on(Button.Pressed, "#kanban-add-backlog-folder")
    def _on_add_backlog_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._add_backlog()

    @on(Input.Submitted, "#kanban-backlog-path-input")
    def _on_backlog_path_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._add_backlog()

    @on(Button.Pressed, "#kanban-remove-backlog-folder")
    def _on_remove_backlog_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_board()
        if (
            selected is None
            or selected.source_kind != "backlog_md"
            or selected.origin != "config"
        ):
            self._set_error("Select a saved Backlog.md folder to remove.")
            return
        self.dismiss_safe_once(
            BoardSwitcherAction(
                kind="remove_backlog",
                board_key=selected.board_key,
                name=selected.name,
                path=selected.project_root or "",
            )
        )

    @on(Button.Pressed, "#kanban-board-switcher-close")
    async def _on_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


@dataclass(frozen=True)
class ColumnManagerAction:
    """User action returned by ``ColumnManagerModal``."""

    kind: Literal["create", "rename", "move_up", "move_down", "archive"]
    list_id: int | None = None
    name: str = ""


class _ColumnListItem(ListItem):
    """One column row inside ``ColumnManagerModal``."""

    def __init__(self, list_id: int, name: str, card_count: int) -> None:
        super().__init__()
        self.list_id = list_id
        self.column_name = name
        self.card_count = card_count

    def compose(self) -> ComposeResult:
        yield Static(f"{self.column_name} ({self.card_count})", markup=False)


class ColumnManagerModal(
    SafeModalDismissMixin, ModalScreen[ColumnManagerAction | None]
):
    """Create, rename, reorder, and archive columns on a local Kanban board."""

    SAFE_MODAL_CONTENT = "#kanban-column-manager-dialog"
    AUTO_FOCUS = "#kanban-column-list"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    BUNDLED_CSS = """
    ColumnManagerModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #kanban-column-manager-dialog {
        width: $ds-size-76;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-36;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #kanban-column-manager-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #kanban-column-list {
        height: $ds-height-auto;
        max-height: $ds-size-12;
        border: solid $ds-control-edge;
        margin-bottom: $ds-space-stack;
    }
    #kanban-column-list:focus {
        border: solid $ds-focus-accent;
    }
    #kanban-column-list > ListItem.--highlight {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
    }
    #kanban-column-manager-error {
        height: $ds-height-auto;
        min-height: $ds-size-1;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }
    #kanban-column-primary-actions,
    #kanban-column-secondary-actions {
        margin-top: $ds-space-stack;
        height: $ds-control-height;
    }
    #kanban-column-manager-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(self, columns: Sequence[tuple[int, str, int]]) -> None:
        super().__init__()
        self._columns = tuple(columns)

    def compose(self) -> ComposeResult:
        with Vertical(id="kanban-column-manager-dialog", classes="ds-panel"):
            yield Static(
                "Manage columns",
                id="kanban-column-manager-title",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(id="kanban-column-manager-body"):
                with ListView(id="kanban-column-list"):
                    for list_id, name, card_count in self._columns:
                        yield _ColumnListItem(list_id, name, card_count)

                with Vertical(classes="form-row"):
                    yield Label("Column name", classes="form-label", markup=False)
                    yield Input(
                        placeholder="Column name (for Add / Rename)",
                        id="kanban-column-name-input",
                        classes="form-input",
                    )

            yield Static(
                "",
                id="kanban-column-manager-error",
                classes="ds-text-error",
                markup=False,
            )
            with Horizontal(
                id="kanban-column-primary-actions",
                classes="dialog-buttons button-group",
            ):
                yield Button("Add", id="kanban-col-add", variant="primary")
                yield Button("Rename", id="kanban-col-rename")
                yield Button("Move Up", id="kanban-col-up")
                yield Button("Move Down", id="kanban-col-down")
            with Horizontal(
                id="kanban-column-secondary-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Archive", id="kanban-col-archive")
                yield Button("Close", id="kanban-col-close")

    def on_mount(self) -> None:
        super().on_mount()
        list_view = self.query_one("#kanban-column-list", ListView)
        if self._columns:
            list_view.index = 0
            list_view.focus()
        else:
            self.query_one("#kanban-column-name-input", Input).focus()
        self._sync_selection_controls()

    def _selected_index_and_column(
        self,
    ) -> tuple[int, tuple[int, str, int]] | None:
        list_view = self.query_one("#kanban-column-list", ListView)
        idx = list_view.index
        if idx is None or idx < 0 or idx >= len(self._columns):
            return None
        return idx, self._columns[idx]

    def _sync_selection_controls(self) -> None:
        selected = self._selected_index_and_column()
        has_sel = selected is not None
        idx = selected[0] if selected is not None else -1
        self.query_one("#kanban-col-rename", Button).disabled = not has_sel
        self.query_one("#kanban-col-archive", Button).disabled = not has_sel
        self.query_one("#kanban-col-up", Button).disabled = not has_sel or idx <= 0
        self.query_one("#kanban-col-down", Button).disabled = (
            not has_sel or idx >= len(self._columns) - 1
        )

    def _set_error(self, message: str) -> None:
        self.query_one("#kanban-column-manager-error", Static).update(message)

    def _add_column(self) -> None:
        name = self.query_one("#kanban-column-name-input", Input).value.strip()
        if not name:
            self._set_error("Column name is required.")
            self.query_one("#kanban-column-name-input", Input).focus()
            return
        self.dismiss_safe_once(ColumnManagerAction(kind="create", name=name))

    @on(ListView.Highlighted, "#kanban-column-list")
    def _on_column_highlighted(self, event: ListView.Highlighted) -> None:
        del event
        self._sync_selection_controls()

    @on(Button.Pressed, "#kanban-col-add")
    def _on_add_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._add_column()

    @on(Input.Submitted, "#kanban-column-name-input")
    def _on_name_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._add_column()

    @on(Button.Pressed, "#kanban-col-rename")
    def _on_rename_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_index_and_column()
        if selected is None:
            self._set_error("Select a column first.")
            return
        name = self.query_one("#kanban-column-name-input", Input).value.strip()
        if not name:
            self._set_error("Column name is required.")
            self.query_one("#kanban-column-name-input", Input).focus()
            return
        _, (list_id, _, _) = selected
        self.dismiss_safe_once(
            ColumnManagerAction(kind="rename", list_id=list_id, name=name)
        )

    @on(Button.Pressed, "#kanban-col-up")
    def _on_up_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_index_and_column()
        if selected is None or selected[0] <= 0:
            return
        _, (list_id, col_name, _) = selected
        self.dismiss_safe_once(
            ColumnManagerAction(kind="move_up", list_id=list_id, name=col_name)
        )

    @on(Button.Pressed, "#kanban-col-down")
    def _on_down_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_index_and_column()
        if selected is None or selected[0] >= len(self._columns) - 1:
            return
        _, (list_id, col_name, _) = selected
        self.dismiss_safe_once(
            ColumnManagerAction(kind="move_down", list_id=list_id, name=col_name)
        )

    @on(Button.Pressed, "#kanban-col-archive")
    def _on_archive_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        selected = self._selected_index_and_column()
        if selected is None:
            self._set_error("Select a column first.")
            return
        _, (list_id, col_name, _) = selected
        self.dismiss_safe_once(
            ColumnManagerAction(kind="archive", list_id=list_id, name=col_name)
        )

    @on(Button.Pressed, "#kanban-col-close")
    async def _on_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class _StatusListItem(ListItem):
    """One target status row inside ``MoveCardModal``."""

    def __init__(self, status: str, *, is_current: bool) -> None:
        super().__init__()
        self.status_name = status
        self._is_current = is_current

    def compose(self) -> ComposeResult:
        label = f"{self.status_name} (current)" if self._is_current else self.status_name
        yield Static(label, markup=False)


class MoveCardModal(SafeModalDismissMixin, ModalScreen[str | None]):
    """Pick a destination column for the selected card."""

    SAFE_MODAL_CONTENT = "#kanban-move-card-dialog"
    AUTO_FOCUS = "#kanban-move-column-list"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Cancel", show=False),
    ]

    BUNDLED_CSS = """
    MoveCardModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #kanban-move-card-dialog {
        width: $ds-size-64;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-28;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #kanban-move-card-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #kanban-move-card-current {
        color: $ds-text-muted;
        margin-bottom: $ds-space-stack;
    }
    #kanban-move-column-list {
        height: $ds-height-auto;
        max-height: $ds-size-12;
        border: solid $ds-control-edge;
        margin-bottom: $ds-space-stack;
    }
    #kanban-move-column-list:focus {
        border: solid $ds-focus-accent;
    }
    #kanban-move-column-list > ListItem.--highlight {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
    }
    #kanban-move-card-actions {
        margin-top: $ds-space-stack;
    }
    #kanban-move-card-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        statuses: tuple[str, ...],
        current_status: str,
        card_title: str,
    ) -> None:
        super().__init__()
        self._statuses = tuple(statuses)
        self._current_status = current_status
        self._card_title = card_title

    def compose(self) -> ComposeResult:
        with Vertical(id="kanban-move-card-dialog", classes="ds-panel"):
            yield Static(
                f"Move: {self._card_title}",
                id="kanban-move-card-title",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(id="kanban-move-card-body"):
                yield Static(
                    f"Current column: {self._current_status}",
                    id="kanban-move-card-current",
                    classes="ds-text-muted",
                    markup=False,
                )
                with ListView(id="kanban-move-column-list"):
                    for status in self._statuses:
                        yield _StatusListItem(
                            status, is_current=status == self._current_status
                        )
            with Horizontal(
                id="kanban-move-card-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Cancel", id="kanban-move-cancel")
                yield Button("Move", id="kanban-move-confirm", variant="primary")

    def on_mount(self) -> None:
        super().on_mount()
        list_view = self.query_one("#kanban-move-column-list", ListView)
        if self._statuses:
            if self._current_status in self._statuses:
                cur = self._statuses.index(self._current_status)
                target = cur + 1 if cur + 1 < len(self._statuses) else cur
            else:
                target = 0
            list_view.index = target
            list_view.focus()
        else:
            self.query_one("#kanban-move-confirm", Button).disabled = True
            self.query_one("#kanban-move-cancel", Button).focus()

    def _selected_status(self) -> str | None:
        list_view = self.query_one("#kanban-move-column-list", ListView)
        idx = list_view.index
        if idx is None or idx < 0 or idx >= len(self._statuses):
            return None
        return self._statuses[idx]

    @on(ListView.Selected, "#kanban-move-column-list")
    def _on_status_selected(self, event: ListView.Selected) -> None:
        event.stop()
        item = event.item
        status = item.status_name if isinstance(item, _StatusListItem) else self._selected_status()
        if status is not None:
            self.dismiss_safe_once(status)

    @on(Button.Pressed, "#kanban-move-confirm")
    def _on_confirm_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        status = self._selected_status()
        if status is not None:
            self.dismiss_safe_once(status)

    @on(Button.Pressed, "#kanban-move-cancel")
    async def _on_cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


class _ChecklistRowItem(ListItem):
    """One checklist item row inside ``ChecklistModal``."""

    def __init__(self, item: ChecklistItemView, *, show_group: bool) -> None:
        super().__init__()
        self.checklist_item = item
        self._show_group = show_group

    def compose(self) -> ComposeResult:
        mark = "[x]" if self.checklist_item.checked else "[ ]"
        if self._show_group and self.checklist_item.checklist_name:
            text = f"{mark} [{self.checklist_item.checklist_name}] {self.checklist_item.text}"
        else:
            text = f"{mark} {self.checklist_item.text}"
        yield Static(text, markup=False)


class ChecklistModal(SafeModalDismissMixin, ModalScreen[bool]):
    """Interactive checklist / acceptance-criteria viewer and editor."""

    SAFE_MODAL_CONTENT = "#kanban-checklist-dialog"
    AUTO_FOCUS = "#kanban-checklist-list"
    BINDINGS: ClassVar = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    BUNDLED_CSS = """
    ChecklistModal {
        align: center middle;
        background: $background $ds-opacity-dim;
    }
    #kanban-checklist-dialog {
        width: $ds-size-80;
        max-width: $ds-percent-96;
        height: $ds-percent-90;
        max-height: $ds-size-36;
        background: $ds-surface-raised;
        color: $ds-text-primary;
        border: tall $ds-control-edge;
        padding: $ds-space-1 $ds-space-2;
    }
    #kanban-checklist-body {
        height: $ds-height-fill;
        min-height: $ds-size-0;
        scrollbar-gutter: stable;
    }
    #kanban-checklist-summary,
    #kanban-checklist-empty,
    #kanban-checklist-readonly-note {
        color: $ds-text-muted;
        margin-bottom: $ds-space-stack;
    }
    #kanban-checklist-list {
        height: $ds-height-auto;
        max-height: $ds-size-14;
        border: solid $ds-control-edge;
        margin-bottom: $ds-space-stack;
    }
    #kanban-checklist-list:focus {
        border: solid $ds-focus-accent;
    }
    #kanban-checklist-list > ListItem.--highlight {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
    }
    #kanban-checklist-add-row {
        height: $ds-control-height;
        margin-top: $ds-space-stack;
    }
    #kanban-checklist-add-input {
        width: $ds-width-fill;
        margin-right: $ds-space-inline;
    }
    #kanban-checklist-error {
        height: $ds-height-auto;
        min-height: $ds-size-1;
        color: $ds-status-error-readable;
        margin-top: $ds-space-stack;
    }
    #kanban-checklist-actions {
        margin-top: $ds-space-stack;
    }
    .kanban-hidden {
        display: none;
    }
    #kanban-checklist-dialog Button:focus {
        background: $ds-focus-bg;
        color: $ds-focus-fg;
        outline-left: heavy $ds-focus-accent;
        outline-right: heavy $ds-focus-accent;
    }
    """

    def __init__(
        self,
        *,
        card: CardView,
        read_only: bool,
        on_toggle: Callable[[str, str, bool], Awaitable[CardView]],
        on_add: Callable[[str], Awaitable[CardView]] | None = None,
    ) -> None:
        super().__init__()
        self._card = card
        self._read_only = read_only
        self._on_toggle = on_toggle
        self._on_add = on_add
        self._changed = False
        self._busy = False

    def _has_multiple_groups(self) -> bool:
        groups = {
            item.checklist_name
            for item in self._card.checklists
            if item.checklist_name
        }
        return len(groups) > 1

    def _summary_text(self) -> str:
        items = self._card.checklists
        done = sum(1 for item in items if item.checked)
        total = len(items)
        return f"{done}/{total} completed"

    def compose(self) -> ComposeResult:
        show_group = self._has_multiple_groups()
        empty_classes = (
            "ds-text-muted" if not self._card.checklists else "ds-text-muted kanban-hidden"
        )
        with Vertical(id="kanban-checklist-dialog", classes="ds-panel"):
            yield Static(
                f"Checklist: {self._card.display_id} — {self._card.title}",
                id="kanban-checklist-title",
                classes="dialog-title",
                markup=False,
            )
            with VerticalScroll(id="kanban-checklist-body"):
                yield Static(
                    self._summary_text(),
                    id="kanban-checklist-summary",
                    classes="ds-text-muted",
                    markup=False,
                )
                if self._read_only:
                    yield Static(
                        "Read-only board: checklist items cannot be modified.",
                        id="kanban-checklist-readonly-note",
                        classes="ds-text-muted",
                        markup=False,
                    )
                with ListView(id="kanban-checklist-list"):
                    for item in self._card.checklists:
                        yield _ChecklistRowItem(item, show_group=show_group)
                yield Static(
                    "No checklist items yet.",
                    id="kanban-checklist-empty",
                    classes=empty_classes,
                    markup=False,
                )
                if not self._read_only and self._on_add is not None:
                    with Horizontal(id="kanban-checklist-add-row"):
                        yield Input(
                            placeholder="Add checklist item",
                            id="kanban-checklist-add-input",
                            classes="form-input",
                        )
                        yield Button(
                            "Add",
                            id="kanban-checklist-add-button",
                            variant="primary",
                        )
            yield Static(
                "",
                id="kanban-checklist-error",
                classes="ds-text-error",
                markup=False,
            )
            with Horizontal(
                id="kanban-checklist-actions",
                classes="dialog-buttons button-group button-group-right",
            ):
                yield Button("Close", id="kanban-checklist-close")

    def on_mount(self) -> None:
        super().on_mount()
        list_view = self.query_one("#kanban-checklist-list", ListView)
        if self._card.checklists:
            list_view.index = 0
            list_view.focus()
        elif not self._read_only and self._on_add is not None:
            self.query_one("#kanban-checklist-add-input", Input).focus()
        else:
            self.query_one("#kanban-checklist-close", Button).focus()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        del source
        self.dismiss_safe_once(self._changed)

    def _set_error(self, message: str) -> None:
        self.query_one("#kanban-checklist-error", Static).update(message)

    async def _refresh_items(self, *, target_index: int | None = None) -> None:
        list_view = self.query_one("#kanban-checklist-list", ListView)
        previous_index = list_view.index if target_index is None else target_index
        show_group = self._has_multiple_groups()
        await list_view.clear()
        for item in self._card.checklists:
            await list_view.append(_ChecklistRowItem(item, show_group=show_group))
        self.query_one("#kanban-checklist-summary", Static).update(self._summary_text())
        empty_widget = self.query_one("#kanban-checklist-empty", Static)
        empty_widget.set_class(bool(self._card.checklists), "kanban-hidden")
        if self._card.checklists:
            clamped = (
                0
                if previous_index is None
                else max(0, min(previous_index, len(self._card.checklists) - 1))
            )
            list_view.index = clamped

    async def _toggle_item(self, item: ChecklistItemView, index: int | None) -> None:
        if self._read_only or self._busy:
            return
        self._busy = True
        self._set_error("")
        try:
            updated_card = await self._on_toggle(
                item.checklist_id, item.item_id, not item.checked
            )
            if not self.is_mounted:
                return
            self._card = updated_card
            self._changed = True
            await self._refresh_items(target_index=index)
        except Exception as exc:  # noqa: BLE001 - surface backend error inline
            if self.is_mounted:
                self._set_error(f"Could not update checklist item: {exc}")
        finally:
            self._busy = False

    async def _add_item(self) -> None:
        if self._read_only or self._on_add is None or self._busy:
            return
        add_input = self.query_one("#kanban-checklist-add-input", Input)
        text = add_input.value.strip()
        if not text:
            self._set_error("Checklist item text is required.")
            add_input.focus()
            return
        self._busy = True
        self._set_error("")
        try:
            updated_card = await self._on_add(text)
            if not self.is_mounted:
                return
            self._card = updated_card
            self._changed = True
            add_input.value = ""
            await self._refresh_items(target_index=len(self._card.checklists) - 1)
        except Exception as exc:  # noqa: BLE001 - surface backend error inline
            if self.is_mounted:
                self._set_error(f"Could not add checklist item: {exc}")
        finally:
            self._busy = False

    async def on_key(self, event: events.Key) -> None:
        if event.key != "space":
            return
        list_view = self.query_one("#kanban-checklist-list", ListView)
        if self.focused is not list_view:
            return
        event.stop()
        event.prevent_default()
        idx = list_view.index
        if idx is None or idx < 0 or idx >= len(self._card.checklists):
            return
        await self._toggle_item(self._card.checklists[idx], idx)

    @on(ListView.Selected, "#kanban-checklist-list")
    async def _on_item_selected(self, event: ListView.Selected) -> None:
        event.stop()
        item = event.item
        if not isinstance(item, _ChecklistRowItem):
            return
        list_view = self.query_one("#kanban-checklist-list", ListView)
        await self._toggle_item(item.checklist_item, list_view.index)

    @on(Button.Pressed, "#kanban-checklist-add-button")
    async def _on_add_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self._add_item()

    @on(Input.Submitted, "#kanban-checklist-add-input")
    async def _on_add_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        await self._add_item()

    @on(Button.Pressed, "#kanban-checklist-close")
    async def _on_close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        await self.request_safe_cancel(source="button")


__all__ = [
    "BoardSwitcherAction",
    "BoardSwitcherModal",
    "CardEditorModal",
    "CardEditorResult",
    "ChecklistModal",
    "ColumnManagerAction",
    "ColumnManagerModal",
    "MoveCardModal",
]
