"""Kanban board widgets (TASK-18934, ADR-237, ADR-414).

Adapted from backlog-md-py's ``tui/widgets.py`` (BoardHeader /
BoardColumn / TaskCard / TaskInspector): same widget decomposition and
markup-free rendering discipline — card, header, filter, and inspector
text render as plain strings (``markup=False`` / literal ``Text``) so
content containing Rich-markup metacharacters can neither swallow styling
nor raise MarkupError.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Select, Static

from tldw_chatbook.UI.Kanban.board_models import (
    BoardSnapshot,
    CardView,
    FilterState,
)

DEFAULT_COLUMN_PAGE_SIZE = 50
_PRIORITY_FILTER_DEFAULT_LABEL = "Priority"
_LABEL_FILTER_DEFAULT_LABEL = "Label"


def _source_badge(snapshot: BoardSnapshot) -> str:
    """Return a literal source/origin/read-only badge for ``snapshot``."""
    ref = snapshot.board_ref
    if ref is not None:
        if ref.source_kind == "local":
            badge = "Local"
        elif ref.origin == "workspace":
            badge = "Backlog.md · Workspace"
        else:
            badge = "Backlog.md"
        is_ro = ref.read_only or snapshot.capabilities.read_only
    else:
        badge = "Local"
        is_ro = snapshot.capabilities.read_only
    if is_ro:
        return f"{badge} · Read-Only"
    return badge


def _card_dom_id(card_id: str) -> str:
    """Return a valid, collision-safe Textual DOM id for ``card_id``.

    Preserves the exact ``kanban-card-{card_id}`` form when ``card_id`` is
    already ASCII alphanumeric/hyphen/underscore so selectors like
    ``#kanban-card-12`` and ``#kanban-card-TASK-1`` stay exact.
    """
    if card_id and all(
        ch.isascii() and (ch.isalnum() or ch in "-_") for ch in card_id
    ):
        return f"kanban-card-{card_id}"
    sanitized = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "-"
        for ch in card_id
    ).strip("-")
    if not sanitized:
        sanitized = "card"
    digest = hashlib.sha1(card_id.encode("utf-8")).hexdigest()[:8]
    return f"kanban-card-{sanitized}-{digest}"


class BoardHeader(Horizontal):
    """One-line board title plus source badge, card totals, filters, and warnings."""

    def __init__(self, board_name: str) -> None:
        super().__init__(id="kanban-board-header")
        self.board_name = board_name

    def compose(self) -> ComposeResult:
        yield Static(self.board_name, id="kanban-board-title", markup=False)
        yield Static("", id="kanban-board-meta", markup=False)
        yield Static(
            "",
            id="kanban-board-warnings",
            classes="kanban-hidden",
            markup=False,
        )

    def update_snapshot(
        self,
        snapshot: BoardSnapshot,
        filters: FilterState,
        *,
        full_snapshot: BoardSnapshot | None = None,
    ) -> None:
        """Refresh board title, source badge, counts, active filters, and warnings."""
        base = full_snapshot if full_snapshot is not None else snapshot
        visible_count = sum(len(cards) for cards in snapshot.columns.values())
        total_count = sum(len(cards) for cards in base.columns.values())
        if full_snapshot is not None and visible_count != total_count:
            count_text = f"{visible_count}/{total_count} cards"
        elif visible_count == 1:
            count_text = "1 card"
        else:
            count_text = f"{visible_count} cards"

        parts = [_source_badge(base), count_text]
        filter_parts: list[str] = []
        if filters.text.strip():
            filter_parts.append(f"text: {filters.text.strip()}")
        if filters.priority.strip():
            filter_parts.append(f"priority: {filters.priority.strip()}")
        if filters.label.strip():
            filter_parts.append(f"label: {filters.label.strip()}")
        if filter_parts:
            parts.append(f"filter: {', '.join(filter_parts)}")

        self.query_one("#kanban-board-title", Static).update(snapshot.board_name)
        self.query_one("#kanban-board-meta", Static).update(" | ".join(parts))

        warnings = base.parse_warnings or snapshot.parse_warnings
        warn_widget = self.query_one("#kanban-board-warnings", Static)
        if warnings:
            noun = "warning" if len(warnings) == 1 else "warnings"
            warn_widget.update(f"! {len(warnings)} parse {noun}")
            warn_widget.set_class(False, "kanban-hidden")
        else:
            warn_widget.update("")
            warn_widget.set_class(True, "kanban-hidden")


class BoardFilterBar(Horizontal):
    """Search input, priority/label selects, and compact board action buttons."""

    def __init__(self) -> None:
        super().__init__(id="kanban-filter-bar")
        self._last_priority_values: tuple[str, ...] = ()
        self._last_label_values: tuple[str, ...] = ()

    def compose(self) -> ComposeResult:
        yield Input(placeholder="Filter cards…", id="kanban-filter-text")
        yield Select(
            [(Text(_PRIORITY_FILTER_DEFAULT_LABEL), "")],
            value="",
            allow_blank=False,
            id="kanban-filter-priority",
        )
        yield Select(
            [(Text(_LABEL_FILTER_DEFAULT_LABEL), "")],
            value="",
            allow_blank=False,
            id="kanban-filter-label",
        )
        yield Button("Boards", id="kanban-btn-boards", classes="kanban-filter-btn")
        yield Button("Columns", id="kanban-btn-columns", classes="kanban-filter-btn")
        yield Button(
            "+ Card",
            id="kanban-btn-new-card",
            variant="primary",
            classes="kanban-filter-btn",
        )

    def update_controls(self, snapshot: BoardSnapshot, filters: FilterState) -> None:
        """Sync Select options and action button disabled states to ``snapshot``."""
        priorities = list(snapshot.available_priorities)
        active_prio = filters.priority.strip()
        if active_prio and active_prio not in priorities:
            priorities.append(active_prio)
        prio_tuple = tuple(priorities)

        prio_select = self.query_one("#kanban-filter-priority", Select)
        if prio_tuple != self._last_priority_values or prio_select.value != active_prio:
            self._last_priority_values = prio_tuple
            prio_options: list[tuple[Text, str]] = [
                (Text(_PRIORITY_FILTER_DEFAULT_LABEL), "")
            ]
            prio_options.extend((Text(item), item) for item in prio_tuple)
            with prio_select.prevent(Select.Changed):
                prio_select.set_options(prio_options)
                prio_select.value = active_prio

        labels = list(snapshot.available_labels)
        active_label = filters.label.strip()
        if active_label and active_label not in labels:
            labels.append(active_label)
        label_tuple = tuple(labels)

        label_select = self.query_one("#kanban-filter-label", Select)
        if label_tuple != self._last_label_values or label_select.value != active_label:
            self._last_label_values = label_tuple
            label_options: list[tuple[Text, str]] = [
                (Text(_LABEL_FILTER_DEFAULT_LABEL), "")
            ]
            label_options.extend((Text(item), item) for item in label_tuple)
            with label_select.prevent(Select.Changed):
                label_select.set_options(label_options)
                label_select.value = active_label

        caps = snapshot.capabilities
        has_board = snapshot.board_id is not None or snapshot.board_ref is not None
        self.query_one("#kanban-btn-columns", Button).disabled = (
            not caps.can_manage_columns or caps.read_only or not has_board
        )
        self.query_one("#kanban-btn-new-card", Button).disabled = caps.read_only


class ShowMoreButton(Button):
    """Per-column pagination button carrying the owning column's status name."""

    def __init__(self, *, status: str, remaining: int, page_size: int) -> None:
        step = min(page_size, remaining)
        super().__init__(
            Text(f"Show more (+{step} of {remaining} remaining)"),
            classes="kanban-show-more",
        )
        self.status = status


class BoardColumn(VerticalScroll):
    """One status column: title, windowed cards, pagination button, and empty state."""

    DEFAULT_COLUMN_PAGE_SIZE = DEFAULT_COLUMN_PAGE_SIZE

    def __init__(
        self,
        *,
        status: str,
        cards: tuple[CardView, ...],
        selected_card_id: str | None,
        id: str,
        total_count: int | None = None,
        visible_limit: int = DEFAULT_COLUMN_PAGE_SIZE,
    ) -> None:
        super().__init__(id=id, classes="kanban-board-column")
        self.status = status
        self.cards = cards
        self.total_count = total_count
        self.visible_limit = max(1, visible_limit)
        self.selected_card_id: str | None = (
            str(selected_card_id) if selected_card_id is not None else None
        )

    def compose(self) -> ComposeResult:
        if self.total_count is not None and self.total_count != len(self.cards):
            header = f"{self.status} ({len(self.cards)}/{self.total_count})"
        else:
            header = f"{self.status} ({len(self.cards)})"
        yield Static(
            header,
            classes="kanban-column-title",
            markup=False,
        )
        if not self.cards:
            yield Static("No cards", classes="kanban-empty-column", markup=False)
            return
        for card in self.cards[: self.visible_limit]:
            yield CardWidget(card, selected=card.id == self.selected_card_id)
        remaining = len(self.cards) - self.visible_limit
        if remaining > 0:
            yield ShowMoreButton(
                status=self.status,
                remaining=remaining,
                page_size=self.DEFAULT_COLUMN_PAGE_SIZE,
            )


class CardWidget(Static):
    """One card on the board; click selects it."""

    def __init__(self, card: CardView, *, selected: bool) -> None:
        classes = "kanban-card"
        if selected:
            classes = f"{classes} selected"
        super().__init__(
            _card_text(card),
            id=_card_dom_id(card.id),
            classes=classes,
            markup=False,
        )
        self.card_view = card

    def update_card(self, card: CardView) -> None:
        """Update rendered card text in place without remounting the column."""
        self.card_view = card
        self.update(_card_text(card))

    def on_click(self, event: events.Click) -> None:
        screen = self.screen
        select = getattr(screen, "select_card", None)
        if callable(select):
            select(self.card_view.id)
        event.stop()


class CardInspector(VerticalScroll):
    """Keyboard-scrollable full card details; Escape returns to the board."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._card_id: str | None = None

    def compose(self) -> ComposeResult:
        yield Static("No card selected", id="kanban-card-inspector-text", markup=False)

    def update_card(self, card: CardView | None) -> None:
        card_id = card.id if card is not None else None
        self.query_one("#kanban-card-inspector-text", Static).update(
            _inspector_text(card) if card is not None else "No card selected"
        )
        if card_id != self._card_id:
            self.scroll_home(animate=False)
        self._card_id = card_id


def _card_text(card: CardView) -> str:
    priority = f" [{card.priority}]" if card.priority else ""
    lines = [f"{card.display_id}{priority}", card.title]

    meta_parts: list[str] = []
    if card.due_date:
        meta_parts.append(f"Due: {card.due_date}")
    if card.checklist_total > 0:
        meta_parts.append(f"[✓ {card.checklist_done}/{card.checklist_total}]")
    if card.labels:
        shown = " ".join(f"#{label}" for label in card.labels[:3])
        if len(card.labels) > 3:
            shown = f"{shown} +{len(card.labels) - 3}"
        meta_parts.append(shown)
    if meta_parts:
        lines.append(" · ".join(meta_parts))
    return "\n".join(lines)


def _inspector_text(card: CardView) -> str:
    lines = [
        f"{card.display_id} - {card.title}",
        f"Column: {card.status}",
    ]
    if card.priority:
        lines.append(f"Priority: {card.priority}")
    if card.due_date:
        lines.append(f"Due: {card.due_date}")
    if card.assignees:
        lines.append(f"Assignees: {', '.join(card.assignees)}")
    if card.milestone:
        lines.append(f"Milestone: {card.milestone}")
    if card.labels:
        lines.append(f"Labels: {', '.join(card.labels)}")
    if card.updated_at:
        lines.append(f"Updated: {card.updated_at}")
    if card.source_path:
        lines.append(f"File: {Path(card.source_path).name}")

    if card.description:
        lines.extend(["", card.description])
    elif not card.details_loaded:
        lines.extend(["", "Loading details…"])

    if card.checklists:
        grouped: dict[str, list[tuple[str, bool]]] = {}
        for item in card.checklists:
            group_name = item.checklist_name or "Checklist"
            grouped.setdefault(group_name, []).append((item.text, item.checked))
        for group_name, items in grouped.items():
            done = sum(1 for _, checked in items if checked)
            lines.extend(["", f"{group_name} ({done}/{len(items)}):"])
            for text, checked in items:
                mark = "[x]" if checked else "[ ]"
                lines.append(f"  {mark} {text}")
    elif card.checklist_total > 0:
        lines.extend(["", f"Checklist: {card.checklist_done}/{card.checklist_total}"])

    return "\n".join(lines)


__all__ = [
    "BoardColumn",
    "BoardFilterBar",
    "BoardHeader",
    "CardInspector",
    "CardWidget",
    "DEFAULT_COLUMN_PAGE_SIZE",
    "ShowMoreButton",
]
