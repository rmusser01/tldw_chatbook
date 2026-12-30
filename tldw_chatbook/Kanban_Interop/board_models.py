"""Kanban domain view-models (TASK-18934, ADR-237, ADR-418).

Pure dataclasses with zero Textual and zero store imports. Source adapters
under ``Kanban_Interop`` map backend rows/files onto these models, and
``tldw_chatbook.UI.Kanban.board_models`` re-exports them alongside UI-only
filter/selection helpers so dependency direction stays strictly
``presentation -> domain``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal


@dataclass(frozen=True)
class BoardRef:
    """Canonical reference to a Kanban board from any source."""

    board_key: str
    source_kind: Literal["local", "backlog_md"]
    name: str
    read_only: bool = False
    origin: Literal["local_db", "config", "workspace"] = "local_db"
    project_root: str | None = None


@dataclass(frozen=True)
class BoardCapabilities:
    """Feature and mutation capabilities supported by a board snapshot."""

    can_manage_columns: bool = True
    can_edit_due_date: bool = True
    can_edit_assignees: bool = False
    can_edit_milestone: bool = False
    can_reorder_cards: bool = True
    can_delete_cards: bool = True
    can_add_checklist_items: bool = True
    read_only: bool = False

    @classmethod
    def local_default(cls) -> BoardCapabilities:
        """Return default capabilities for a writable local SQLite board."""
        return cls()

    @classmethod
    def backlog_md(cls, *, read_only: bool = False) -> BoardCapabilities:
        """Return capabilities for a Backlog.md board."""
        return cls(
            can_manage_columns=False,
            can_edit_due_date=False,
            can_edit_assignees=not read_only,
            can_edit_milestone=not read_only,
            can_reorder_cards=not read_only,
            can_delete_cards=False,
            can_add_checklist_items=not read_only,
            read_only=read_only,
        )


@dataclass(frozen=True)
class ChecklistItemView:
    """One checklist / acceptance-criteria / DoD item on a card."""

    checklist_id: str
    checklist_name: str
    item_id: str
    text: str
    checked: bool


@dataclass(frozen=True)
class CardView:
    """One kanban card as the board renders it."""

    id: str
    list_id: int | str
    title: str
    status: str
    description: str = ""
    priority: str | None = None
    due_date: str | None = None
    labels: tuple[str, ...] = ()
    assignees: tuple[str, ...] = ()
    milestone: str | None = None
    checklists: tuple[ChecklistItemView, ...] = ()
    checklist_done: int = 0
    checklist_total: int = 0
    position: float = 0.0
    updated_at: str | None = None
    source_path: str | None = None
    details_loaded: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))

    @property
    def display_id(self) -> str:
        return f"#{self.id}" if self.id.isdigit() else self.id


@dataclass(frozen=True)
class BoardSnapshot:
    """One board's columns of cards, ready to render.

    ``list_ids`` maps each column name to the store list id behind it, so
    card mutations (move/new) work off the snapshot alone — whoever built
    the snapshot (default store loader or a test loader) owns the mapping.
    """

    board_id: int | None
    board_name: str
    statuses: tuple[str, ...]
    columns: Mapping[str, tuple[CardView, ...]]
    list_ids: Mapping[str, int] = field(default_factory=dict)
    board_ref: BoardRef | None = None
    column_ids: Mapping[str, str] = field(default_factory=dict)
    available_labels: tuple[str, ...] = ()
    available_priorities: tuple[str, ...] = ("low", "medium", "high", "urgent")
    capabilities: BoardCapabilities = field(
        default_factory=BoardCapabilities.local_default
    )
    parse_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilterState:
    """The board's active filters (text search, exact priority, exact label)."""

    text: str = ""
    priority: str = ""
    label: str = ""


@dataclass(frozen=True)
class SelectionState:
    """The board's cursor: which card, in which column, at which row."""

    card_id: str | None = None
    status: str | None = None
    row: int = 0

    def __post_init__(self) -> None:
        if self.card_id is not None:
            object.__setattr__(self, "card_id", str(self.card_id))


def filter_snapshot(snapshot: BoardSnapshot, filters: FilterState) -> BoardSnapshot:
    """Return ``snapshot`` with each column narrowed by active filters."""
    needle = filters.text.strip().casefold()
    priority = filters.priority.strip().casefold()
    label = filters.label.strip().casefold()
    if not needle and not priority and not label:
        return snapshot
    columns = {
        status: tuple(
            card
            for card in cards
            if _matches_filter(card, needle=needle, priority=priority, label=label)
        )
        for status, cards in snapshot.columns.items()
    }
    return replace(snapshot, columns=columns)


def _matches_filter(
    card: CardView,
    *,
    needle: str,
    priority: str,
    label: str,
) -> bool:
    if priority and (card.priority or "").casefold() != priority:
        return False
    if label and not any(item.casefold() == label for item in card.labels):
        return False
    if not needle:
        return True
    haystacks = (
        card.id,
        card.display_id,
        card.title,
        card.description,
        card.milestone,
        *card.labels,
        *card.assignees,
    )
    return any(needle in value.casefold() for value in haystacks if value)


def select_after_refresh(
    previous: BoardSnapshot,
    current: BoardSnapshot,
    old_selection: SelectionState,
) -> SelectionState:
    """Pick the selection a refresh should keep (upstream's contract).

    The still-existing selected card wins; otherwise the same row of the
    same column; otherwise the nearest following (then preceding) column
    that holds a card; otherwise the first card on the board.
    """
    if old_selection.card_id is not None:
        preserved = _find_card_selection(current, old_selection.card_id)
        if preserved is not None:
            return preserved

    if old_selection.status in current.columns:
        cards = current.columns[old_selection.status]
        if cards:
            row = _bounded_row(old_selection.row, len(cards))
            return SelectionState(
                card_id=cards[row].id, status=old_selection.status, row=row
            )

    if old_selection.status in previous.statuses:
        start = previous.statuses.index(old_selection.status)
    elif old_selection.status in current.statuses:
        start = current.statuses.index(old_selection.status)
    else:
        return _first_available_selection(current)

    for index in range(start + 1, len(current.statuses)):
        selection = _first_in_column(current, index)
        if selection is not None:
            return selection
    for index in range(min(start - 1, len(current.statuses) - 1), -1, -1):
        selection = _first_in_column(current, index)
        if selection is not None:
            return selection
    return SelectionState()


def _find_card_selection(
    snapshot: BoardSnapshot, card_id: str | int
) -> SelectionState | None:
    target = str(card_id)
    for status in snapshot.statuses:
        for row, card in enumerate(snapshot.columns.get(status, ())):
            if card.id == target:
                return SelectionState(card_id=card.id, status=status, row=row)
    return None


def _bounded_row(row: int, length: int) -> int:
    if length <= 0:
        return 0
    return max(0, min(row, length - 1))


def _first_in_column(snapshot: BoardSnapshot, index: int) -> SelectionState | None:
    status = snapshot.statuses[index]
    cards = snapshot.columns.get(status, ())
    if not cards:
        return None
    return SelectionState(card_id=cards[0].id, status=status, row=0)


def _first_available_selection(snapshot: BoardSnapshot) -> SelectionState:
    for index in range(len(snapshot.statuses)):
        selection = _first_in_column(snapshot, index)
        if selection is not None:
            return selection
    return SelectionState()


def replace_card_in_snapshot(
    snapshot: BoardSnapshot, updated: CardView
) -> BoardSnapshot:
    """Return ``snapshot`` with any matching ``updated.id`` card replaced in place."""
    changed = False
    new_columns: dict[str, tuple[CardView, ...]] = {}
    for status, cards in snapshot.columns.items():
        replaced = tuple(
            updated if card.id == updated.id else card for card in cards
        )
        if replaced is not cards and any(
            a is not b for a, b in zip(replaced, cards, strict=True)
        ):
            changed = True
        new_columns[status] = replaced
    if not changed:
        return snapshot
    return replace(snapshot, columns=new_columns)


def next_column_selection(
    snapshot: BoardSnapshot, selection: SelectionState, delta: int
) -> SelectionState | None:
    """The selection after moving one column in ``delta`` direction.

    Empty columns are skipped (upstream's behavior): the cursor lands on
    the nearest column in that direction that holds a card, keeping the
    current row when it fits.
    """
    if not snapshot.statuses or delta == 0:
        return None
    step = 1 if delta > 0 else -1
    current_status = selection.status or snapshot.statuses[0]
    try:
        current_index = snapshot.statuses.index(current_status)
    except ValueError:
        current_index = 0
    ordered = range(
        current_index + step,
        len(snapshot.statuses) if step > 0 else -1,
        step,
    )
    for index in ordered:
        cards = snapshot.columns.get(snapshot.statuses[index], ())
        if cards:
            row = max(0, min(selection.row, len(cards) - 1))
            return SelectionState(
                card_id=cards[row].id, status=snapshot.statuses[index], row=row
            )
    return None


def moved_row_selection(
    snapshot: BoardSnapshot, selection: SelectionState, delta: int
) -> SelectionState | None:
    """The selection after moving one row within the current column."""
    if selection.status is None:
        return None
    cards = snapshot.columns.get(selection.status, ())
    if not cards:
        return None
    row = max(0, min(selection.row + delta, len(cards) - 1))
    return SelectionState(
        card_id=cards[row].id, status=selection.status, row=row
    )


def find_card_by_id(
    snapshot: BoardSnapshot, card_id: int | str | None
) -> CardView | None:
    """Return the first card matching ``card_id`` across ``snapshot.columns``."""
    if card_id is None:
        return None
    target = str(card_id)
    for cards in snapshot.columns.values():
        for card in cards:
            if card.id == target:
                return card
    return None


__all__ = [
    "BoardCapabilities",
    "BoardRef",
    "BoardSnapshot",
    "CardView",
    "ChecklistItemView",
    "FilterState",
    "SelectionState",
    "filter_snapshot",
    "find_card_by_id",
    "moved_row_selection",
    "next_column_selection",
    "replace_card_in_snapshot",
    "select_after_refresh",
]
