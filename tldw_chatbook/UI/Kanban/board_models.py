"""Kanban board view-models (TASK-18934, ADR-237).

Pure logic, no Textual and no store imports: adapted from backlog-md-py's
``tui/models.py`` (filtering, refresh-stable selection) with the
markdown-project fields (file paths, orchestration queue, run history)
replaced by kanban card fields. :func:`card_view` is the one mapper from
store rows onto these models; the screen's snapshot loader is its only
caller (TASK-43782 moved it here from an inline construction in the loader).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class CardView:
    """One kanban card as the board renders it."""

    id: int
    list_id: int
    title: str
    status: str
    description: str = ""
    priority: str | None = None
    due_date: str | None = None
    updated_at: str | None = None
    assigned_persona_id: str | None = None
    assigned_persona_name: str | None = None
    assigned_workspace_id: str | None = None
    assigned_workspace_name: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    #: The store row's version when the board loaded it; an edit sends it back
    #: as ``expected_version`` so it cannot overwrite a change made since.
    version: int | None = None

    @property
    def display_id(self) -> str:
        return f"#{self.id}"


def parse_metadata(raw: Any) -> dict[str, Any]:
    """The card's metadata as a dict, whatever shape the store handed back."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def card_view(card: dict[str, Any], *, status: str, list_id: int) -> CardView:
    """Map one store row onto the board's ``CardView``.

    Args:
        card: A row as ``LocalKanbanService`` returns it.
        status: The column name the board gives the row's list.
        list_id: The row's list id, for rows that do not carry their own.
    """
    metadata = parse_metadata(card.get("metadata"))
    return CardView(
        id=int(card["id"]),
        list_id=int(card.get("list_id") or list_id),
        title=str(card.get("title") or ""),
        status=status,
        description=str(card.get("description") or ""),
        priority=card.get("priority"),
        due_date=card.get("due_date"),
        updated_at=card.get("updated_at"),
        assigned_persona_id=metadata.get("assigned_persona_id"),
        assigned_persona_name=metadata.get("assigned_persona_name"),
        assigned_workspace_id=metadata.get("assigned_workspace_id"),
        assigned_workspace_name=metadata.get("assigned_workspace_name"),
        metadata=metadata,
        version=card.get("version"),
    )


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


@dataclass(frozen=True)
class FilterState:
    """The board's free-text filter (the only filter v1 ships)."""

    text: str = ""


@dataclass(frozen=True)
class SelectionState:
    """The board's cursor: which card, in which column, at which row."""

    card_id: int | None = None
    status: str | None = None
    row: int = 0


def filter_snapshot(snapshot: BoardSnapshot, filters: FilterState) -> BoardSnapshot:
    """Return ``snapshot`` with each column narrowed by the text filter."""
    needle = filters.text.strip().casefold()
    if not needle:
        return snapshot
    columns = {
        status: tuple(card for card in cards if _matches(card, needle))
        for status, cards in snapshot.columns.items()
    }
    return replace(snapshot, columns=columns)


def _matches(card: CardView, needle: str) -> bool:
    return any(
        needle in value.casefold()
        for value in (
            str(card.id),
            card.title,
            card.description,
            card.assigned_persona_name or "",
            card.assigned_workspace_name or "",
        )
        if value
    )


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
            return SelectionState(card_id=cards[row].id, status=old_selection.status, row=row)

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
    for index in range(start - 1, -1, -1):
        selection = _first_in_column(current, index)
        if selection is not None:
            return selection
    return SelectionState()


def _find_card_selection(
    snapshot: BoardSnapshot, card_id: int
) -> SelectionState | None:
    for status in snapshot.statuses:
        for row, card in enumerate(snapshot.columns.get(status, ())):
            if card.id == card_id:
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
