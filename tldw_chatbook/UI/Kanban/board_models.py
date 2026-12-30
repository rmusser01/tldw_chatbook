"""Kanban board view-models (TASK-18934, ADR-237, TASK-51264).

Re-exports the pure domain models and filter/selection helpers from
``tldw_chatbook.Kanban_Interop.board_models`` so dependency direction stays
strictly ``presentation -> domain`` while keeping existing UI imports intact.
"""

from __future__ import annotations

from tldw_chatbook.Kanban_Interop.board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
    FilterState,
    SelectionState,
    filter_snapshot,
    find_card_by_id,
    moved_row_selection,
    next_column_selection,
    replace_card_in_snapshot,
    select_after_refresh,
)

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
