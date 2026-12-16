"""Kanban domain view-models (TASK-18934, ADR-237, ADR-386).

Pure dataclasses with zero Textual and zero store imports. Source adapters
under ``Kanban_Interop`` map backend rows/files onto these models, and
``tldw_chatbook.UI.Kanban.board_models`` re-exports them alongside UI-only
filter/selection helpers so dependency direction stays strictly
``presentation -> domain``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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


__all__ = [
    "BoardCapabilities",
    "BoardRef",
    "BoardSnapshot",
    "CardView",
    "ChecklistItemView",
]
