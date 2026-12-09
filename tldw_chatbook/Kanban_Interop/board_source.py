"""Unified Kanban board-source protocol, mutation payloads, and error types (ADR-362).

Kept intentionally lightweight: imports only stdlib and pure board view-models.
Never imports ``tldw_api.kanban_schemas`` or ``Kanban_Interop`` package exports
at module import time (ADR-097 / TASK-21107).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from tldw_chatbook.UI.Kanban.board_models import BoardRef, BoardSnapshot, CardView


class ReadOnlyBoardError(PermissionError):
    """Raised when a mutation is attempted on a read-only Kanban board."""


class StaleCardConflictError(RuntimeError):
    """Raised when an optimistic concurrency check detects a concurrent external edit."""


@dataclass(frozen=True)
class CardCreatePayload:
    """Store-agnostic input payload for creating a Kanban card."""

    title: str
    status: str
    description: str = ""
    priority: str | None = None
    due_date: str | None = None
    labels: tuple[str, ...] = ()
    assignees: tuple[str, ...] = ()
    milestone: str | None = None


@dataclass(frozen=True)
class CardUpdatePayload:
    """Store-agnostic partial-update payload for mutating a Kanban card.

    Use ``clear_priority``, ``clear_due_date``, and ``clear_milestone`` to
    explicitly clear optional fields to ``None`` while leaving unspecified
    ``None`` fields untouched.
    """

    title: str | None = None
    status: str | None = None
    description: str | None = None
    priority: str | None = None
    due_date: str | None = None
    labels: tuple[str, ...] | None = None
    assignees: tuple[str, ...] | None = None
    milestone: str | None = None
    clear_priority: bool = False
    clear_due_date: bool = False
    clear_milestone: bool = False
    expected_fingerprint: tuple[int, int] | None = None


@runtime_checkable
class KanbanBoardSource(Protocol):
    """Async source protocol implemented by Local and Backlog.md board adapters."""

    async def load_snapshot(self, board_ref: BoardRef) -> BoardSnapshot:
        """Load the full column/card snapshot for ``board_ref``."""
        ...

    async def load_card_detail(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView | None:
        """Load full card details (including checklist items), or ``None`` if absent."""
        ...

    async def create_card(
        self, board_ref: BoardRef, payload: CardCreatePayload
    ) -> CardView:
        """Create a new card on ``board_ref`` and return the created card view."""
        ...

    async def update_card(
        self, board_ref: BoardRef, card_id: str, payload: CardUpdatePayload
    ) -> CardView:
        """Apply partial updates to ``card_id`` and return the updated card view."""
        ...

    async def move_card(
        self,
        board_ref: BoardRef,
        card_id: str,
        target_status: str,
        *,
        position: int | None = None,
    ) -> CardView:
        """Move ``card_id`` to ``target_status`` (optionally at ``position``)."""
        ...

    async def reorder_cards(
        self,
        board_ref: BoardRef,
        status: str,
        ordered_card_ids: Sequence[str],
    ) -> None:
        """Persist a new card ordering within ``status``."""
        ...

    async def archive_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Archive ``card_id`` out of the active board."""
        ...

    async def delete_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Delete ``card_id`` from the board (when supported by capabilities)."""
        ...

    async def toggle_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        checklist_id: str,
        item_id: str,
        checked: bool,
    ) -> CardView:
        """Set one checklist item's checked state and return the updated card view."""
        ...

    async def add_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        text: str,
        *,
        checklist_id: str | None = None,
    ) -> CardView:
        """Append a checklist item to ``card_id`` and return the updated card view."""
        ...


__all__ = [
    "CardCreatePayload",
    "CardUpdatePayload",
    "KanbanBoardSource",
    "ReadOnlyBoardError",
    "StaleCardConflictError",
]
