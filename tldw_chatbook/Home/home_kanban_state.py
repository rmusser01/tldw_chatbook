"""Pure state and preference contracts for the Home Kanban column widget.

Kept strictly lightweight with stdlib-only imports so booting Home never pulls
in ``Kanban_Interop``, ``tldw_api``, or ``LocalKanbanService`` (ADR-097).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

HOME_KANBAN_DEFAULT_MAX_ITEMS = 8
HOME_KANBAN_MIN_ITEMS = 1
HOME_KANBAN_MAX_ITEMS = 25
PREFERRED_DEFAULT_COLUMNS: tuple[str, ...] = ("to do", "upcoming")

HomeKanbanStatus = Literal[
    "loading",
    "ready",
    "empty",
    "unconfigured",
    "unavailable",
]


@dataclass(frozen=True)
class HomeKanbanPreferences:
    """Persisted configuration for the Home screen Kanban column panel."""

    board_key: str = ""
    column_name: str = ""
    max_items: int = HOME_KANBAN_DEFAULT_MAX_ITEMS


def _coerce_stripped_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _coerce_max_items(value: Any) -> int:
    if isinstance(value, bool):
        return HOME_KANBAN_DEFAULT_MAX_ITEMS
    parsed: int
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return HOME_KANBAN_DEFAULT_MAX_ITEMS
        try:
            parsed = int(stripped)
        except ValueError:
            return HOME_KANBAN_DEFAULT_MAX_ITEMS
    else:
        return HOME_KANBAN_DEFAULT_MAX_ITEMS
    return max(HOME_KANBAN_MIN_ITEMS, min(HOME_KANBAN_MAX_ITEMS, parsed))


def coerce_home_kanban_preferences(raw: Any) -> HomeKanbanPreferences:
    """Normalize stored Home Kanban column preferences.

    Args:
        raw: Dict-like persisted preferences payload.

    Returns:
        Validated ``HomeKanbanPreferences`` with stripped strings and
        ``max_items`` clamped to ``HOME_KANBAN_MIN_ITEMS..HOME_KANBAN_MAX_ITEMS``.
    """
    if not isinstance(raw, Mapping):
        return HomeKanbanPreferences()
    return HomeKanbanPreferences(
        board_key=_coerce_stripped_str(raw.get("board_key")),
        column_name=_coerce_stripped_str(raw.get("column_name")),
        max_items=_coerce_max_items(raw.get("max_items")),
    )


def serialize_home_kanban_preferences(
    preferences: HomeKanbanPreferences,
) -> dict[str, Any]:
    """Serialize Home Kanban preferences to a normalized config dictionary.

    Args:
        preferences: Preferences value to serialize.

    Returns:
        Dictionary suitable for TOML/JSON config persistence.
    """
    return {
        "board_key": _coerce_stripped_str(preferences.board_key),
        "column_name": _coerce_stripped_str(preferences.column_name),
        "max_items": _coerce_max_items(preferences.max_items),
    }


def pick_default_column_name(statuses: Sequence[str]) -> str:
    """Choose the default column name for a Kanban board.

    Prefers statuses matching ``PREFERRED_DEFAULT_COLUMNS`` (case-insensitive,
    whitespace-trimmed) in preference order, otherwise returns the first
    non-empty status, or ``""`` when none are available.

    Args:
        statuses: Ordered column/status names from a board.

    Returns:
        Selected column name, or ``""`` when ``statuses`` has no non-empty items.
    """
    cleaned = [
        status.strip()
        for status in statuses
        if isinstance(status, str) and status.strip()
    ]
    if not cleaned:
        return ""
    for preferred in PREFERRED_DEFAULT_COLUMNS:
        for status in cleaned:
            if status.casefold() == preferred:
                return status
    return cleaned[0]


@dataclass(frozen=True)
class HomeKanbanCardSummary:
    """Compact summary of a single Kanban card rendered in the Home panel."""

    card_id: str
    display_id: str
    title: str
    priority: str | None = None
    due_date: str | None = None
    checklist_done: int = 0
    checklist_total: int = 0


@dataclass(frozen=True)
class HomeKanbanColumnState:
    """Immutable view model for ``HomeKanbanColumnWidget``."""

    status: HomeKanbanStatus = "loading"
    board_key: str = ""
    board_name: str = ""
    source_kind: str = ""
    read_only: bool = False
    column_name: str = ""
    total_count: int = 0
    cards: tuple[HomeKanbanCardSummary, ...] = ()
    message: str = ""


__all__ = [
    "HOME_KANBAN_DEFAULT_MAX_ITEMS",
    "HOME_KANBAN_MAX_ITEMS",
    "HOME_KANBAN_MIN_ITEMS",
    "HomeKanbanCardSummary",
    "HomeKanbanColumnState",
    "HomeKanbanPreferences",
    "HomeKanbanStatus",
    "PREFERRED_DEFAULT_COLUMNS",
    "coerce_home_kanban_preferences",
    "pick_default_column_name",
    "serialize_home_kanban_preferences",
]
