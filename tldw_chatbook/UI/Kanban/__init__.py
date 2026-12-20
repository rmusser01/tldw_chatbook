"""Kanban board UI package (TASK-18934, ADR-237, ADR-414).

Board TUI ported and adapted from backlog-md-py's ``src/backlog_py/tui``
(``models.py`` / ``widgets.py`` / ``screens.py`` / ``app.py`` @ main
39e66a8), extended with multi-source local + Backlog.md support.

Uses PEP-562 lazy exports (matching ``Kanban_Interop/__init__.py``) so
importing pure leaf submodules such as ``board_models`` never eagerly
pulls in Textual widgets or ``KanbanBoardScreen`` (preventing circular
imports with ``Kanban_Interop.board_source`` and protecting ADR-097 boot
import budgets).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BoardCapabilities": (".board_models", "BoardCapabilities"),
    "BoardColumn": (".board_widgets", "BoardColumn"),
    "BoardFilterBar": (".board_widgets", "BoardFilterBar"),
    "BoardHeader": (".board_widgets", "BoardHeader"),
    "BoardRef": (".board_models", "BoardRef"),
    "BoardSnapshot": (".board_models", "BoardSnapshot"),
    "CardInspector": (".board_widgets", "CardInspector"),
    "CardView": (".board_models", "CardView"),
    "CardWidget": (".board_widgets", "CardWidget"),
    "ChecklistItemView": (".board_models", "ChecklistItemView"),
    "FilterState": (".board_models", "FilterState"),
    "KanbanBoardScreen": (".kanban_board_screen", "KanbanBoardScreen"),
    "SelectionState": (".board_models", "SelectionState"),
    "filter_snapshot": (".board_models", "filter_snapshot"),
    "select_after_refresh": (".board_models", "select_after_refresh"),
}

__all__ = [
    "BoardCapabilities",
    "BoardColumn",
    "BoardFilterBar",
    "BoardHeader",
    "BoardRef",
    "BoardSnapshot",
    "CardInspector",
    "CardView",
    "CardWidget",
    "ChecklistItemView",
    "FilterState",
    "KanbanBoardScreen",
    "SelectionState",
    "filter_snapshot",
    "select_after_refresh",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, symbol_name = target
    value = getattr(import_module(module_name, __name__), symbol_name)
    globals()[name] = value
    return value
