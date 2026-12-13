"""Per-source checked-row accumulator for the Library multi-select export.

Pure and Textual-free: the screen owns one instance per browsable source
(media/conversations/notes) and drives it from the row-press handlers, then
turns the checked ids into an ``ExportScope`` for the export canvas.
"""

from __future__ import annotations

from typing import Iterable

from tldw_chatbook.Library.library_export_scope import ExportScope


class RowSelection:
    def __init__(self, kind: str) -> None:
        # kind is one of "media" | "conversations" | "notes" — the ExportScope
        # single-source kind these ids belong to.
        self._kind = kind
        # TASK-34000.32 (ADR-067 amendment 2026-12-11): insertion-ordered, so
        # a Media basket's bulk actions run in the order the user selected.
        # ``ids`` stays a frozenset for every existing reader.
        self._ids: dict[str, None] = {}

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(self._ids)

    @property
    def ordered_ids(self) -> tuple[str, ...]:
        """The selected ids, in the order they were first selected."""
        return tuple(self._ids)

    @property
    def count(self) -> int:
        return len(self._ids)

    def is_selected(self, row_id: str) -> bool:
        return row_id in self._ids

    def toggle(self, row_id: str) -> None:
        if not row_id:
            return
        if row_id in self._ids:
            del self._ids[row_id]
        else:
            self._ids[row_id] = None

    def select_all(self, rendered_ids: Iterable[str]) -> None:
        for row_id in rendered_ids:
            if row_id:
                self._ids.setdefault(row_id, None)

    def clear(self) -> None:
        self._ids.clear()

    def discard_all(self, row_ids: Iterable[str]) -> None:
        """Drop ``row_ids`` -- a completed action's trashed or refused ids."""
        for row_id in row_ids:
            self._ids.pop(row_id, None)

    def reconcile(self, rendered_ids: Iterable[str]) -> None:
        """Drop any selected id no longer present in the rendered rows."""
        keep = set(rendered_ids)
        self._ids = {row_id: None for row_id in self._ids if row_id in keep}

    def export_scope(self) -> ExportScope:
        return ExportScope(kind=self._kind, ids=tuple(sorted(self._ids)))
