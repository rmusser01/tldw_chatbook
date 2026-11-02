"""Automation run-state service + retrieval digest (TASK-38576, ADR-238).

Per-definition run intelligence -- watermarks, monitor digests, scratch
("notepad") entries -- is LOCAL execution state and never syncs (ADR-238
decision 1). This module is the single service surface over the
``automation_run_state`` KV table (schema v8):

- ``RunStateService`` (sync; async callers wrap DB access in
  ``asyncio.to_thread`` per the scheduler loop's convention): JSON
  round-trips, reserved-key enforcement, and fail-soft writes -- run
  state is an optimization, never a correctness dependency, so a write
  that cannot happen logs and gets out of the way.
- ``digest_retrieval_results``: the order-stable digest the monitor gate
  compares between fires. Retrieval order is not stable, so the digest
  sorts by ``(source_id, chunk_id)`` and folds in a snippet hash plus any
  per-item modification timestamp the result row's provenance exposes
  (the cheapest defense against the snippet-window blind spot, ADR-238
  decision 5).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger

#: Namespaced keys owned by the run-intelligence features themselves --
#: never surfaced through ``RunStateService.scratch`` (the user-visible
#: notepad subset is every NON-reserved key). Enforced by the service,
#: not the schema (ADR-238): the table stays a dumb KV.
RESERVED_KEYS = frozenset(
    {
        "watermark.last_success",
        "monitor.enabled",
        "monitor.digest",
        "monitor.digest_at",
    }
)

_WATERMARK_LAST_SUCCESS = "watermark.last_success"


class RunStateService:
    """Fail-soft JSON KV access to one scheduler DB's run state.

    Sync by design: the dispatch path calls from async contexts through
    ``asyncio.to_thread`` (the loop's convention), and the underlying
    ``ScheduledTasksDB`` is thread-safe per-operation.
    """

    def __init__(self, db: Any) -> None:
        """
        Args:
            db: A ``ScheduledTasksDB`` (schema v8).
        """
        self._db = db

    def get(self, definition_id: str, key: str, default: Any = None) -> Any:
        """Return the stored JSON value for ``key``, or ``default``."""
        value = self._db.get_automation_run_state(definition_id, key)
        return default if value is None else value

    def set(self, definition_id: str, key: str, value: Any) -> None:
        """Store ``value`` under ``key``; fail-soft on anything runtime.

        Unserializable values and DB errors log a warning and return --
        a run never fails because its notepad could not be written. The
        one deliberate exception is the 8 KiB serialized-value bound,
        which raises ``ValueError`` (a caller-sized value crossed a
        documented limit; that is programmer error, not a runtime fault).
        """
        try:
            # Pre-serialize here (final review 2026-11-02): `json.dumps`
            # itself raises ValueError("Circular reference detected") for a
            # self-referential value, and that is a runtime fault to
            # swallow like any other unserializable value -- without this
            # pre-pass it escaped the fail-soft contract through the
            # bound's `ValueError` re-raise below.
            json.dumps(value)
        except Exception as exc:  # noqa: BLE001 -- fail-soft by design
            logger.warning(
                "Run-state write failed for definition {} key {}: {}",
                definition_id, key, exc,
            )
            return
        try:
            self._db.set_automation_run_state(definition_id, key, value)
        except ValueError:
            # The size bound (see the DB layer) is a contract, not a fault.
            raise
        except Exception as exc:  # noqa: BLE001 -- fail-soft by design
            logger.warning(
                "Run-state write failed for definition {} key {}: {}",
                definition_id, key, exc,
            )

    def set_reserved(self, definition_id: str, key: str, value: Any) -> None:
        """``set`` for reserved keys only; scratch keys are rejected.

        Raises:
            ValueError: If ``key`` is not in ``RESERVED_KEYS``.
        """
        if key not in RESERVED_KEYS:
            raise ValueError(f"{key!r} is not a reserved run-state key")
        self.set(definition_id, key, value)

    def watermark_success(self, definition_id: str, ts: str) -> None:
        """Stamp ``watermark.last_success`` with a UTC ISO timestamp."""
        self.set_reserved(definition_id, _WATERMARK_LAST_SUCCESS, ts)

    def scratch(self, definition_id: str) -> dict[str, Any]:
        """Return every non-reserved key's value for the definition."""
        state = self._db.list_automation_run_state(definition_id)
        return {
            key: value for key, value in state.items() if key not in RESERVED_KEYS
        }


def digest_retrieval_results(rows: Sequence[Any]) -> str:
    """Digest a retrieval result set, stable under row reordering.

    Each row contributes ``(source_id, chunk_id, modified_at or "",
    sha256(snippet))``; the entries are sorted (retrieval order is not
    stable and must not be part of the digest) and the ``repr`` of the
    sorted list is hashed. ``modified_at`` is read out of
    ``row.provenance`` when it is a mapping carrying that key.

    Args:
        rows: Retrieval result rows (``LibraryRagResultRow``-shaped:
            ``source_id``/``chunk_id``/``snippet`` attributes, optional
            ``provenance`` mapping).

    Returns:
        A hex sha256 digest of the result set's content.
    """
    entries = sorted(
        (
            str(getattr(row, "source_id", None) or ""),
            str(getattr(row, "chunk_id", None) or ""),
            _provenance_modified_at(row),
            hashlib.sha256(
                str(getattr(row, "snippet", None) or "").encode("utf-8")
            ).hexdigest(),
        )
        for row in rows
    )
    return hashlib.sha256(repr(entries).encode("utf-8")).hexdigest()


def _provenance_modified_at(row: Any) -> str:
    """Best-effort ``modified_at`` out of a row's provenance, or ``""``."""
    provenance = getattr(row, "provenance", None)
    if isinstance(provenance, Mapping):
        modified = provenance.get("modified_at")
        if modified is not None:
            return str(modified)
    return ""
