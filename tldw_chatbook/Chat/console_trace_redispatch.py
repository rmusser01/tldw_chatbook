"""The trace's record of a turn dispatched again (TASK-33621.181).

ADR-337 amendment 2026-11-29 (owner-approved). When a first call dispatches a
turn again, its reservation writes a ``turn_boundary`` event for that turn
directly before its ``call_boundary``, in the same transaction. The mix-in
binding, its reader, the rule for a trace card's Retry and the rule for
unresolved calls read that record; before it, they inferred a re-dispatch from
a later first call that no mix-in attempt was bound to.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_trace_provenance import RequestRouteTraceProvenance

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository


def mark_redispatch(request: Any) -> Any:
    """Mark a frozen Capture-On request as dispatching its turn again.

    Args:
        request: The frozen ``PreparedConsoleRequest``, or None.

    Returns:
        The same request with the mark on its route descriptor (None stays).
    """
    if request is None or request.provenance is None:
        return request
    return replace(
        request,
        provenance=replace(
            request.provenance,
            metadata=tuple(
                replace(item, redispatch=True)
                if type(item) is RequestRouteTraceProvenance
                else item
                for item in request.provenance.metadata
            ),
        ),
    )


def resumed_trace_request(request: Any, effects: Any) -> Any:
    """Return an accepted send's request as a resume dispatches it.

    Args:
        request: The accepted send's frozen Capture-On request, or None.
        effects: The send's postcommit effects before this resume, or None.

    Returns:
        The request, marked as a re-dispatch when an earlier run of the send
        had reached its dispatch checkpoint: the trace card's Retry. The
        reservation records it only when that run left a call.
    """
    if effects is None or "checkpoint_transition" not in effects.completed:
        return request
    return mark_redispatch(request)


def record_redispatch(
    repository: ConsoleTraceRepository,
    cursor: sqlite3.Cursor,
    *,
    segment_id: str,
    sequence: int,
    owner_id: str,
    turn_id: str,
    call_id: str,
) -> int:
    """Record that a reserved first call dispatches its turn again.

    Args:
        repository: The trace repository.
        cursor: Cursor in the reservation transaction.
        segment_id: The call's segment.
        sequence: The segment's next event sequence.
        owner_id: The call's owner.
        turn_id: The call's turn.
        call_id: The reserved call.

    Returns:
        The sequence of the call's own boundary: one later when the turn
        already holds a call under this owner, else ``sequence`` (a turn the
        trace never saw is dispatched, not dispatched again).
    """
    if (
        cursor.execute(
            "SELECT 1 FROM console_trace_calls WHERE owner_id = ? AND turn_id = ? "
            "AND call_id <> ? LIMIT 1",
            (owner_id, turn_id, call_id),
        ).fetchone()
        is None
    ):
        return sequence
    repository.append_event(
        cursor,
        segment_id=segment_id,
        sequence=sequence,
        event_type="turn_boundary",
        turn_id=turn_id,
    )
    return sequence + 1


def redispatch_recorded(cursor: sqlite3.Cursor, call_id: str, turn_id: str) -> bool:
    """Whether ``call_id`` was recorded as dispatching ``turn_id`` again."""
    return (
        cursor.execute(
            "SELECT 1 FROM console_trace_events b JOIN console_trace_events r "
            "ON r.segment_id = b.segment_id AND r.sequence = b.sequence - 1 "
            "WHERE b.call_id = ? AND b.event_type = 'call_boundary' "
            "AND r.event_type = 'turn_boundary' AND r.turn_id = ? LIMIT 1",
            (call_id, turn_id),
        ).fetchone()
        is not None
    )


__all__ = [
    "mark_redispatch",
    "record_redispatch",
    "redispatch_recorded",
    "resumed_trace_request",
]
