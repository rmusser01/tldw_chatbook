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
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.console_trace_provenance import RequestRouteTraceProvenance

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository

#: The call each surface row of a segment was appended under: the call whose
#: boundary directly precedes the event that wrote the row.
_APPENDED_UNDER_SQL = """SELECT n.sequence, c.owner_id, c.turn_id
  FROM console_trace_surface_nodes n
  LEFT JOIN console_trace_surface_replacements r
    ON r.replacement_node_id = n.node_id AND r.segment_id = n.segment_id
  LEFT JOIN console_trace_events e ON e.segment_id = n.segment_id AND (
       (e.surface_node_id = n.node_id AND e.event_type = 'surface_append')
    OR (e.surface_replacement_id = r.replacement_id
        AND e.event_type = 'surface_replace'))
  LEFT JOIN console_trace_calls c ON c.call_id = (
       SELECT b.call_id FROM console_trace_events b
        WHERE b.segment_id = e.segment_id AND b.event_type = 'call_boundary'
          AND b.sequence < e.sequence ORDER BY b.sequence DESC LIMIT 1)
 WHERE n.segment_id = ? AND n.sequence BETWEEN ? AND ?"""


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
        effects: The send's postcommit effects before this run, or None.

    Returns:
        The request, marked as a re-dispatch when an earlier run of the send
        began: the trace card's Retry, or a Retry response that resumes the
        held request. The reservation records it only when that run left a
        call.
    """
    if effects is None or not effects.completed:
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


def removes_only_its_turn(
    repository: ConsoleTraceRepository,
    cursor: sqlite3.Cursor,
    *,
    owner_id: str,
    segment_id: str,
    turn_id: str | None,
    removed: Sequence[tuple[int, int, tuple[str, str, str]]],
    links: Sequence[object],
) -> bool:
    """Whether a Retry's re-record removes only rows of its turn's run set.

    The set is every call of the turn under this owner (the failed runs, their
    fallback chains and resends, the runs of cards and earlier Retries): each
    row from the turn's own first row on must have been appended under one of
    them (or be inherited from a fork's source), and none may be another
    turn's saved user row. Rows before it are history the rewritten tail
    proves. The range is one link (256 stored sequences), as for a fallback
    chain's rewrite (ADR-337 amendment 2026-11-29, points 4 and 5). The ledger
    is append-only, so the dispatch binding, which rechecks the surface head,
    need not read it again.

    Args:
        repository: The trace repository.
        cursor: Cursor in the reservation transaction.
        owner_id: The call's owner.
        segment_id: The call's segment.
        turn_id: The call's turn.
        removed: The removed surface entries: (ordinal, sequence, key).
        links: The links the removed range needs.

    Returns:
        True when the re-record may remove them.
    """
    if not removed:
        return True
    if len(links) > 1:
        return False
    sequences = [sequence for _ordinal, sequence, _key in removed]
    appended = {
        int(row[0]): (row[1], row[2])
        for row in cursor.execute(
            _APPENDED_UNDER_SQL, (segment_id, min(sequences), max(sequences))
        ).fetchall()
    }
    own = (owner_id, turn_id)
    in_turn = False
    for _ordinal, sequence, key in removed:
        under = appended.get(sequence, own)
        user_row = False
        if key[1] == "revision":
            revision = repository.get_semantic_revision(cursor, key[2])
            user_row = revision is None or (
                revision.normalized_role == "user"
                and revision.source_message_id != turn_id
            )
        if in_turn and (user_row or under != own):
            return False
        in_turn = in_turn or appended.get(sequence) == own
    return True


__all__ = [
    "mark_redispatch",
    "record_redispatch",
    "redispatch_recorded",
    "removes_only_its_turn",
    "resumed_trace_request",
]
