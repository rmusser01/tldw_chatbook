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
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_trace_repository import ConsoleTraceRepository

#: The call each surface row of a segment was appended under: the call whose
#: boundary directly precedes the event that wrote the row. No index finds a
#: row's event, so the segment's events are read once and the rows found from
#: them; CROSS JOIN keeps that order on a database without statistics.
_APPENDED_UNDER_SQL = """SELECT n.sequence, c.owner_id, c.turn_id
  FROM console_trace_events e
  CROSS JOIN console_trace_surface_nodes n ON n.node_id = COALESCE(
       e.surface_node_id,
       (SELECT r.replacement_node_id FROM console_trace_surface_replacements r
         WHERE r.replacement_id = e.surface_replacement_id))
  LEFT JOIN console_trace_calls c ON c.call_id = (
       SELECT b.call_id FROM console_trace_events b
        WHERE b.segment_id = e.segment_id AND b.event_type = 'call_boundary'
          AND b.sequence < e.sequence ORDER BY b.sequence DESC LIMIT 1)
 WHERE e.segment_id = ? AND e.event_type IN ('surface_append', 'surface_replace')
   AND n.segment_id = e.segment_id AND n.sequence BETWEEN ? AND ?"""

_SEGMENT_ROWS_SQL = """SELECT sequence FROM console_trace_surface_nodes
 WHERE segment_id = ? AND sequence BETWEEN ? AND ?"""

#: What the branch proof reads: one saved message, and the chat's active leaf.
_SAVED_MESSAGE_SQL = """SELECT parent_message_id, role, deleted,
       CASE WHEN json_valid(metadata_json)
            THEN json_extract(metadata_json, '$.root_fork') END
  FROM messages WHERE id = ? AND conversation_id = ?"""
_ACTIVE_LEAF_SQL = "SELECT active_leaf_message_id FROM conversations WHERE id = ?"

#: What records a turn's user row when its request transformed it.
_TRANSFORMED_USER = frozenset({"active_request", "prompt_mixins"})

# Where a row's turn stands to the retried turn.
_OWN, _OFF_BRANCH, _EARLIER, _LATER = "own", "off_branch", "earlier", "later"


class _SavedTurns:
    """Places saved turns against the retried turn's branch.

    The retried turn is the branch's last: its press found no later message on
    the active path (``freeze_retry_capture``). So the branch is the way up
    from the turn's message, and another turn is off it when the saved messages
    prove that it is not above: its user message is deleted, or its way up
    joins the branch. A turn that the chat's saved active leaf hangs below,
    after the retried one, contradicts the press and refuses.
    """

    def __init__(
        self,
        cursor: sqlite3.Cursor,
        conversation_id: str,
        turn_id: str,
    ) -> None:
        self._cursor = cursor
        self._conversation_id = conversation_id
        self._turn_id = turn_id
        self._rows: dict[str, tuple | None] = {}
        self._branch: dict[str, None] | None = None  # the turn and those above
        self._after: frozenset[str] = frozenset()  # those down to the saved leaf

    def _row(self, message_id: str) -> tuple | None:
        if message_id not in self._rows:
            self._rows[message_id] = self._cursor.execute(
                _SAVED_MESSAGE_SQL, (message_id, self._conversation_id)
            ).fetchone()
        return self._rows[message_id]

    def _is_user(self, message_id: str) -> bool:
        row = self._row(message_id)
        return row is not None and row[1] == "user"

    def _way_up(self, message_id: str, done: Callable[[str], bool]) -> list[str]:
        """The message and those above it, to the first one ``done`` accepts."""
        way = {message_id: None}
        step: str | None = message_id
        while not done(step) and (row := self._row(step)) is not None:
            step = row[0]
            if step is None or step in way:
                break
            way[step] = None
        return list(way)

    def place(self, message_id: str | None, *, user: bool) -> str | None:
        """Place the turn of a saved message, or None when nothing proves it.

        ``user``: the trace holds the message as a user message.
        """
        if message_id is None:
            return None
        turn = self._way_up(message_id, self._is_user)[-1]
        if not self._is_user(turn) or (user and turn != message_id):
            return None
        if turn == self._turn_id:
            return _OWN
        if self._branch is None:
            self._branch = self._read_branch()
        branch = self._branch
        if turn in branch:
            return _EARLIER
        if self._row(turn)[2]:
            return _OFF_BRANCH
        if turn in self._after:
            return _LATER
        way = self._way_up(turn, branch.__contains__)
        if any((row := self._row(step)) is None or row[2] for step in way):
            return None
        if way[-1] not in branch:
            # Another root: a branch of the first message, unless it is an old
            # row saved without its parent (console_legacy_flat_roots).
            root = self._row(next(reversed(branch)))
            forked = self._row(way[-1])[3] or (root is not None and root[3])
            return _OFF_BRANCH if forked else None
        return _OFF_BRANCH

    def _read_branch(self) -> dict[str, None]:
        (leaf,) = self._cursor.execute(
            _ACTIVE_LEAF_SQL, (self._conversation_id,)
        ).fetchone() or (None,)
        if leaf is not None:
            way = self._way_up(leaf, lambda step: step == self._turn_id)
            if way[-1] == self._turn_id:
                self._after = frozenset(way[:-1])
        return dict.fromkeys(self._way_up(self._turn_id, lambda _step: False))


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
    """Whether a Retry's re-record removes only rows it may (ADR-337, point 5).

    Rows before the turn's own user row are history, which the rewritten tail
    proves. After it a row may go when it was appended under a call of the
    turn's run set (every call of the turn under this owner: the failed runs,
    their fallback chains and resends, the runs of cards and earlier Retries),
    was inherited from a fork's source, or belongs to a turn that the saved
    messages prove is no longer on the active branch (owner decision
    2026-11-29). A row of another turn still on the branch never goes. The
    whole range is one link (256 stored sequences), as for a fallback chain's
    rewrite.

    The dispatch binding rechecks the surface head and the request's own
    branch, not this: the ledger is append-only, and the saved messages read
    here change only by an Undo (or a branch switch) in between. That ends as
    one right after the Retry, or after a Regenerate, does: the trace holds the
    request that was sent, the dropped rows' calls keep theirs, and the next
    message has to prove its branch again, or stops at the trace card.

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
    owner = repository.get_owner(cursor, owner_id)
    if (
        len(links) > 1
        or turn_id is None
        or owner is None
        or owner.conversation_id is None
    ):
        return False
    sequences = [sequence for _ordinal, sequence, _key in removed]
    bounds = (segment_id, min(sequences), max(sequences))
    appended = {
        row[0]: (None, None) for row in cursor.execute(_SEGMENT_ROWS_SQL, bounds)
    }
    for sequence, call_owner, call_turn in cursor.execute(_APPENDED_UNDER_SQL, bounds):
        appended[sequence] = (call_owner, call_turn)
    turns = _SavedTurns(cursor, owner.conversation_id, turn_id)
    in_turn = False
    for _ordinal, sequence, (source, kind, reference) in removed:
        if sequence not in appended:
            continue  # inherited from a fork's source
        call_owner, call_turn = appended[sequence]
        call = None
        if call_owner == owner_id:
            call = _OWN if call_turn == turn_id else turns.place(call_turn, user=True)
        row = call
        if kind == "revision":
            revision = repository.get_semantic_revision(cursor, reference)
            message = None if revision is None else revision.source_message_id
            if message == turn_id:
                in_turn = True
                continue
            row = None
            if revision is not None:
                row = turns.place(message, user=revision.normalized_role == "user")
        elif call == _OWN and source in _TRANSFORMED_USER:
            in_turn = True
        if in_turn:
            if row != _OFF_BRANCH and not {row, call} <= {_OWN, _OFF_BRANCH}:
                return False
        elif row == _LATER:
            return False
    return True


__all__ = [
    "record_redispatch",
    "redispatch_recorded",
    "removes_only_its_turn",
]
