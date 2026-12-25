"""Results a wake left for review, and the user's explicit way on (ADR-135).

Nothing here replays an attempt. A send is new user work: its own chain, its own
finite allowance and one new attempt that names the held results. The earlier
attempt keeps its claim until the new one is accepted, so a send that never
began frees nothing for automatic delivery (TASK-48481).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from .automatic_work import (
    HELD_SEND_SUBMISSION_PREFIX,
    AutomaticWakeAttempt,
    AutomaticWorkLedger,
    AutomaticWorkLimits,
    AutomaticWorkRefused,
)

if TYPE_CHECKING:
    from .AgentRuns_DB import AgentRunsDB

#: Reasons recorded only when the reply's own model call never went out.
_NOT_REACHED = frozenset({"reply_not_started", "source_branch_changed"})


class HeldResult(NamedTuple):
    """One undelivered result that only the user may send or dismiss."""

    run_id: str
    chain_id: str
    reason: str
    #: An earlier wake with this result may have reached the model.
    may_have_reached: bool


def held_results(db: AgentRunsDB, conversation_id: str) -> tuple[HeldResult, ...]:
    """List a chat's held results, oldest first.

    Args:
        db: The run store of the chat.
        conversation_id: The chat.

    Returns:
        Undelivered results whose chain or last wake is in review and which no
        open wake carries. Goal and workflow work is left out.
    """
    with db.connection() as conn:
        return _held(db.automatic_work, conn, conversation_id)


def prepare_held_send(
    ledger: AutomaticWorkLedger,
    conversation_id: str,
    *,
    attempt_id: str,
    owner_id: str,
    session_id: str,
    run_ids: Sequence[str],
    limits: AutomaticWorkLimits,
) -> AutomaticWakeAttempt:
    """Prepare the one new attempt that a user's send asks for.

    Args:
        ledger: The ledger holding the results.
        conversation_id: The chat they belong to.
        attempt_id: Identity of the new attempt.
        owner_id: The current runtime owner.
        session_id: The session receiving the turn.
        run_ids: The held results to send.
        limits: The allowance of the new chain.

    Returns:
        The prepared attempt, on a chain of its own.

    Raises:
        AutomaticWorkRefused: A result is no longer held, a wake is open in the
            chat, or the limits allow no turn. Nothing is written then.
    """
    selected = tuple(sorted(set(run_ids)))
    with ledger.transaction() as conn:
        ledger._check_runtime_owner(conn, owner_id)
        if ledger._target_active(conn, conversation_id):
            raise AutomaticWorkRefused("conversation_wake_active")
        held = {item.run_id for item in _held(ledger, conn, conversation_id)}
        if not selected or not held.issuperset(selected):
            raise AutomaticWorkRefused("result_not_held")
        chain_id = ledger._create_chain(
            conn,
            conversation_id,
            root_submission_id=HELD_SEND_SUBMISSION_PREFIX + attempt_id,
            limits=limits,
        )
        ledger._check_admission(
            conn, chain_id, kind="generation", amount=1, limits=limits
        )
        now, reservation_id = ledger._wall_clock(), uuid4().hex
        conn.execute(
            "INSERT INTO automatic_work_reservations (id, chain_id, owner_id, kind, "
            "amount, state, created_at, updated_at) "
            "VALUES (?, ?, ?, 'generation', 1, 'reserved', ?, ?)",
            (reservation_id, chain_id, owner_id, now, now),
        )
        conn.execute(
            "INSERT INTO automatic_wake_attempts (id, chain_id, conversation_id, "
            "session_id, owner_id, generation_reservation_id, run_ids_json, state, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'prepared', ?)",
            (
                attempt_id,
                chain_id,
                conversation_id,
                session_id,
                owner_id,
                reservation_id,
                json.dumps(selected),
                now,
            ),
        )
    return ledger.read_attempt(attempt_id, owner_id=owner_id)


def dismiss_held_results(
    ledger: AutomaticWorkLedger, conversation_id: str, run_ids: Collection[str]
) -> tuple[str, ...]:
    """Stop owing these held results to Main; the runs keep everything else.

    Args:
        ledger: The ledger holding the results.
        conversation_id: The chat they belong to.
        run_ids: The results the user dismissed.

    Returns:
        The results that were still held, and are now settled.
    """
    from .AgentRuns_DB import _now_iso

    with ledger.transaction() as conn:
        dismissed = tuple(
            item.run_id
            for item in _held(ledger, conn, conversation_id)
            if item.run_id in run_ids
        )
        conn.executemany(
            "UPDATE agent_runs SET wake_delivered_at=? WHERE id=?",
            [(_now_iso(), run_id) for run_id in dismissed],
        )
    return dismissed


def unconfirmed_chains(db: AgentRunsDB, conversation_id: str) -> frozenset[str]:
    """Name the chains with a queued agent whose end is not confirmed or reviewed."""
    with db.connection() as conn:
        return frozenset(
            row[0]
            for row in conn.execute(
                "SELECT work_chain_id FROM agent_runs WHERE conversation_id=? "
                "AND launch_origin='queued_user' AND queued_settled_at IS NULL "
                "AND wake_delivered_at IS NULL",
                (conversation_id,),
            )
        )


def _held(
    ledger: AutomaticWorkLedger, conn: sqlite3.Connection, conversation_id: str
) -> tuple[HeldResult, ...]:
    attempts = conn.execute(
        "SELECT * FROM automatic_wake_attempts WHERE conversation_id=? "
        "AND state IN ('prepared', 'accepted', 'review_required') "
        "ORDER BY created_at, rowid",
        (conversation_id,),
    ).fetchall()
    found = []
    for row in ledger._db.pending_wake_results(conversation_id):
        chain_id = row["work_chain_id"]
        if chain_id is None:
            continue
        root = ledger._allowance_chain(conn, chain_id)
        tries = [a for a in attempts if row["id"] in json.loads(a["run_ids_json"])]
        if (
            any(a["state"] != "review_required" for a in tries)
            or (root["status"] != "review_required" and not tries)
            or root["root_submission_id"].startswith(("goal:", "workflow:"))
        ):
            continue
        last = ledger._allowance_chain(conn, tries[-1]["chain_id"]) if tries else root
        found.append(
            HeldResult(
                row["id"],
                chain_id,
                last["pause_reason"] or "review_required",
                any(_may_have_reached(ledger, conn, a) for a in tries),
            )
        )
    return tuple(found)


def _may_have_reached(
    ledger: AutomaticWorkLedger, conn: sqlite3.Connection, attempt: sqlite3.Row
) -> bool:
    """Whether an attempt in review may have reached the model; True if unsure."""
    if attempt["accepted_at"] is None:
        return False
    root = ledger._allowance_chain(conn, attempt["chain_id"])
    if root["pause_reason"] not in _NOT_REACHED:
        return True
    # The reason is stored once per allowance: it proves nothing about two attempts.
    return (
        conn.execute(
            "SELECT 1 FROM automatic_wake_attempts a "
            "JOIN automatic_work_chains c ON c.id=a.chain_id "
            "WHERE a.id!=? AND a.state='review_required' AND a.accepted_at IS NOT NULL "
            "AND (c.id=? OR c.allowance_root_chain_id=?) LIMIT 1",
            (attempt["id"], root["id"], root["id"]),
        ).fetchone()
        is not None
    )
