"""Atomic receipt and storage lifetime for native queued delegation."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import closing, contextmanager
from threading import RLock
from typing import Any, NamedTuple

from tldw_chatbook.Agents.agent_models import TERMINAL_RUN_STATUSES, QueuedChildReceipt

from .automatic_work import (
    QUEUED_WORK_SUBMISSION_PREFIX,
    AutomaticWorkLimits,
    _identity,
    sent_chain_ids,
    sent_run_ids,
)
from .store_kernel import SQLiteStoreKernel


class AgentRunStoreKernel(SQLiteStoreKernel):
    """Keep one serialized connection for each AgentRuns memory store."""

    def _init_store_kernel(self):
        super()._init_store_kernel()
        self._memory_run_lock = RLock()
        self._memory_run_connection = None
        self._memory_run_closed = False

    def _held_connection(self, *, operation_deadline=None):
        if not self.is_memory_db:
            return super()._held_connection(operation_deadline=operation_deadline)
        if self._memory_run_closed:
            raise sqlite3.ProgrammingError("AgentRuns memory store is closed")
        if self._memory_run_connection is None:
            self._memory_run_connection = self._get_connection()
            # Bound here because is_memory_db is not known at kernel init. Saved
            # stores keep the kernel's own close, whose identity and frame the
            # native source checks verify.
            self.close = self._close_memory_store
        return self._memory_run_connection

    @contextmanager
    def connection(self, *, operation_deadline=None):
        if self.is_memory_db:
            with self._memory_run_lock:
                yield self._held_connection(operation_deadline=operation_deadline)
        else:
            with super().connection(operation_deadline=operation_deadline) as conn:
                yield conn

    @contextmanager
    def transaction(self, *, immediate=None):
        if self.is_memory_db:
            with self._memory_run_lock:
                with super().transaction(immediate=immediate) as conn:
                    yield conn
        else:
            with super().transaction(immediate=immediate) as conn:
                yield conn

    def _close_memory_store(self):
        with self._memory_run_lock:
            if self._memory_run_connection is not None:
                self._memory_run_connection.close()
                self._memory_run_connection = None
            self._memory_run_closed = True


_RUN_FIELDS = (
    "task",
    "budget",
    "agent_definition",
    "resolved_provider",
    "resolved_model",
    "resolved_base_url",
    "resolved_params_json",
    "fallback_targets_json",
    "active_fallback_index",
)


class QueuedRunReceipts:
    """AgentRunsDB operations for queued receipt ownership and readback."""

    @contextmanager
    def _queued_attempt_connection(self: Any):
        if self.is_memory_db:
            with self.connection() as conn:
                yield conn
        else:
            from .AgentRuns_DB import core_operation

            with core_operation(self), closing(self._get_connection()) as conn:
                yield conn

    def read_queued_child_attempt(
        self: Any,
        *,
        entry_id: str,
        run_id: str,
        conversation_id: str,
        runtime_owner_id: str,
        definition_id: str,
        definition_fingerprint: str,
        owner_message_id: str,
        source_parent_message_id: str | None,
    ) -> QueuedChildReceipt | None:
        """Match exact launch evidence and its root in one fresh read."""
        root_submission = _identity(f"{QUEUED_WORK_SUBMISSION_PREFIX}{_identity(entry_id)}")
        with self._queued_attempt_connection() as conn:
            if conn.in_transaction:
                raise RuntimeError("queued acceptance writer is still active")
            rows = conn.execute(
                """SELECT o.owner_id AS current_owner, r.*, c.root_submission_id,
                          c.conversation_id AS root_conversation_id, c.allowance_root_chain_id,
                          EXISTS(SELECT 1 FROM automatic_work_chains WHERE root_submission_id=?)
                              AS submission_exists
                   FROM (SELECT 1)
                   LEFT JOIN automatic_work_runtime_owner AS o ON o.singleton=1
                   LEFT JOIN agent_runs AS r ON r.queued_entry_id=? OR r.id=?
                   LEFT JOIN automatic_work_chains AS c ON c.id=r.work_chain_id""",
                (root_submission, entry_id, run_id),
            ).fetchall()
        if len(rows) != 1:
            raise ValueError("queued launch observation unavailable")
        row = rows[0]
        if row["id"] is None:
            if row["submission_exists"]:
                raise ValueError("queued chain exists without its receipt")
            return None  # No row is no row, whoever owns the runtime now.
        if row["current_owner"] != runtime_owner_id:
            raise ValueError("queued launch observation unavailable")
        if (
            row["launch_origin"], row["agent_kind"], row["parent_run_id"],
            row["queued_entry_id"], row["id"], row["conversation_id"],
            row["queued_runtime_owner_id"], row["queued_definition_id"],
            row["definition_fingerprint"], row["queued_owner_message_id"],
            row["queued_source_parent_message_id"], row["root_submission_id"],
            row["root_conversation_id"], row["allowance_root_chain_id"],
        ) != (
            "queued_user", "subagent", None,
            entry_id, run_id, conversation_id, runtime_owner_id, definition_id,
            definition_fingerprint, owner_message_id, source_parent_message_id,
            root_submission, conversation_id, None,
        ):
            raise ValueError("queued launch observation conflicts with the original attempt")
        return _receipt(row)

    def accept_queued_child(
        self: Any,
        *,
        entry_id: str,
        run_id: str,
        conversation_id: str,
        runtime_owner_id: str,
        definition_id: str,
        definition_fingerprint: str,
        owner_message_id: str,
        source_parent_message_id: str | None,
        run_fields: Mapping[str, Any],
        on_rolled_back: Callable[[], None] | None = None,
    ) -> tuple[QueuedChildReceipt, bool]:
        """Commit a new allowance and run before returning first-entry authority.

        ``on_rolled_back`` is called before an exception leaves only when nothing
        can have been committed. An error from the commit itself is not proof.
        """
        from .AgentRuns_DB import _now_iso

        try:
            root_submission_id = _identity(
                f"{QUEUED_WORK_SUBMISSION_PREFIX}{_identity(entry_id)}"
            )
            for value in (
                run_id,
                conversation_id,
                runtime_owner_id,
                definition_id,
                definition_fingerprint,
                owner_message_id,
            ):
                _identity(value)
            if source_parent_message_id is not None:
                _identity(source_parent_message_id)
            if not isinstance(run_fields, Mapping) or set(run_fields) - set(
                _RUN_FIELDS
            ):
                raise ValueError("unsupported queued run fields")
            fields = dict(run_fields)
            if fields.get("budget") is not None:
                fields["budget"] = json.dumps(fields["budget"])
            fields.setdefault("active_fallback_index", 0)
            limits = AutomaticWorkLimits.from_settings()
            ledger = self.automatic_work
        except BaseException:
            if on_rolled_back is not None:
                on_rolled_back()  # No transaction began.
            raise
        with _proving_rollback(ledger, on_rolled_back) as conn:
            ledger._check_runtime_owner(conn, runtime_owner_id, required=True)
            existing = _receipt_row(conn, entry_id)
            if existing is not None:
                receipt = _receipt(existing)
                if (
                    receipt.conversation_id,
                    receipt.runtime_owner_id,
                    receipt.definition_id,
                    existing["definition_fingerprint"],
                    receipt.owner_message_id,
                    receipt.source_parent_message_id,
                ) != (
                    conversation_id,
                    runtime_owner_id,
                    definition_id,
                    definition_fingerprint,
                    owner_message_id,
                    source_parent_message_id,
                ):
                    raise ValueError("queued receipt scope conflict")
                return receipt, False
            if conn.execute(
                "SELECT 1 FROM automatic_work_chains WHERE root_submission_id=?",
                (root_submission_id,),
            ).fetchone():
                raise ValueError("queued chain already exists without its receipt")
            chain = ledger._create_chain(
                conn,
                conversation_id,
                root_submission_id=root_submission_id,
                limits=limits,
            )
            stamp = _now_iso()
            conn.execute(
                """INSERT INTO agent_runs (
                       id, conversation_id, agent_kind, status, created_at, updated_at,
                       work_chain_id, definition_fingerprint, launch_origin, queued_entry_id,
                       queued_runtime_owner_id, queued_definition_id, queued_owner_message_id,
                       queued_source_parent_message_id, task, budget, agent_definition,
                       resolved_provider, resolved_model, resolved_base_url, resolved_params_json,
                       fallback_targets_json, active_fallback_index
                   ) VALUES (?, ?, 'subagent', 'running', ?, ?, ?, ?, 'queued_user', ?,
                             ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    conversation_id,
                    stamp,
                    stamp,
                    chain,
                    definition_fingerprint,
                    entry_id,
                    runtime_owner_id,
                    definition_id,
                    owner_message_id,
                    source_parent_message_id,
                    *(fields.get(key) for key in _RUN_FIELDS),
                ),
            )
            return _receipt(_receipt_row(conn, entry_id)), True

    def get_queued_child_receipt(
        self: Any, entry_id: str, *, conversation_id: str, runtime_owner_id: str
    ) -> QueuedChildReceipt | None:
        """Read exact launch evidence without obtaining permission to execute."""
        _identity(entry_id)
        _identity(conversation_id)
        with self.connection() as conn:
            self.automatic_work._check_runtime_owner(
                conn, runtime_owner_id, required=True
            )
            row = _receipt_row(conn, entry_id)
            if row is None:
                return None
            receipt = _receipt(row)
            if (receipt.conversation_id, receipt.runtime_owner_id) != (
                conversation_id,
                runtime_owner_id,
            ):
                raise ValueError("queued receipt scope conflict")
            return receipt

    def queued_receipt_for_chain(
        self: Any, conversation_id: str, chain_id: str
    ) -> QueuedChildReceipt | None:
        """Find saved queued lineage without granting launch authority."""
        with self.connection() as conn:
            row = conn.execute(
                """SELECT root_submission_id FROM automatic_work_chains
                   WHERE id=? AND conversation_id=?""",
                (chain_id, conversation_id),
            ).fetchone()
            if row is None or not row[0].startswith(QUEUED_WORK_SUBMISSION_PREFIX):
                return None
            queued = _receipt_row(
                conn, row[0].removeprefix(QUEUED_WORK_SUBMISSION_PREFIX)
            )
            if queued is None:
                raise ValueError("queued chain receipt unavailable")
            receipt = _receipt(queued)
            if (receipt.conversation_id, receipt.work_chain_id) != (
                conversation_id,
                chain_id,
            ):
                raise ValueError("queued receipt scope conflict")
            return receipt

    def queued_wake_sources(
        self: Any, conversation_id: str, run_ids: Iterable[str]
    ) -> dict[str, frozenset[str] | None]:
        """Name the messages each run's news belongs under (TASK-41283).

        Args:
            conversation_id: The runs' conversation.
            run_ids: Runs whose result or report would wake the chat.

        Returns:
            Per run, the queued request it goes back to and the reply of every
            wake between them. Empty for work no queued request began; ``None``
            when queued work cannot name them, so it belongs on no branch.
        """
        sources: dict[str, frozenset[str] | None] = {}
        with self.connection() as conn:
            for run_id in run_ids:
                row = _lineage_row(conn, run_id)
                chain_id = row["work_chain_id"] if row is not None else None
                try:
                    receipt = chain_id and self.queued_receipt_for_chain(
                        conversation_id, chain_id
                    )
                except ValueError:
                    sources[run_id] = None
                    continue
                owners: set[str | None] = set()
                if receipt:
                    owners.add(receipt.owner_message_id)
                elif chain_id and (sent := sent_run_ids(conn, chain_id)):
                    # The user sent these on: the news goes back where theirs does.
                    origins = self.queued_wake_sources(conversation_id, sent).values()
                    if None in origins:
                        sources[run_id] = None
                        continue
                    owners.update(*origins)
                if not owners:
                    sources[run_id] = frozenset()
                    continue
                seen: set[str] = set()
                while row is not None and row["id"] not in seen:
                    seen.add(row["id"])
                    if row["agent_kind"] == "primary":
                        owners.add(row["assistant_message_id"])
                    parent = row["parent_run_id"]
                    row = _lineage_row(conn, parent) if parent else None
                named = frozenset(owner for owner in owners if owner is not None)
                sources[run_id] = named if len(named) == len(owners) else None
        return sources

    def has_unfinished_runs(self: Any) -> bool:
        """Whether any run in this store has not ended."""
        with self.connection() as conn:
            return (
                conn.execute(
                    f"SELECT 1 FROM agent_runs WHERE status NOT IN "  # noqa: S608
                    f"({', '.join('?' * len(TERMINAL_RUN_STATUSES))}) LIMIT 1",
                    tuple(TERMINAL_RUN_STATUSES),
                ).fetchone()
                is not None
            )

    def unconfirmed_queued_work(
        self: Any, current_owner_id: str
    ) -> tuple[tuple[str, str], ...]:
        """Name the chat and chain of each earlier agent with no confirmed end.

        Those the user has reviewed are left out.
        """
        with self.connection() as conn:
            return tuple(
                (row[0], row[1])
                for row in conn.execute(
                    """SELECT conversation_id, work_chain_id FROM agent_runs
                       WHERE launch_origin='queued_user' AND queued_settled_at IS NULL
                       AND wake_delivered_at IS NULL AND queued_runtime_owner_id IS NOT ?
                       ORDER BY updated_at, id""",
                    (current_owner_id,),
                )
            )

    def unproven_queued_ends(self: Any, conversation_id: str) -> list[dict]:
        """List a chat's queued agents that ended without proof of settlement."""
        with self.connection() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT id, status, work_chain_id FROM agent_runs
                       WHERE conversation_id=? AND launch_origin='queued_user'
                       AND queued_settled_at IS NULL AND wake_delivered_at IS NULL
                       AND status IN ('done', 'error', 'cancelled')
                       ORDER BY updated_at, id""",
                    (conversation_id,),
                )
            ]

    def review_unconfirmed_queued_work(
        self: Any,
        conversation_id: str,
        chain_ids: Collection[str],
        listed: Mapping[str, str],
        current_owner_id: str,
    ) -> set[str]:
        """Record that the user looked at queued agents with no confirmed end.

        No wake ever carries such a run, so its unused delivery stamp holds
        this: nothing more is owed about it. The run keeps its other fields.

        Args:
            conversation_id: The chat whose run list was read.
            chain_ids: The work chains being announced.
            listed: The runs the list showed, each with the status it showed.
                A run that has changed since was not looked at.
            current_owner_id: This app run. Its agent is left alone while it
                has not ended.

        Returns:
            The chains with no agent left to look at.
        """
        from .AgentRuns_DB import _now_iso

        reviewed, unseen = set(), set()
        with self.transaction() as conn:
            for row in conn.execute(
                """SELECT id, status, work_chain_id, wake_delivered_at,
                          queued_runtime_owner_id FROM agent_runs
                   WHERE conversation_id=? AND launch_origin='queued_user'
                   AND queued_settled_at IS NULL""",
                (conversation_id,),
            ).fetchall():
                chain_id = row["work_chain_id"]
                if chain_id not in chain_ids:
                    continue
                if row["wake_delivered_at"] is None:
                    if listed.get(row["id"]) != row["status"] or (
                        row["queued_runtime_owner_id"] == current_owner_id
                        and row["status"] not in ("done", "error", "cancelled")
                    ):
                        unseen.add(chain_id)
                        continue
                    conn.execute(
                        "UPDATE agent_runs SET wake_delivered_at=? WHERE id=?",
                        (_now_iso(), row["id"]),
                    )
                reviewed.add(chain_id)
        return reviewed - unseen

    def owed_queued_requests(
        self: Any, conversation_ids: Iterable[str], current_owner_id: str
    ) -> tuple[OwedQueuedRequest, ...]:
        """List saved news whose request an earlier app run should have written.

        Work already in review, and requests this owner may still be writing,
        are left out.
        """
        owed: list[OwedQueuedRequest] = []
        for conversation_id in conversation_ids:
            chains = {
                row["id"]: row["work_chain_id"]
                for row in self.pending_wake_results(conversation_id)
                if row["work_chain_id"] is not None
            }
            sources = self.queued_wake_sources(conversation_id, chains)
            for run_id, messages in sources.items():
                chain_id = chains[run_id]
                if messages == frozenset() or (
                    self.automatic_work.snapshot(chain_id).status == "review_required"
                ):
                    continue
                owed.extend(
                    OwedQueuedRequest(conversation_id, chain_id, receipt, messages)
                    for receipt in self._requests_behind(conversation_id, chain_id)
                    if receipt is None or receipt.runtime_owner_id != current_owner_id
                )
        return tuple(owed)

    def _requests_behind(
        self: Any, conversation_id: str, chain_id: str
    ) -> list[QueuedChildReceipt | None]:
        """The queued requests a chain began from; None for an unreadable one.

        A user's send of held results began from each of theirs.
        """
        try:
            receipt = self.queued_receipt_for_chain(conversation_id, chain_id)
        except ValueError:
            return [None]
        if receipt is not None:
            return [receipt]
        with self.connection() as conn:
            origins = sent_chain_ids(conn, chain_id)
        return [
            found
            for origin in origins
            for found in self._requests_behind(conversation_id, origin)
        ]


class OwedQueuedRequest(NamedTuple):
    """Undelivered news of a queued request, and the messages it belongs under.

    A missing receipt, or messages that cannot be named, is ``None``.
    """

    conversation_id: str
    chain_id: str
    receipt: QueuedChildReceipt | None
    messages: frozenset[str] | None


def _lineage_row(conn, run_id):
    return conn.execute(
        "SELECT id, agent_kind, parent_run_id, work_chain_id, assistant_message_id "
        "FROM agent_runs WHERE id=?",
        (run_id,),
    ).fetchone()


@contextmanager
def _proving_rollback(ledger, on_rolled_back):
    """Report a rollback only when the failure came before the commit began."""
    conn = None
    finished = False
    try:
        with ledger.transaction() as conn:
            yield conn
            finished = True
    except BaseException:
        if (
            on_rolled_back is not None
            and not finished
            and (conn is None or not conn.in_transaction)
        ):
            on_rolled_back()
        raise


def _receipt_row(conn, entry_id):
    return conn.execute(
        """SELECT id, conversation_id, work_chain_id, definition_fingerprint,
                  queued_entry_id, queued_runtime_owner_id, queued_definition_id,
                  queued_owner_message_id, queued_source_parent_message_id
           FROM agent_runs WHERE queued_entry_id=? AND launch_origin='queued_user'""",
        (entry_id,),
    ).fetchone()


def _receipt(row) -> QueuedChildReceipt:
    return QueuedChildReceipt(
        entry_id=row["queued_entry_id"],
        run_id=row["id"],
        conversation_id=row["conversation_id"],
        work_chain_id=row["work_chain_id"],
        runtime_owner_id=row["queued_runtime_owner_id"],
        definition_id=row["queued_definition_id"],
        owner_message_id=row["queued_owner_message_id"],
        source_parent_message_id=row["queued_source_parent_message_id"],
    )


def require_settlement_receipt(db, conn, run_id, receipt):
    """Keep settlement proof restricted to the original accepted native owner."""
    if type(receipt) is not QueuedChildReceipt or receipt.run_id != run_id:
        raise ValueError("queued settlement receipt mismatch")
    db.automatic_work._check_runtime_owner(
        conn, receipt.runtime_owner_id, required=True
    )
    row = _receipt_row(conn, receipt.entry_id)
    if row is None or _receipt(row) != receipt:
        raise ValueError("queued settlement receipt mismatch")
