"""SQLite persistence for run records keyed by an unconstrained kind string.

Follows the Workspace_DB pattern (task-3011 form): BaseDB with a
thread-local held connection — the earlier per-call shape paid full
private-SQLite connection setup on every read/write, per agent step —
and ``transaction()`` (BEGIN IMMEDIATE) for writes.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import sys
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Sequence, Union, overload

from loguru import logger

from tldw_chatbook.DB import declare_store
from tldw_chatbook.Agents.agent_models import (
    AGENT_LIFECYCLE_INDEX_BASE,
    TERMINAL_RUN_STATUSES,
    AgentDefinition,
    validate_agent_definition,
)
from tldw_chatbook.Agents.run_log import DEFAULT_MAX_RECORD_BYTES
from tldw_chatbook.Chat.console_execution_owner import (
    ConsoleExecutionOwner,
    ConsoleExecutionUnavailable,
)
from tldw_chatbook.Provider_Contract.sampling_params import params_to_dict

from . import store_kernel as _store_kernel
from .base_db import BaseDB
from .private_sqlite import connect_private_sqlite
from .store_kernel import SQLiteStoreKernel

if TYPE_CHECKING:
    from .automatic_work import AutomaticWorkLedger
    from .workflow_runs import WorkflowRunsStore


AGENT_WORKTREES_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_worktrees (
    run_id TEXT PRIMARY KEY REFERENCES agent_runs(id),
    workspace_id TEXT NOT NULL,
    binding_id TEXT NOT NULL,
    locator_fingerprint TEXT NOT NULL,
    repo_root TEXT NOT NULL,
    repo_identity TEXT NOT NULL,
    git_common_dir TEXT NOT NULL,
    git_common_identity TEXT NOT NULL,
    child_path TEXT NOT NULL,
    child_identity TEXT NOT NULL,
    branch TEXT NOT NULL,
    base_sha TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    writer_state TEXT NOT NULL DEFAULT 'held'
        CHECK(writer_state IN ('held', 'drained', 'uncertain')),
    mutation_state TEXT NOT NULL DEFAULT 'unresolved'
        CHECK(mutation_state IN ('unresolved', 'applying', 'merging', 'discarding',
            'applied', 'merged', 'discarded_cleanup_pending', 'uncertain')),
    operation_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_worktrees_scope
    ON agent_worktrees(workspace_id, binding_id, run_id);
"""

AUTOMATIC_WORK_SCHEMA = """
CREATE TABLE IF NOT EXISTS automatic_work_runtime_owner (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    owner_id TEXT NOT NULL CHECK (length(owner_id) BETWEEN 1 AND 256)
);
CREATE TABLE IF NOT EXISTS automatic_work_chains (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    root_submission_id TEXT NOT NULL UNIQUE,
    limits_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'paused', 'review_required')),
    pause_reason TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    deadline_at REAL,
    clock_owner_id TEXT,
    started_monotonic REAL,
    last_observed_at REAL NOT NULL,
    allowance_root_chain_id TEXT REFERENCES automatic_work_chains(id)
);
CREATE TABLE IF NOT EXISTS automatic_work_reservations (
    id TEXT PRIMARY KEY,
    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('generation', 'child_launch', 'model_call', 'tokens')),
    amount INTEGER NOT NULL CHECK (typeof(amount) = 'integer' AND amount > 0),
    state TEXT NOT NULL CHECK (state IN ('reserved', 'committed', 'released', 'settled', 'uncertain')),
    actual_amount INTEGER CHECK (actual_amount IS NULL OR (typeof(actual_amount) = 'integer' AND actual_amount >= 0)),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_automatic_reservations_chain
    ON automatic_work_reservations(chain_id);
CREATE TABLE IF NOT EXISTS automatic_wake_attempts (
    id TEXT PRIMARY KEY,
    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),
    conversation_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),
    run_ids_json TEXT NOT NULL,
    cause TEXT NOT NULL DEFAULT 'completion' CHECK (cause IN ('completion', 'progress', 'mixed')),
    message_ids_json TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),
    created_at REAL NOT NULL,
    accepted_at REAL,
    completed_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_automatic_wake_conversation_active
    ON automatic_wake_attempts(conversation_id) WHERE state IN ('prepared', 'accepted');
CREATE TABLE IF NOT EXISTS automatic_wake_claims (
    run_id TEXT PRIMARY KEY REFERENCES agent_runs(id),
    attempt_id TEXT NOT NULL REFERENCES automatic_wake_attempts(id)
);
CREATE INDEX IF NOT EXISTS idx_automatic_claims_attempt
    ON automatic_wake_claims(attempt_id);
CREATE TABLE IF NOT EXISTS automatic_progress_wake_claims (
    message_id TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL REFERENCES agent_runs(id),
    attempt_id TEXT NOT NULL REFERENCES automatic_wake_attempts(id)
);
CREATE INDEX IF NOT EXISTS idx_automatic_progress_claims_attempt
    ON automatic_progress_wake_claims(attempt_id);
CREATE TABLE IF NOT EXISTS automatic_review_boundary_claims (
    boundary_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE REFERENCES automatic_wake_attempts(id),
    owner_id TEXT NOT NULL,
    chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),
    review_id TEXT NOT NULL,
    slot_id TEXT NOT NULL,
    slot_attempt_id TEXT NOT NULL,
    source_epoch INTEGER NOT NULL,
    context_revision INTEGER NOT NULL,
    grant_id TEXT NOT NULL,
    target_fingerprint TEXT NOT NULL,
    team_fingerprint TEXT NOT NULL,
    override_fingerprint TEXT NOT NULL,
    predecessor_run_ids_json TEXT NOT NULL,
    predecessor_settlement_ids_json TEXT NOT NULL,
    UNIQUE(owner_id, chain_id, review_id, slot_id, slot_attempt_id)
);
CREATE TRIGGER IF NOT EXISTS automatic_chain_identity_immutable
BEFORE UPDATE OF id, conversation_id, root_submission_id, limits_json, allowance_root_chain_id ON automatic_work_chains
WHEN OLD.id IS NOT NEW.id
  OR OLD.allowance_root_chain_id IS NOT NEW.allowance_root_chain_id
  OR OLD.conversation_id IS NOT NEW.conversation_id
  OR OLD.root_submission_id IS NOT NEW.root_submission_id
  OR OLD.limits_json IS NOT NEW.limits_json
BEGIN SELECT RAISE(ABORT, 'automatic chain identity is immutable'); END;
CREATE INDEX IF NOT EXISTS idx_automatic_chains_allowance_root
    ON automatic_work_chains(allowance_root_chain_id);
CREATE TRIGGER IF NOT EXISTS automatic_chain_root_insert
BEFORE INSERT ON automatic_work_chains
WHEN NEW.allowance_root_chain_id IS NOT NULL
AND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (
    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id
    AND allowance_root_chain_id IS NULL))
BEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END;
CREATE TRIGGER IF NOT EXISTS automatic_chain_root_update
BEFORE UPDATE OF allowance_root_chain_id ON automatic_work_chains
WHEN NEW.allowance_root_chain_id IS NOT NULL
AND (NEW.id=NEW.allowance_root_chain_id OR NOT EXISTS (
    SELECT 1 FROM automatic_work_chains WHERE id=NEW.allowance_root_chain_id
    AND allowance_root_chain_id IS NULL))
BEGIN SELECT RAISE(ABORT, 'automatic allowance must name a direct root'); END;
CREATE TABLE IF NOT EXISTS automatic_chat_start_attempts (
    id TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL REFERENCES agent_runs(id),
    source_chain_id TEXT NOT NULL REFERENCES automatic_work_chains(id),
    chain_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_chains(id),
    conversation_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    session_incarnation TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    draft_revision INTEGER NOT NULL CHECK (typeof(draft_revision)='integer' AND draft_revision>=0),
    context_epoch INTEGER NOT NULL CHECK (typeof(context_epoch)='integer' AND context_epoch>=0),
    request_fingerprint TEXT NOT NULL CHECK (length(request_fingerprint)=64 AND request_fingerprint NOT GLOB '*[^0-9a-f]*'),
    generation_reservation_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_reservations(id),
    state TEXT NOT NULL CHECK (state IN ('prepared', 'accepted', 'completed', 'aborted', 'review_required')),
    created_at REAL NOT NULL,
    accepted_at REAL,
    completed_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_automatic_chat_start_conversation_active
    ON automatic_chat_start_attempts(conversation_id) WHERE state IN ('prepared', 'accepted');
CREATE TRIGGER IF NOT EXISTS automatic_chat_start_identity_immutable
BEFORE UPDATE OF id, source_run_id, source_chain_id, chain_id, conversation_id,
    session_id, session_incarnation, owner_id, draft_revision, context_epoch,
    request_fingerprint, generation_reservation_id ON automatic_chat_start_attempts
WHEN OLD.id IS NOT NEW.id OR OLD.source_run_id IS NOT NEW.source_run_id
  OR OLD.source_chain_id IS NOT NEW.source_chain_id OR OLD.chain_id IS NOT NEW.chain_id
  OR OLD.conversation_id IS NOT NEW.conversation_id OR OLD.session_id IS NOT NEW.session_id
  OR OLD.session_incarnation IS NOT NEW.session_incarnation OR OLD.owner_id IS NOT NEW.owner_id
  OR OLD.draft_revision IS NOT NEW.draft_revision OR OLD.context_epoch IS NOT NEW.context_epoch
  OR OLD.request_fingerprint IS NOT NEW.request_fingerprint
  OR OLD.generation_reservation_id IS NOT NEW.generation_reservation_id
BEGIN SELECT RAISE(ABORT, 'chat start identity is immutable'); END;
CREATE TRIGGER IF NOT EXISTS automatic_run_chain_immutable
BEFORE UPDATE OF work_chain_id ON agent_runs
WHEN OLD.work_chain_id IS NOT NULL AND OLD.work_chain_id IS NOT NEW.work_chain_id
BEGIN SELECT RAISE(ABORT, 'run chain is immutable'); END;
CREATE TRIGGER IF NOT EXISTS automatic_run_chain_scope_insert
BEFORE INSERT ON agent_runs WHEN NEW.work_chain_id IS NOT NULL
AND NOT EXISTS (SELECT 1 FROM automatic_work_chains WHERE id=NEW.work_chain_id
                AND conversation_id=NEW.conversation_id)
BEGIN SELECT RAISE(ABORT, 'run chain scope mismatch'); END;
CREATE TRIGGER IF NOT EXISTS automatic_run_chain_scope_update
BEFORE UPDATE OF work_chain_id, conversation_id ON agent_runs
WHEN NEW.work_chain_id IS NOT NULL
AND NOT EXISTS (SELECT 1 FROM automatic_work_chains WHERE id=NEW.work_chain_id
                AND conversation_id=NEW.conversation_id)
BEGIN SELECT RAISE(ABORT, 'run chain scope mismatch'); END;
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


from tldw_chatbook.Backup_Recovery.participants import core_operation

# SQLite caps host parameters per statement. The ceiling is build-dependent:
# 32766 on SQLite >= 3.32, but 999 on older builds, and this project's floor
# is Python 3.11, which can ship either. 900 is under the OLD ceiling, so the
# chunked read is correct on every build rather than on the newest one.
_IN_CLAUSE_CHUNK = 900
CONSOLE_ACTIVITY_RECEIPT_PAGE_LIMIT = 200
CONSOLE_ACTIVITY_RECEIPT_MAX_PAGE_LIMIT = 500

# JSON text can expand each live UTF-8 byte to a six-byte escape. These caps
# bound Python allocation while accommodating every valid raw-CLI field.
_LOCAL_COMMAND_CALL_ARGS_JSON_BYTES = 160 * 1024
_LOCAL_COMMAND_RESULT_ARGS_JSON_BYTES = 256 * 1024
_LOCAL_COMMAND_STEPS_JSON_BYTES = 1024
_LOCAL_COMMAND_CALL_PAYLOAD_BYTES = 512 * 1024
# JSON can expand one durable output byte to a six-byte ``\u00xx`` escape.
# The remaining allowance covers the independently bounded result args and
# fixed step envelope before SQLite parses the payload.
_LOCAL_COMMAND_RESULT_PAYLOAD_BYTES = (
    DEFAULT_MAX_RECORD_BYTES * 6
    + _LOCAL_COMMAND_RESULT_ARGS_JSON_BYTES
    + _LOCAL_COMMAND_STEPS_JSON_BYTES
)
_LOCAL_COMMAND_STATUS_BYTES = 16
_LOCAL_COMMAND_CREATED_AT_BYTES = 64


class AgentStepConflictError(ValueError):
    """A durable step index already owns a different canonical payload."""


class ConsoleActivityReceiptsUnavailable(RuntimeError):
    """The optional local Console activity-receipt capability is unavailable."""


@dataclass(frozen=True)
class ConsoleActivityReceiptPage:
    """One bounded keyset page of current unseen activity receipts."""

    rows: tuple[dict[str, Any], ...]
    next_cursor: tuple[str, str] | None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[dict[str, Any], ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> dict[str, Any] | tuple[dict[str, Any], ...]:
        return self.rows[index]


def _canonical_step_payload(index: int, payload: dict) -> str:
    """Validate and serialize one explicit-index step before locking SQLite."""
    if type(index) is not int:
        raise TypeError("step index must be an int")
    if index < 0:
        raise ValueError("step index must be non-negative")
    if not isinstance(payload, dict):
        raise TypeError("step payload must be a dict")
    if "index" not in payload:
        raise ValueError("step payload must include index")
    payload_index = payload["index"]
    if type(payload_index) is not int:
        raise TypeError("step payload index must be an int")
    if payload_index != index:
        raise ValueError("step payload index must match sequence index")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# finite_worker=False, per ADR-199: "Fleet run teardown already owns AgentRuns and
# workspace handles" (Agents/activation.worker_guard). The run-log probe, a finite
# read, owns its connection; the Console runtime closes its idle handles at quit.
@declare_store("db.agent_runs", closer="close", policy="db.base", finite_worker=False, read_only_policy="db.agent_runs.read")
class AgentRunsDB(SQLiteStoreKernel, BaseDB):
    """Run records for the agent runtime (vertical-slice spec data model).

    SCHEMA VERSIONING (task-15669 resolution, folded into the v11 migration per the
    fleet PR3b coordinator ruling #3): this DB has no migration framework --
    ``_initialize_schema`` runs CREATE TABLE IF NOT EXISTS plus guarded idempotent
    ALTERs, and appends one ``INSERT OR IGNORE INTO schema_version`` row per version.
    For years ``_CURRENT_SCHEMA_VERSION`` sat at 3 while the version table grew (4..10),
    because each migration followed the append pattern without touching the constant.
    From v11 on the CONTRACT is: the constant equals the HIGHEST version row a freshly
    created database records, and every new migration bumps BOTH (the constant here, and
    a new ``INSERT OR IGNORE`` row at the end of ``_initialize_schema``) --
    ``Tests/DB/test_agent_runs_db.py::test_schema_version_constant_
    agrees_with_the_version_table`` fails if they ever diverge again. An existing older
    file still opens unchanged: the guarded ALTERs are the effective migration, and the
    version table is a write-only audit trail (nothing branches on it at runtime).
    """

    # Numbering note (v21): the routing snapshot was planned as v16 when this
    # branch forked (ADR-344, TASK-32477); dev landed its own v16
    # (budget_tokens), v17 (automatic_work), v18 (runtime_owner) via #2641,
    # then v19 (definition_wall_seconds) and v20 (worktree_recovery) via
    # #2665 while this PR awaited merge, so the routing migration renumbers
    # to v21 and chains after v20. The guarded ALTERs below are idempotent
    # either way, and the from-now-on contract only requires the constant to
    # equal the HIGHEST recorded version.
    _CURRENT_SCHEMA_VERSION = 33
    _swept_paths: set[str] = set()  # DB files already reconciled this process

    #: BaseDB-provenance (ADR-353): connections open through BaseDB's
    #: per-call path under the db.base owner; participants identity
    #: stays db.base, so no per-store policy entry is minted.
    _kernel_sqlite_owner = "db.base"


    def __init__(
        self,
        db_path: Union[str, Path],
        client_id: str = "default",
        *,
        reconcile_on_init: bool = True,
        execution_owner: ConsoleExecutionOwner | None = None,
        _read_only: bool = False,
    ) -> None:
        self._execution_owner = execution_owner
        self._read_only = _read_only
        self._init_store_kernel()
        self._join_connection_registry(db_path)  # owner's idle close (TASK-39117)
        self.receipt_capability_available = False
        super().__init__(db_path, client_id, initialize_schema=False)
        if not self._read_only:
            self._require_execution_owner()
            reject_incompatible_preview(self.db_path_str)
            self._initialize_schema()
        else:
            with self.connection() as conn:
                self.receipt_capability_available = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='console_activity_receipts'"
                    ).fetchone()
                    is not None
                )
        # A writable owner has initialized schema; read-only handles never do.
        # Reconcile once per
        # file per process so a crash mid-run doesn't leave a 'running' row
        # orphaned forever. reconcile_orphaned_runs() itself guards against
        # memory DBs and against re-sweeping a path already swept this
        # process, so a later explicit call is also a no-op (see its
        # docstring).
        # TASK-32804.10 AC#3: a compose-path construction (the Agents
        # settings panel) passes reconcile_on_init=False and runs the
        # (idempotent) sweep on a worker thread, so the BEGIN IMMEDIATE
        # scan never blocks the Textual event loop.
        if reconcile_on_init and not self._read_only:
            try:
                self.reconcile_orphaned_runs()
            except Exception as exc:  # noqa: BLE001 — reconcile is best-effort
                logger.warning(f"AgentRunsDB reconcile skipped: {exc}")

    @classmethod
    def open_read_only(cls, db_path: Path) -> AgentRunsDB:
        """Inspect an existing store without creating, migrating or recovering it."""
        return cls(db_path, reconcile_on_init=False, _read_only=True)

    def _require_execution_owner(self) -> None:
        if self.is_memory_db:
            return
        if self._read_only or self._execution_owner is None:
            raise ConsoleExecutionUnavailable("execution_owner_required")
        self._execution_owner.require_current(self.db_path)

    @contextmanager
    def transaction(
        self, *, immediate: bool | None = None
    ) -> Iterator[sqlite3.Connection]:
        """Keep every write, including auxiliary ledgers, behind the same lease."""
        self._require_execution_owner()
        with self._execution_use(), super().transaction(immediate=immediate) as conn:
            yield conn

    def _execution_use(self):
        return (
            nullcontext()
            if self.is_memory_db or self._read_only
            else self._execution_owner._use(self.db_path)
        )

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._execution_use(), super().connection() as conn:
            yield conn

    def vacuum(self) -> None:
        self._require_execution_owner()
        with self._execution_use():
            super().vacuum()

    @cached_property
    def automatic_work(self) -> AutomaticWorkLedger:
        """Load execution accounting only when automatic-work policy is needed."""
        from .automatic_work import AutomaticWorkLedger

        return AutomaticWorkLedger(self)

    @cached_property
    def command_receipts(self):
        """Retain remote command facts under this store's execution owner."""
        from .console_command_receipts import ConsoleCommandReceiptRepository

        return ConsoleCommandReceiptRepository(self)

    @cached_property
    def goal_runs(self):
        """Load private goal storage only for an explicit goal operation."""
        from .goal_runs import GoalRunsStore

        return GoalRunsStore(self)

    @cached_property
    def workflow_runs(self) -> WorkflowRunsStore:
        """Load passive workflow storage only for an explicit history operation."""
        from .workflow_runs import WorkflowRunsStore

        return WorkflowRunsStore(self)

    def _open_connection(self) -> sqlite3.Connection:
        """Open through BaseDB's db.base path (ADR-353 provenance section)."""
        if self._read_only:
            return connect_private_sqlite(
                "db.agent_runs.read",
                self.db_path_str,
                read_only=True,
                must_exist=True,
                check_same_thread=False,
            )
        self._require_execution_owner()
        return BaseDB._get_connection(self, check_same_thread=False)

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        """AgentRuns per-connection policy (kernel wraps registration/gating).

        busy_timeout FIRST: the journal_mode=WAL conversion below is the one
        PRAGMA here that can itself contend (switching a rollback-journal
        file to WAL briefly needs an exclusive lock), so it must not run
        while busy_timeout is still 0 -- a contended cross-process first
        conversion would otherwise raise 'database is locked' immediately
        instead of waiting. busy_timeout is harmless for in-memory DBs too,
        so it's unconditional; WAL itself is unavailable in-memory and stays
        guarded on is_memory_db.

        NORMAL is safe under WAL (app-crash-safe; only an OS/power crash can
        lose the last commit or two, acceptable for this local agent-run
        ledger) and avoids an fsync on every commit (task-15465 lineage).

        task-3012: the held (long-lived) connection needs true autocommit;
        an implicit transaction accumulated outside ``transaction()`` makes
        the explicit BEGIN IMMEDIATE fail. Audited: every ``connection()``
        site is read-only except ``_initialize_schema``, whose
        ``executescript`` self-commits under either mode.
        """
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        if self._read_only:
            conn.execute("PRAGMA query_only = ON")
        else:
            if not self.is_memory_db:
                conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        conn.row_factory = sqlite3.Row
        conn.isolation_level = None
        return conn

    def _initialize_schema(self) -> None:
        self._require_execution_owner()
        with self.connection() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_schema WHERE type='table'"
                )
            }
            if (
                "workflow_runs" in tables
                and "automatic_review_boundary_claims" not in tables
            ):
                from .recovery_operations import _legacy_workflow_upgrade

                conn.execute("PRAGMA foreign_keys=ON")
                with _schema_upgrade_transaction(conn):
                    # Another opener may have completed the bridge while we waited.
                    review_table = conn.execute(
                        "SELECT 1 FROM sqlite_schema WHERE type='table' "
                        "AND name='automatic_review_boundary_claims'"
                    ).fetchone()
                    if review_table is None:
                        bridge = _legacy_workflow_upgrade(conn)
                        if bridge is None:
                            raise sqlite3.DatabaseError("unsupported legacy workflow schema")
                        for statement in bridge[1]:
                            conn.execute(statement)
            conn.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY NOT NULL
                );
                INSERT OR IGNORE INTO schema_version (version) VALUES (4);

                CREATE TABLE IF NOT EXISTS agent_runs (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    parent_run_id TEXT,
                    agent_kind TEXT NOT NULL,
                    task TEXT,
                    status TEXT NOT NULL,
                    steps TEXT NOT NULL DEFAULT '[]',
                    result TEXT,
                    budget TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    assistant_message_id TEXT,
                    agent_definition TEXT,
                    definition_fingerprint TEXT,
                    wake_delivered_at TEXT,
                    -- v11 (fleet PR3b Task 4, spec SS6): when this run is
                    -- a CONTINUATION of a finished sub-agent -- a NEW run
                    -- seeded from the old one's retained in-memory
                    -- transcript via send_to_agent -- this records the
                    -- run it resumed from. NULL for every ordinary run.
                    -- Lineage only: parent_run_id still points at the
                    -- RESUMING turn's primary, never at the old run.
                    resumed_from_run_id TEXT,
                    -- v14 (ADR-080): the stable parent Trace event that
                    -- caused this run to exist. NULL for primary and
                    -- legacy runs whose precise cause was not captured.
                    spawn_event_id TEXT,
                    budget_tokens INTEGER CHECK (
                        budget_tokens IS NULL OR
                        (typeof(budget_tokens) = 'integer' AND budget_tokens >= 0)
                    ),
                    -- v21 (ADR-344, TASK-32477; planned as v16, renumbered
                    -- past dev's v16-v20 via #2641 and #2665): the
                    -- resolved-target snapshot -- where this run's agent
                    -- ACTUALLY went after preset routing resolved
                    -- (provider, model, base_url, and the merged params as
                    -- a raw JSON object string). Written once at spawn
                    -- (Task 6); read back verbatim on resume/continuation
                    -- (Task 8). NULL for every pre-v21 row and for runs
                    -- spawned without routing resolution.
                    resolved_provider TEXT,
                    resolved_model TEXT,
                    resolved_base_url TEXT,
                    resolved_params_json TEXT,
                    fallback_targets_json TEXT,
                    active_fallback_index INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_agent_runs_conversation
                    ON agent_runs(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_agent_runs_parent
                    ON agent_runs(parent_run_id);

                -- v13 (task-18601 part A): agent_runs.steps was a single
                -- JSON blob column that append_steps rewrote WHOLE on
                -- every appended step -- read the entire blob, json.loads
                -- it, extend, json.dumps, rewrite the whole column. O(n)
                -- per append, O(n^2) per run; measured 44x slower by the
                -- 2000th append on a real DB (~5.4 minutes of write churn
                -- extrapolated to a 25k-step run). Steps now live here
                -- instead, one row per step, keyed (run_id, seq) so
                -- append_steps becomes a pure INSERT with no read of the
                -- existing log. `agent_runs.steps` is left exactly as it
                -- was (still the legacy blob column, still defaulting to
                -- '[]' for every run created from now on) -- an existing
                -- run's history stays in the blob; only NEW appends land
                -- here. See `_rows_to_dicts`'s dual-read for how a run's
                -- full step list is reassembled at read time (blob steps
                -- first, then these rows, in order), and `append_steps`'s
                -- own docstring for why concurrent callers on different
                -- threads can't race on `seq`. ON DELETE CASCADE needs
                -- `PRAGMA foreign_keys = ON`, already set unconditionally
                -- by `_get_connection` for every connection this DB opens.
                CREATE TABLE IF NOT EXISTS agent_run_steps (
                    run_id TEXT NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, seq)
                );

                -- v3 (TASK-1971, Agent Change Review): one row per
                -- (run, root) pair recording that turn's shadow-repo
                -- baseline/end snapshots. CREATE IF NOT EXISTS on every
                -- open IS this DB's migration mechanism (see the v1->v2
                -- note below).
                CREATE TABLE IF NOT EXISTS change_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    root TEXT NOT NULL,
                    baseline_sha TEXT NOT NULL,
                    end_sha TEXT NOT NULL,
                    files_changed INTEGER NOT NULL DEFAULT 0,
                    adds INTEGER NOT NULL DEFAULT 0,
                    dels INTEGER NOT NULL DEFAULT 0,
                    reverted TEXT NOT NULL DEFAULT '',
                    tracking_error TEXT NOT NULL DEFAULT '',
                    untracked_oversize INTEGER NOT NULL DEFAULT 0,
                    nested_repos TEXT NOT NULL DEFAULT '[]',
                    -- v5->v6 (PR3a-1 Task 6c): which WINDOW this row
                    -- covers. 'turn' is the turn's own B/E window;
                    -- 'turn_concurrent_subagent' is the same window taken
                    -- while a sub-agent from an EARLIER turn was writing
                    -- (so the diff may include changes this turn's agent
                    -- did not make -- disclosed, never implied);
                    -- 'subagent_post_turn' is the window AFTER a turn's E
                    -- during which its surviving sub-agents were still
                    -- working. The default keeps every pre-existing row
                    -- reading as what it was.
                    kind TEXT NOT NULL DEFAULT 'turn',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_change_snapshots_run
                    ON change_snapshots(run_id);

                -- v5 (fleet spec §4, PR 1): user-authored agent
                -- definitions. DURABILITY NOTE: from v5 on this DB holds
                -- durable USER-AUTHORED CONTENT, not just run telemetry --
                -- any future "clear run history" feature must NOT treat
                -- the file as disposable.
                CREATE TABLE IF NOT EXISTS agent_definitions (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    instructions TEXT NOT NULL DEFAULT '',
                    tool_allowlist TEXT NOT NULL DEFAULT '[]',
                    model TEXT NOT NULL DEFAULT '',
                    -- v21 (ADR-344, TASK-32477): preset routing -- the
                    -- provider this definition pins ('' = inherit the
                    -- caller's provider at spawn) and its sampling-param
                    -- overrides as a JSON object string ('{}' = none).
                    provider TEXT NOT NULL DEFAULT '',
                    params_json TEXT NOT NULL DEFAULT '{}',
                    fallback_models_json TEXT NOT NULL DEFAULT '[]',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    max_wall_seconds REAL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                -- Partial unique index: a live name is unique, but a
                -- soft-deleted row releases its name for re-creation.
                CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_definitions_name
                    ON agent_definitions(name) WHERE deleted = 0;

                -- v8 (TASK-16800 annotate loop, spec §1): user-authored
                -- feedback notes anchored to a specific hunk of a turn's
                -- diff. DURABILITY NOTE (carries the v5 note forward):
                -- this DB holds durable USER-AUTHORED CONTENT -- notes
                -- extend that -- any "clear run history" tooling must not
                -- treat this table as disposable. No denormalized
                -- conversation_id: agent_runs already carries
                -- conversation_id NOT NULL, so pending_notes_for_conversation
                -- joins through change_notes.run_id = agent_runs.id --
                -- one source of truth, and the card never needs to learn
                -- the conversation id at insert time.
                CREATE TABLE IF NOT EXISTS change_notes (
                    id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    root TEXT NOT NULL,
                    path TEXT NOT NULL,
                    hunk_index INTEGER NOT NULL,
                    hunk_header TEXT NOT NULL,
                    hunk_excerpt TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    delivered_at TEXT,
                    -- v9 (TASK-16800 Task 6 fix round): which run's
                    -- COMPLETION actually stamped this note delivered --
                    -- distinct from `run_id` above, which anchors the note
                    -- to the run whose DIFF it critiques. A note written
                    -- against an earlier run's diff is commonly delivered
                    -- on a LATER run's completion, so resume re-derivation
                    -- needs this to place the disclosure row at the
                    -- delivering run's position (matching live emission)
                    -- instead of fragmenting/mis-anchoring at the
                    -- annotated run. NULL until stamped, and NULL forever
                    -- on rows stamped by code that predates this column.
                    delivered_by_run_id TEXT,
                    -- v10 (Qodo #6, PR #1779 fix round): the exact
                    -- change_snapshots row (its own DB `id`) this note's
                    -- hunk was read from. Two windows on the SAME run+
                    -- root+path (a turn's own window and its surviving
                    -- sub-agents' post-turn window, PR3a-1 Task 6c) can
                    -- theoretically carry the same hunk_header at the
                    -- same hunk_index (identical position/line-count
                    -- edits against different baselines produce
                    -- byte-identical "@@ ... @@" headers, since a header
                    -- encodes only positions/counts, never content) --
                    -- (run_id, hunk_index, hunk_header) alone can't then
                    -- say which window's diff was actually annotated.
                    -- NULL for legacy rows saved before this column
                    -- existed; the card falls back to hunk_index+
                    -- hunk_header matching for those.
                    snapshot_id INTEGER,
                    -- v12 (TASK-18060 Task 1, review-rail spec §4): anchor
                    -- kind + diff-line anchoring, for the Review screen's
                    -- plannotator-style comments alongside the card's
                    -- existing hunk notes. 'hunk' is every pre-v11 row's
                    -- true, honest kind (nothing else existed before this
                    -- column), so the DEFAULT both back-declares existing
                    -- rows correctly and keeps every V1.5 caller (which
                    -- never passes anchor_kind) byte-compatible.
                    -- diff_line_index is 0-based over the file's FULL diff
                    -- text (same semantics as hunk_index, a distinct
                    -- axis), NULL except for 'diff_line' rows.
                    -- diff_line_text is the anchored line, captured
                    -- verbatim at note-creation time -- same retention
                    -- posture as hunk_excerpt (self-contained even after
                    -- shadow-repo snapshot pruning), NULL except for
                    -- 'diff_line' rows. For 'diff_line' rows the hunk
                    -- fields ABOVE are ALSO populated (the hunk the line
                    -- falls in) -- a deliberate convergence so the card's
                    -- existing hunk-note filter renders line comments
                    -- under their hunk with no card changes. For 'file'
                    -- rows (whole-file comments) hunk_index=-1,
                    -- hunk_header='', hunk_excerpt='' -- sentinels that
                    -- can never match a real hunk, keeping them out of
                    -- the card's hunk-note filter.
                    anchor_kind TEXT NOT NULL DEFAULT 'hunk',
                    diff_line_index INTEGER,
                    diff_line_text TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_change_notes_pending
                    ON change_notes(run_id) WHERE delivered_at IS NULL;
                """
            )
            # v1->v2: this DB has no migration framework -- _initialize_schema
            # only runs CREATE TABLE IF NOT EXISTS, so a file created before
            # assistant_message_id existed keeps its old 11-column table and
            # never picks up the new one from the DDL above. Guard against
            # that with an idempotent ALTER TABLE, run on every open.
            existing_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()
            }
            if "assistant_message_id" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN assistant_message_id TEXT"
                )
            # v4->v5 (fleet spec §4): definition audit identity on runs --
            # same idempotent-ALTER mechanism as above.
            if "agent_definition" not in existing_columns:
                conn.execute("ALTER TABLE agent_runs ADD COLUMN agent_definition TEXT")
            if "definition_fingerprint" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN definition_fingerprint TEXT"
                )
            # v6->v7 (PR3a-2 Task 5, auto-wake): the per-run delivered
            # ledger -- the UTC instant a wake turn carried this run's
            # result to its supervisor, NULL while undelivered. Same
            # idempotent-ALTER mechanism as above. Durable ON the run row
            # (not in any in-memory registry) because exactly-once delivery
            # must survive both screen teardown and an app restart; the
            # conversation-level FLEET_UNSEEN mark cannot carry per-run
            # identity, and a drain can mix children settled minutes apart
            # (so no timestamp rule against the mark can recover which runs
            # a wake already delivered).
            if "wake_delivered_at" not in existing_columns:
                conn.execute("ALTER TABLE agent_runs ADD COLUMN wake_delivered_at TEXT")
            # v10->v11 (fleet PR3b Task 4): continuation lineage -- the
            # run a resumed sub-agent was seeded from. Same idempotent-
            # ALTER mechanism as every column above; NULL (no DEFAULT) is
            # exactly right for every pre-existing row (an ordinary,
            # non-resumed run).
            if "resumed_from_run_id" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN resumed_from_run_id TEXT"
                )
            # v13->v14 (ADR-080): precise spawn causality. NULL is the
            # honest migration value for every historical run.
            if "spawn_event_id" not in existing_columns:
                conn.execute("ALTER TABLE agent_runs ADD COLUMN spawn_event_id TEXT")
            # ADR-131: unknown historical counters stay NULL, never zero.
            if "budget_tokens" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN budget_tokens INTEGER "
                    "CHECK (budget_tokens IS NULL OR "
                    "(typeof(budget_tokens) = 'integer' AND budget_tokens >= 0))"
                )
            if "work_chain_id" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN work_chain_id TEXT "
                    "REFERENCES automatic_work_chains(id)"
                )
            # ADR-219: historical roots keep NULL membership and their limits.
            chain_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(automatic_work_chains)")
            }
            if chain_columns and "allowance_root_chain_id" not in chain_columns:
                conn.execute(
                    "ALTER TABLE automatic_work_chains ADD COLUMN allowance_root_chain_id "
                    "TEXT REFERENCES automatic_work_chains(id)"
                )
                conn.execute(
                    "DROP TRIGGER IF EXISTS automatic_chain_identity_immutable"
                )
            conn.executescript(AUTOMATIC_WORK_SCHEMA)
            conn.executescript(AGENT_WORKTREES_SCHEMA)
            definition_columns = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(agent_definitions)"
                ).fetchall()
            }
            if "max_wall_seconds" not in definition_columns:
                conn.execute(
                    "ALTER TABLE agent_definitions ADD COLUMN max_wall_seconds REAL"
                )
            # v3->v4 (TASK-1975): oversize disclosure count on snapshot
            # rows -- same idempotent-ALTER migration mechanism as above.
            snapshot_columns = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(change_snapshots)"
                ).fetchall()
            }
            if "untracked_oversize" not in snapshot_columns:
                conn.execute(
                    "ALTER TABLE change_snapshots ADD COLUMN "
                    "untracked_oversize INTEGER NOT NULL DEFAULT 0"
                )
            if "nested_repos" not in snapshot_columns:
                conn.execute(
                    "ALTER TABLE change_snapshots ADD COLUMN "
                    "nested_repos TEXT NOT NULL DEFAULT '[]'"
                )
            # v5->v6 (PR3a-1 Task 6c): the window a row covers -- same
            # idempotent-ALTER mechanism. The DEFAULT is what makes every
            # row written before this column existed read as 'turn'.
            if "kind" not in snapshot_columns:
                conn.execute(
                    "ALTER TABLE change_snapshots ADD COLUMN "
                    "kind TEXT NOT NULL DEFAULT 'turn'"
                )
            # v8->v9 (TASK-16800 Task 6 fix round): a file created while
            # change_notes existed but before delivered_by_run_id did
            # keeps its old 10-column table -- same idempotent-ALTER
            # mechanism as every column above. No DEFAULT: every
            # pre-existing row correctly reads as NULL (unknown delivering
            # run), which is exactly the legacy fallback resume
            # re-derivation is built to handle.
            note_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(change_notes)").fetchall()
            }
            if "delivered_by_run_id" not in note_columns:
                conn.execute(
                    "ALTER TABLE change_notes ADD COLUMN delivered_by_run_id TEXT"
                )
            # v9->v10 (Qodo #6, PR #1779 fix round): a file created while
            # change_notes existed but before snapshot_id did keeps its
            # old 11-column table -- same idempotent-ALTER mechanism as
            # every column above. No DEFAULT: every pre-existing row
            # correctly reads as NULL (unknown snapshot), which is exactly
            # the legacy hunk_index+hunk_header fallback the card's
            # matching is built to handle.
            if "snapshot_id" not in note_columns:
                conn.execute("ALTER TABLE change_notes ADD COLUMN snapshot_id INTEGER")
            # v10->v11 (TASK-18060 Task 1, review-rail spec §4): a file
            # created while change_notes existed but before the anchor-kind
            # extension did keeps its old 12-column table -- same
            # idempotent-ALTER mechanism as every column above. The
            # DEFAULT 'hunk' on anchor_kind is what makes every row written
            # before this column existed read as 'hunk' -- truthfully, since
            # 'hunk' was the only kind that could ever have been written.
            # No DEFAULT on the two diff_line_* columns: every pre-existing
            # row correctly reads as NULL (not a diff_line note).
            if "anchor_kind" not in note_columns:
                conn.execute(
                    "ALTER TABLE change_notes ADD COLUMN "
                    "anchor_kind TEXT NOT NULL DEFAULT 'hunk'"
                )
            if "diff_line_index" not in note_columns:
                conn.execute(
                    "ALTER TABLE change_notes ADD COLUMN diff_line_index INTEGER"
                )
            if "diff_line_text" not in note_columns:
                conn.execute("ALTER TABLE change_notes ADD COLUMN diff_line_text TEXT")
            # v20->v21 (ADR-344, TASK-32477): preset routing fields on
            # agent_definitions; resolved-target snapshot on agent_runs.
            # Same idempotent-ALTER mechanism as every column above.
            # (Numbering: planned as v16; renumbered past dev's v16-v20
            # landed via #2641 and #2665 -- see the note at
            # _CURRENT_SCHEMA_VERSION.)
            definition_columns = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(agent_definitions)"
                ).fetchall()
            }
            if "provider" not in definition_columns:
                conn.execute(
                    "ALTER TABLE agent_definitions ADD COLUMN provider "
                    "TEXT NOT NULL DEFAULT ''"
                )
            if "params_json" not in definition_columns:
                conn.execute(
                    "ALTER TABLE agent_definitions ADD COLUMN params_json "
                    "TEXT NOT NULL DEFAULT '{}'"
                )
            for column in (
                "resolved_provider",
                "resolved_model",
                "resolved_base_url",
                "resolved_params_json",
            ):
                if column not in existing_columns:
                    conn.execute(f"ALTER TABLE agent_runs ADD COLUMN {column} TEXT")
            # ADR-200: authored pairs and immutable candidate snapshots.
            if "fallback_models_json" not in definition_columns:
                conn.execute(
                    "ALTER TABLE agent_definitions ADD COLUMN fallback_models_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "fallback_targets_json" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN fallback_targets_json TEXT"
                )
            if "active_fallback_index" not in existing_columns:
                conn.execute(
                    "ALTER TABLE agent_runs ADD COLUMN active_fallback_index INTEGER NOT NULL DEFAULT 0"
                )
            # ADR-199: wake claims retain report IDs, never report bodies.
            wake_columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(automatic_wake_attempts)")
            }
            if "cause" not in wake_columns:
                conn.execute(
                    "ALTER TABLE automatic_wake_attempts ADD COLUMN cause TEXT NOT NULL DEFAULT 'completion' CHECK (cause IN ('completion', 'progress', 'mixed'))"
                )
            if "message_ids_json" not in wake_columns:
                conn.execute(
                    "ALTER TABLE automatic_wake_attempts ADD COLUMN message_ids_json TEXT NOT NULL DEFAULT '[]'"
                )
            # ADR-281: retain body-free identity even after a proven abort unlinks it.
            if "review_boundary_id" not in wake_columns:
                conn.execute(
                    "ALTER TABLE automatic_wake_attempts ADD COLUMN review_boundary_id TEXT"
                )
            # ADR-227: goal storage is additive after shipped automatic-work v23.
            if "attempt_kind" not in wake_columns:
                conn.execute(
                    "ALTER TABLE automatic_wake_attempts ADD COLUMN attempt_kind TEXT NOT NULL DEFAULT 'fleet_wake' CHECK (attempt_kind IN ('fleet_wake', 'goal_iteration'))"
                )
            conn.executescript(_GOAL_RUNS_SCHEMA)
            _upgrade_workflow_schema(conn)

            # Keep the (write-only, audit) version table in step with the
            # DDL -- append-per-version, matching the INSERT OR IGNORE
            # convention above (UPDATE would collide on the UNIQUE column
            # when older version rows exist).
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (4)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (5)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (6)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (7)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (8)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (9)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (10)")
            # v11 is ALSO where _CURRENT_SCHEMA_VERSION was re-synced to
            # the version table (task-15669; see the class docstring for
            # the from-now-on contract).
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (11)")
            # v12: change_notes anchor kinds (TASK-18060 Task 1) --
            # renumbered from 11 at rebase time: task-15669 minted v11 on
            # dev concurrently, and the from-now-on contract requires each
            # migration to own a fresh number AND bump the constant.
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (12)")
            # v13 (task-18601 part A): agent_run_steps child table -- see
            # the CREATE TABLE comment above for the full rationale.
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (13)")
            # v14 (ADR-080): agent_runs.spawn_event_id.
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (14)")
            conn.execute("SAVEPOINT console_activity_receipts_v15")
            try:
                self._create_console_activity_receipts_schema(conn)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_version (version) VALUES (15)"
                )
            except sqlite3.Error as exc:
                conn.execute("ROLLBACK TO SAVEPOINT console_activity_receipts_v15")
                conn.execute("RELEASE SAVEPOINT console_activity_receipts_v15")
                logger.warning(
                    "Console activity receipts are unavailable; "
                    "core AgentRunsDB remains usable (exception_type={})",
                    type(exc).__name__,
                )
            else:
                conn.execute("RELEASE SAVEPOINT console_activity_receipts_v15")
                self.receipt_capability_available = True
            # ADR-131/135: upstream v13-v15 retain their original meanings.
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (16)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (17)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (18)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (19)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (20)")
            # v21 (ADR-344, TASK-32477): agent_definitions provider/params_json
            # + agent_runs resolved-target snapshot (planned as v16;
            # renumbered past dev's v16-v20, landed via #2641 and #2665).
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (21)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (22)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (23)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (24)")
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (25)")
            _upgrade_mobile_schema(conn)

    def read_imported_run_log_page(
        self,
        mapped_run_id: str,
        operation_id: str,
        source_fingerprint: str,
        *,
        cursor=None,
    ):
        """Read receipt-bound original-ID history through actual enrolled pins."""
        from .mobile_imported_run_log import _read_page

        return _read_page(self, mapped_run_id, operation_id, source_fingerprint, cursor)

    def hold_imported_authority(
        self,
        cursor: sqlite3.Connection | sqlite3.Cursor,
        operation_id: str,
        authorities: Sequence[tuple[str, str]],
    ) -> None:
        """Record exact import holds in the caller's owning transaction."""
        from .mobile_import_authority import hold_authorities

        self._require_execution_owner()
        with self.connection() as conn:
            authorities = tuple(authorities)
            hold_authorities(conn, cursor, operation_id, authorities)
            for kind, identity in authorities:
                if kind == "chain":
                    conn.execute(
                        "UPDATE automatic_work_chains SET status='review_required', "
                        "pause_reason='import_review_required' WHERE id=?",
                        (identity,),
                    )

    def imported_authority_allowed(self, kind: str, authority_id: str) -> bool:
        """Read the persistent exact hold; ordinary work never releases it."""
        from .mobile_import_authority import authority_allowed

        with self.connection() as conn:
            return authority_allowed(conn, kind, authority_id)

    def _create_console_activity_receipts_schema(
        self, conn: sqlite3.Connection
    ) -> None:
        """Create the optional v15 receipt schema inside the caller's savepoint."""
        self._require_execution_owner()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS console_activity_receipts (
                activity_id TEXT PRIMARY KEY,
                origin TEXT NOT NULL
                    CHECK(origin IN ('ordinary', 'fleet_survivor')),
                logical_outcome_id TEXT NOT NULL,
                transition_revision INTEGER NOT NULL
                    CHECK(transition_revision > 0),
                session_id TEXT,
                conversation_id TEXT,
                run_id TEXT,
                assistant_message_id TEXT,
                status TEXT NOT NULL CHECK(status IN
                    ('done', 'failed', 'stuck', 'stopped', 'cancelled')),
                created_at TEXT NOT NULL,
                acknowledged_at TEXT,
                superseded_at TEXT,
                CHECK(session_id IS NOT NULL OR conversation_id IS NOT NULL),
                UNIQUE(origin, logical_outcome_id, transition_revision)
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_console_activity_receipts_unseen
                ON console_activity_receipts(created_at DESC, activity_id)
                WHERE acknowledged_at IS NULL AND superseded_at IS NULL
            """
        )

    def _require_receipt_capability(self) -> None:
        if not self.receipt_capability_available:
            raise ConsoleActivityReceiptsUnavailable(
                "Console activity receipts are unavailable for this database."
            )

    @staticmethod
    def _validate_console_activity_fields(
        *,
        origin: str,
        logical_outcome_id: str,
        status: str,
        session_id: str | None,
        conversation_id: str | None,
        run_id: str | None,
        assistant_message_id: str | None,
    ) -> None:
        if origin not in {"ordinary", "fleet_survivor"}:
            raise ValueError("Console activity origin is invalid.")
        if status not in {"done", "failed", "stuck", "stopped", "cancelled"}:
            raise ValueError("Console activity status is invalid.")
        if type(logical_outcome_id) is not str or not logical_outcome_id.strip():
            raise ValueError("Console activity logical outcome id is required.")
        for field_name, value in (
            ("session_id", session_id),
            ("conversation_id", conversation_id),
            ("run_id", run_id),
            ("assistant_message_id", assistant_message_id),
        ):
            if value is not None and (type(value) is not str or not value.strip()):
                raise ValueError(f"Console activity {field_name} is invalid.")
        if session_id is None and conversation_id is None:
            raise ValueError("Console activity requires a session or conversation.")

    def _publish_console_activity_in_transaction(
        self,
        conn: sqlite3.Connection,
        *,
        origin: str,
        logical_outcome_id: str,
        status: str,
        session_id: str | None,
        conversation_id: str | None,
        run_id: str | None = None,
        assistant_message_id: str | None = None,
    ) -> tuple[str, bool]:
        """Publish one revision using the caller's existing write transaction."""
        self._require_execution_owner()
        self._require_receipt_capability()
        self._validate_console_activity_fields(
            origin=origin,
            logical_outcome_id=logical_outcome_id,
            status=status,
            session_id=session_id,
            conversation_id=conversation_id,
            run_id=run_id,
            assistant_message_id=assistant_message_id,
        )
        latest = conn.execute(
            "SELECT activity_id, transition_revision, status, superseded_at "
            "FROM console_activity_receipts WHERE origin = ? "
            "AND logical_outcome_id = ? ORDER BY transition_revision DESC LIMIT 1",
            (origin, logical_outcome_id),
        ).fetchone()
        if latest is not None and latest["status"] == status:
            return str(latest["activity_id"]), False

        created_at = _now_iso()
        revision = int(latest["transition_revision"]) + 1 if latest else 1
        activity_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                "tldw-chatbook:console-activity:"
                f"{origin}:{logical_outcome_id}:{revision}:{status}",
            )
        )
        if latest is not None and latest["superseded_at"] is None:
            conn.execute(
                "UPDATE console_activity_receipts SET superseded_at = ? "
                "WHERE activity_id = ? AND superseded_at IS NULL",
                (created_at, latest["activity_id"]),
            )
        conn.execute(
            """
            INSERT INTO console_activity_receipts (
                activity_id, origin, logical_outcome_id, transition_revision,
                session_id, conversation_id, run_id, assistant_message_id,
                status, created_at, acknowledged_at, superseded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                activity_id,
                origin,
                logical_outcome_id,
                revision,
                session_id,
                conversation_id,
                run_id,
                assistant_message_id,
                status,
                created_at,
            ),
        )
        return activity_id, True

    def publish_console_activity(
        self,
        *,
        origin: str,
        logical_outcome_id: str,
        status: str,
        session_id: str | None,
        conversation_id: str | None,
        run_id: str | None = None,
        assistant_message_id: str | None = None,
    ) -> tuple[str, bool]:
        """Publish an idempotent Console activity receipt revision."""
        self._require_execution_owner()
        with self.transaction() as conn:
            return self._publish_console_activity_in_transaction(
                conn,
                origin=origin,
                logical_outcome_id=logical_outcome_id,
                status=status,
                session_id=session_id,
                conversation_id=conversation_id,
                run_id=run_id,
                assistant_message_id=assistant_message_id,
            )

    def list_unseen_console_activity(
        self,
        *,
        limit: int = CONSOLE_ACTIVITY_RECEIPT_PAGE_LIMIT,
        cursor: tuple[str, str] | None = None,
    ) -> ConsoleActivityReceiptPage:
        """Return one bounded keyset page of current unseen activity.

        Args:
            limit: Maximum receipts to return, capped by the repository limit.
            cursor: Optional ``(created_at, activity_id)`` key from the prior page.

        Returns:
            The bounded rows and a continuation cursor when more rows exist.

        Raises:
            ValueError: If the limit or cursor is invalid.
        """
        self._require_receipt_capability()
        if (
            type(limit) is not int
            or limit < 1
            or limit > CONSOLE_ACTIVITY_RECEIPT_MAX_PAGE_LIMIT
        ):
            raise ValueError(
                "Console activity page limit must be between 1 and "
                f"{CONSOLE_ACTIVITY_RECEIPT_MAX_PAGE_LIMIT}."
            )
        if cursor is not None and (
            type(cursor) is not tuple
            or len(cursor) != 2
            or any(type(value) is not str or not value for value in cursor)
        ):
            raise ValueError("Console activity cursor is invalid.")
        query = (
            "SELECT * FROM console_activity_receipts "
            "WHERE acknowledged_at IS NULL AND superseded_at IS NULL "
        )
        params: list[Any] = []
        if cursor is not None:
            created_at, activity_id = cursor
            query += "AND (created_at < ? OR (created_at = ? AND activity_id > ?)) "
            params.extend((created_at, created_at, activity_id))
        query += "ORDER BY created_at DESC, activity_id LIMIT ?"
        params.append(limit + 1)
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        visible = tuple(dict(row) for row in rows[:limit])
        next_cursor = None
        if len(rows) > limit and visible:
            last = visible[-1]
            next_cursor = (str(last["created_at"]), str(last["activity_id"]))
        return ConsoleActivityReceiptPage(visible, next_cursor)

    def acknowledge_console_activity(self, activity_ids: Sequence[str]) -> int:
        """Acknowledge only the supplied current receipt revisions."""
        self._require_execution_owner()
        self._require_receipt_capability()
        ids: list[str] = []
        seen: set[str] = set()
        for activity_id in activity_ids:
            if type(activity_id) is not str or not activity_id.strip():
                raise ValueError("Console activity id is invalid.")
            if activity_id not in seen:
                ids.append(activity_id)
                seen.add(activity_id)
        if not ids:
            return 0
        acknowledged_at = _now_iso()
        updated = 0
        with self.transaction() as conn:
            for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
                chunk = ids[start : start + _IN_CLAUSE_CHUNK]
                placeholders = ",".join("?" for _ in chunk)
                cursor = conn.execute(
                    "UPDATE console_activity_receipts SET acknowledged_at = ? "
                    f"WHERE activity_id IN ({placeholders}) "
                    "AND acknowledged_at IS NULL AND superseded_at IS NULL",
                    (acknowledged_at, *chunk),
                )
                updated += int(cursor.rowcount)
        return updated

    def count_unseen_fleet_activity(self, conversation_id: str) -> int:
        """Count current unseen FLEET-survivor receipts for one conversation."""
        self._require_receipt_capability()
        if type(conversation_id) is not str or not conversation_id.strip():
            raise ValueError("Console activity conversation id is invalid.")
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM console_activity_receipts "
                "WHERE origin = 'fleet_survivor' AND conversation_id = ? "
                "AND acknowledged_at IS NULL AND superseded_at IS NULL",
                (conversation_id,),
            ).fetchone()
        return int(row[0])

    def record_change_snapshot(
        self,
        *,
        run_id: str,
        root: str,
        baseline_sha: str,
        end_sha: str,
        files_changed: int = 0,
        adds: int = 0,
        dels: int = 0,
        tracking_error: str = "",
        untracked_oversize: int = 0,
        nested_repos: "Sequence[str]" = (),
        kind: str = "turn",
    ) -> None:
        """Record one root's turn snapshot pair (TASK-1971).

        Args:
            run_id: The owning agent run.
            root: Canonical root path.
            baseline_sha: The B snapshot tip ("" when tracking failed).
            end_sha: The E snapshot tip ("" when tracking failed).
            files_changed: Changed-file count between B and E.
            adds: Total added lines.
            dels: Total deleted lines.
            tracking_error: Non-empty when tracking failed for this root.
            untracked_oversize: Files over the size cap left untracked at
                the turn's end (TASK-1975 disclosure).
            nested_repos: Root-relative nested repos excluded from tracking
                (TASK-1976 disclosure).
            kind: Which window this row covers — ``"turn"``,
                ``"turn_concurrent_subagent"`` (a turn whose window
                overlapped an earlier turn's still-running sub-agent) or
                ``"subagent_post_turn"`` (the window after a turn's E,
                while its survivors kept working). PR3a-1 Task 6c.
        """
        self.record_change_snapshots_batch(
            run_id=run_id,
            records=(
                {
                    "root": root,
                    "baseline_sha": baseline_sha,
                    "end_sha": end_sha,
                    "files_changed": files_changed,
                    "adds": adds,
                    "dels": dels,
                    "tracking_error": tracking_error,
                    "untracked_oversize": untracked_oversize,
                    "nested_repos": nested_repos,
                },
            ),
            kind=kind,
        )

    def record_change_snapshots_batch(
        self,
        *,
        run_id: str,
        records: Sequence[Mapping[str, Any]],
        kind: str = "turn",
    ) -> None:
        """Atomically record every root row for one completed review window."""
        self._require_execution_owner()
        if not records:
            return
        with self.transaction() as conn:
            self._insert_change_snapshots(
                conn, run_id=run_id, records=records, kind=kind
            )

    @staticmethod
    def _insert_change_snapshots(conn, *, run_id, records, kind):
        """Use the caller's transaction, including required workflow disclosure."""
        created_at = _now_iso()
        ids = []
        for record in records:
            cursor = conn.execute(
                "INSERT INTO change_snapshots "
                "(run_id,root,baseline_sha,end_sha,files_changed,adds,dels,tracking_error,"
                "untracked_oversize,nested_repos,kind,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    str(record.get("root") or ""),
                    str(record.get("baseline_sha") or ""),
                    str(record.get("end_sha") or ""),
                    int(record.get("files_changed") or 0),
                    int(record.get("adds") or 0),
                    int(record.get("dels") or 0),
                    str(record.get("tracking_error") or ""),
                    int(record.get("untracked_oversize") or 0),
                    json.dumps(list(record.get("nested_repos") or ())),
                    kind,
                    created_at,
                ),
            )
            ids.append(cursor.lastrowid)
        return ids

    def delete_change_snapshots_older_than(self, cutoff_iso: str) -> int:
        """Delete snapshot rows created before ``cutoff_iso`` (TASK-1975).

        Args:
            cutoff_iso: ISO-8601 UTC timestamp in this DB's own format
                (lexicographic compare is valid for it).

        Returns:
            Number of rows deleted.
        """
        self._require_execution_owner()
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM change_snapshots WHERE created_at < ? "
                "AND NOT EXISTS (SELECT 1 FROM workflow_task_attempts t "
                "WHERE t.run_id=change_snapshots.run_id AND (t.retirement!='drained' "
                "OR EXISTS (SELECT 1 FROM workflow_checkpoints c WHERE c.attempt_id=t.id))) "
                "AND NOT EXISTS (SELECT 1 FROM workflow_change_window_refs r WHERE r.snapshot_id=change_snapshots.id)",
                (cutoff_iso,),
            )
            return int(cur.rowcount or 0)

    def roots_with_change_snapshots(self) -> set[str]:
        """Roots still referenced by at least one snapshot row (TASK-1975).

        Returns:
            The distinct ``root`` values across all remaining rows.
        """
        with self.connection() as conn:
            rows = conn.execute("SELECT DISTINCT root FROM change_snapshots").fetchall()
        return {str(row[0]) for row in rows}

    def update_change_snapshot_reverted(
        self, row_id: int, reverted_paths: list[str]
    ) -> None:
        """Record which of a snapshot row's paths were reverted (TASK-1974).

        Args:
            row_id: The ``change_snapshots`` row id.
            reverted_paths: Paths restored to baseline; appended to any
                previously recorded set (a second partial revert must not
                erase the first's record).
        """
        self._require_execution_owner()
        with self.transaction() as conn:
            current = conn.execute(
                "SELECT reverted FROM change_snapshots WHERE id = ?",
                (row_id,),
            ).fetchone()
            existing = (
                json.loads(current["reverted"])
                if current and current["reverted"]
                else []
            )
            merged = list(dict.fromkeys([*existing, *reverted_paths]))
            conn.execute(
                "UPDATE change_snapshots SET reverted = ? WHERE id = ?",
                (json.dumps(merged), row_id),
            )

    def change_snapshots_for_run(self, run_id: str) -> list[dict]:
        """Return a run's change-snapshot rows, oldest first.

        Args:
            run_id: The agent run id.

        Returns:
            One dict per (run, root) row.
        """
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM change_snapshots WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def change_snapshots_for_run_review(self, run_id: str) -> list[dict]:
        """Return one run's change-snapshot rows in the review row shape.

        Identical joined shape to :meth:`change_snapshots_for_conversation`
        (``run_created_at``/``run_status`` included) so the change-review
        provider can build a single run's ``ReviewTurn`` without scanning
        the whole conversation's history (Qodo, PR #1728) — and without
        the two paths ever diverging on row shape. Distinct from
        :meth:`change_snapshots_for_run`, whose bare-row shape existing
        revert/tracking callers depend on.

        Args:
            run_id: The agent run id.

        Returns:
            The run's rows joined with their run, oldest first.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT cs.*, ar.created_at AS run_created_at, ar.status AS run_status
                FROM change_snapshots cs
                JOIN agent_runs ar ON ar.id = cs.run_id
                WHERE cs.run_id = ?
                ORDER BY cs.id
                """,
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def change_snapshots_for_conversation(self, conversation_id: str) -> list[dict]:
        """Return a conversation's change-snapshot rows for turn history.

        Args:
            conversation_id: The Console conversation id.

        Returns:
            Rows joined with their runs, oldest first — the Review screen's
            "Last turn" selector data.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT cs.*, ar.created_at AS run_created_at, ar.status AS run_status
                FROM change_snapshots cs
                JOIN agent_runs ar ON ar.id = cs.run_id
                WHERE ar.conversation_id = ?
                ORDER BY cs.id
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_change_note(
        self,
        *,
        run_id: str,
        root: str,
        path: str,
        hunk_index: int,
        hunk_header: str,
        hunk_excerpt: str,
        note: str,
        snapshot_id: int | None = None,
        anchor_kind: str = "hunk",
        diff_line_index: int | None = None,
        diff_line_text: str | None = None,
    ) -> int:
        """Record a user-authored note anchored to a turn's diff.

        TASK-16800 (spec §1), anchor kinds extended by TASK-18060 Task 1
        (review-rail spec §4). The base anchor is ``(run_id, root, path,
        hunk_index, hunk_header)``; ``hunk_excerpt`` is captured once, at
        note-creation time, from the full diff text the caller already has
        -- it is the retention safety net that keeps display and delivery
        self-contained even after shadow-repo snapshot pruning.

        Three anchor kinds share this table (spec §4):

        - ``"hunk"`` (default, V1.5): anchored to a whole hunk, exactly as
          before this method gained the new keywords.
        - ``"diff_line"``: anchored to one line of the file's full diff
          text via ``diff_line_index``/``diff_line_text``, with the hunk
          fields ALSO populated (the hunk the line falls in) -- a
          deliberate convergence so the card's existing hunk-note filter
          renders line comments under their hunk with no card changes.
        - ``"file"``: a whole-file comment; callers pass the
          ``hunk_index=-1, hunk_header=''`` sentinels (and typically
          ``hunk_excerpt=''``) so the row can never match a real hunk.

        Args:
            run_id: The agent run whose diff this note is anchored to.
            root: Canonical root path of the changed file.
            path: The changed file's path (root-relative).
            hunk_index: 0-based index of the hunk over the FULL diff, or
                ``-1`` for a ``"file"`` note's sentinel.
            hunk_header: The hunk's ``"@@ -a,b +c,d @@ ..."`` line, verbatim,
                or ``""`` for a ``"file"`` note's sentinel.
            hunk_excerpt: The hunk body captured at note time (already
                capped/elided by the caller), or ``""`` for a ``"file"``
                note.
            note: The user's note text.
            snapshot_id: The owning ``change_snapshots`` row's own DB
                ``id`` (Qodo #6, PR #1779 fix round) -- disambiguates
                which of TWO same-``run_id``/root/path windows (a turn's
                own window and its surviving sub-agents' post-turn
                window, PR3a-1 Task 6c) this note's hunk actually came
                from, for the rare case where both windows happen to
                produce the exact same ``hunk_index``/``hunk_header``
                (identical position/line-count edits against different
                baselines yield byte-identical headers, since a header
                encodes only positions/counts, never content). ``None``
                (the default) only by callers that predate this column or
                have no snapshot row to anchor to.
            anchor_kind: ``"hunk"`` (default), ``"file"``, or
                ``"diff_line"`` (TASK-18060 Task 1). The default keeps
                every V1.5 caller of this method byte-compatible.
            diff_line_index: 0-based index over the file's FULL diff text
                (a distinct axis from ``hunk_index``'s hunk-count
                semantics), required for ``"diff_line"`` notes and
                ``None`` otherwise.
            diff_line_text: The anchored line, captured verbatim at
                note-creation time -- same retention posture as
                ``hunk_excerpt`` -- required for ``"diff_line"`` notes and
                ``None`` otherwise.

        Returns:
            The newly created note's row id.
        """
        self._require_execution_owner()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO change_notes
                    (run_id, root, path, hunk_index, hunk_header,
                     hunk_excerpt, note, created_at, delivered_at,
                     snapshot_id, anchor_kind, diff_line_index,
                     diff_line_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    root,
                    path,
                    hunk_index,
                    hunk_header,
                    hunk_excerpt,
                    note,
                    _now_iso(),
                    snapshot_id,
                    anchor_kind,
                    diff_line_index,
                    diff_line_text,
                ),
            )
            return int(cursor.lastrowid)

    def delete_change_note(self, note_id: int) -> bool:
        """Delete a pending (undelivered) note.

        Delivered notes are record -- once ``delivered_at`` is set a note
        can no longer be deleted, matching the card's "delivered notes
        lose the delete affordance" rule.

        Args:
            note_id: The note's row id.

        Returns:
            True if a pending note was deleted; False if the note does
            not exist or has already been delivered.
        """
        self._require_execution_owner()
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM change_notes WHERE id = ? AND delivered_at IS NULL",
                (note_id,),
            )
            return cursor.rowcount > 0

    def notes_for_run(self, run_id: str) -> list[dict]:
        """Return a run's change notes, oldest first.

        Args:
            run_id: The agent run id.

        Returns:
            One dict per note row (all columns), oldest first.
        """
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM change_notes WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def pending_notes_for_conversation(self, conversation_id: str) -> list[dict]:
        """Return a conversation's undelivered notes, oldest first.

        Joins through ``change_notes.run_id = agent_runs.id`` rather than
        a denormalized conversation id column (spec §1) -- ``agent_runs``
        is the one source of truth for which conversation a run belongs
        to, and notes span however many runs a conversation has had.

        Args:
            conversation_id: The Console conversation id.

        Returns:
            Pending (``delivered_at IS NULL``) note rows across every run
            of the conversation, oldest first.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT cn.* FROM change_notes cn
                JOIN agent_runs ar ON ar.id = cn.run_id
                WHERE ar.conversation_id = ? AND cn.delivered_at IS NULL
                ORDER BY cn.id
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def change_note_counts_for_conversation(
        self, conversation_id: str
    ) -> dict[tuple[str, str], int]:
        """Per-file note counts across a conversation's whole history.

        TASK-18060 Task 1 (review-rail spec §1/§4): the cross-turn "Changed
        files" rail section badges each file with a ``✎ N`` note count.
        Mirrors :meth:`pending_notes_for_conversation`'s JOIN-through-
        ``agent_runs`` shape (``agent_runs`` is the one source of truth for
        which conversation a run belongs to), but counts ALL of the
        conversation's notes -- pending and delivered alike, every anchor
        kind -- grouped by ``(root, path)`` in one parameterized query
        (no N+1 per file).

        Args:
            conversation_id: The Console conversation id.

        Returns:
            ``{(root, path): count}`` over every note across every run of
            the conversation. A ``(root, path)`` with zero notes is simply
            absent from the dict.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT cn.root, cn.path, COUNT(*) AS note_count
                FROM change_notes cn
                JOIN agent_runs ar ON ar.id = cn.run_id
                WHERE ar.conversation_id = ?
                GROUP BY cn.root, cn.path
                """,
                (conversation_id,),
            ).fetchall()
        return {
            (str(row["root"]), str(row["path"])): int(row["note_count"]) for row in rows
        }

    def delivered_notes_for_conversation(self, conversation_id: str) -> list[dict]:
        """Return a conversation's delivered notes, oldest first.

        TASK-16800 Task 6 fix round: the batched counterpart to
        ``pending_notes_for_conversation`` (same join shape, same
        precedent as the TASK-1972 no-N+1 fix for ``change_snapshots``)
        -- resume re-derivation needs every delivered note across every
        run of the conversation in ONE query, not one ``notes_for_run``
        call per re-derived run.

        Args:
            conversation_id: The Console conversation id.

        Returns:
            Delivered (``delivered_at IS NOT NULL``) note rows across
            every run of the conversation, oldest first. Each row carries
            ``delivered_by_run_id`` -- NULL for notes stamped before that
            column existed.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT cn.* FROM change_notes cn
                JOIN agent_runs ar ON ar.id = cn.run_id
                WHERE ar.conversation_id = ? AND cn.delivered_at IS NOT NULL
                ORDER BY cn.id
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_notes_delivered(
        self, note_ids: Sequence[int], delivered_by_run_id: str | None = None
    ) -> list[int]:
        """Stamp exactly the given notes as delivered.

        Spec §4: the delivery seam captures the precise id list it
        attached to the outbound message and stamps only that list at run
        completion -- never "all pending for the conversation". A note
        created after the list was captured (the mid-run race) is not in
        ``note_ids`` and so stays pending, riding the next send.

        Qodo #4 (PR #1779 fix round): the UPDATE's own
        ``AND delivered_at IS NULL`` guard means a note already stamped by
        a concurrent delivery (elsewhere) is silently skipped rather than
        re-stamped -- correct for the DB, but the caller previously had no
        way to know that skip happened, so the bridge's completion seam
        disclosed every id it captured regardless of what actually got
        stamped. Concurrent replies on one conversation are architecturally
        serialized today, so that race is not currently reachable in
        practice, but this makes the seam self-defending rather than
        relying on that invariant holding forever.

        Args:
            note_ids: The note ids to stamp delivered.
            delivered_by_run_id: The id of the run whose completion is
                doing this delivery (TASK-16800 Task 6 fix round) --
                distinct from each note's own ``run_id`` (the run whose
                diff it critiques). Stamped verbatim onto every row in
                ``note_ids``, alongside the same ``delivered_at``
                timestamp, so resume re-derivation can anchor the
                disclosure at the run that actually delivered it. Left
                ``None`` (the default) only by callers that predate this
                column or do not know/care which run is delivering.

        Returns:
            The subset of ``note_ids`` that this call ACTUALLY stamped
            (i.e. were still pending at the moment of the UPDATE) -- never
            more than ``note_ids``, and possibly fewer when a concurrent
            caller already delivered one of them first. Order is not
            significant to callers, all of which only ever test set
            membership against it.
        """
        self._require_execution_owner()
        ids = [int(note_id) for note_id in note_ids]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        stamp = _now_iso()
        with self.transaction() as conn:
            if delivered_by_run_id is not None:
                from .automatic_work import AutomaticWorkRefused
                from .mobile_import_authority import run_allowed

                if not run_allowed(conn, delivered_by_run_id):
                    raise AutomaticWorkRefused("import_review_required")
            conn.execute(
                f"UPDATE change_notes SET delivered_at = ?, "
                f"delivered_by_run_id = ? "
                f"WHERE id IN ({placeholders}) AND delivered_at IS NULL",
                (stamp, delivered_by_run_id, *ids),
            )
            # Portable (works against any bundled SQLite -- no RETURNING
            # dependency): re-select, in the SAME transaction/connection,
            # exactly the rows this UPDATE just wrote. `delivered_at =
            # stamp` alone (a value only this call could have produced)
            # already uniquely identifies them; `delivered_by_run_id IS ?`
            # is belt-and-suspenders (SQLite's `IS` compares correctly
            # against a NULL-bound parameter too).
            rows = conn.execute(
                f"SELECT id FROM change_notes WHERE id IN ({placeholders}) "
                f"AND delivered_at = ? AND delivered_by_run_id IS ?",
                (*ids, stamp, delivered_by_run_id),
            ).fetchall()
        return [int(row["id"]) for row in rows]

    #: Every ``agent_runs`` column EXCEPT ``steps`` -- the explicit list
    #: the metadata-only read path (AC#2) selects, so a caller that only
    #: wants status/budget/result/etc never even pulls the (potentially
    #: large, legacy-blob) ``steps`` TEXT value off the page, let alone
    #: parses it. Kept as one constant so the two metadata SELECTs below
    #: can't drift apart from each other.
    _METADATA_COLUMNS = (
        "id, conversation_id, parent_run_id, agent_kind, task, status, "
        "result, budget, created_at, updated_at, assistant_message_id, "
        "agent_definition, definition_fingerprint, wake_delivered_at, "
        "resumed_from_run_id, spawn_event_id, budget_tokens, work_chain_id"
    )

    def _batch_hydrate_steps(
        self, conn: sqlite3.Connection, run_ids: Sequence[str]
    ) -> dict[str, list[dict]]:
        """Fetch every ``agent_run_steps`` row for many runs in ONE query.

        Mirrors this file's existing no-N+1 precedent (e.g. TASK-1972's
        conversation-level ``change_snapshots`` fetch): a multi-row read
        (``list_runs``, ``undelivered_wake_runs``) must not issue one
        child-table query per returned run.

        Args:
            conn: An open connection (read or write).
            run_ids: The run ids to fetch step rows for. Duplicates are
                harmless; an empty sequence short-circuits without a query.

        Returns:
            ``{run_id: [step_dict, ...]}`` in ``seq`` order, for every
            run_id that has at least one row. A run_id with zero rows is
            simply absent (not present with an empty list).

        Note:
            Issued in chunks of ``_IN_CLAUSE_CHUNK`` ids, because a bound
            parameter per id runs into SQLite's host-parameter ceiling and
            no caller bounds the list (``ConsoleAgentController.
            subagent_runs`` asks for every run in a conversation). Chunking
            keeps the no-N+1 property -- one query per 900 runs, not per run.
        """
        ids = list(dict.fromkeys(run_ids))
        if not ids:
            return {}
        grouped: dict[str, list[dict]] = {}
        for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
            chunk = ids[start : start + _IN_CLAUSE_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT run_id, payload FROM agent_run_steps "
                f"WHERE run_id IN ({placeholders}) ORDER BY run_id, seq",
                chunk,
            ).fetchall()
            for row in rows:
                grouped.setdefault(row["run_id"], []).append(json.loads(row["payload"]))
        return grouped

    def _rows_to_dicts(
        self, conn: sqlite3.Connection, rows: Sequence[sqlite3.Row]
    ) -> list[dict]:
        """Turn ``agent_runs`` rows into API dicts, with full step hydration.

        DUAL READ (task-18601 part A, AC#4): a run's steps can live in
        TWO places -- the legacy ``agent_runs.steps`` JSON blob (every run
        written before this change, and never touched again by
        ``append_steps`` from now on) and the ``agent_run_steps`` child
        table (every append from now on, for both brand-new runs and a
        legacy run that gets appended to again after this change landed).

        Chosen strategy: READ AND CONCATENATE both sources (blob steps
        first, then child rows in ``seq`` order) rather than migrating a
        legacy blob into rows on first append. Trade-off, deliberately
        accepted: a run that mixes legacy blob-steps with new child rows
        pays one extra query per hydrating read (parse the blob + select
        the child rows) -- negligible next to the O(n^2) writer cost this
        task fixes, and a steps-hydrating read of n steps is at best O(n)
        regardless (it returns n items). The alternative (migrate-on-
        first-append) would need a write on a READ-triggered path or an
        extra step inside ``append_steps`` proper, and would still need a
        migration guard forever (a DB can be opened by an older binary
        between two appends). Concatenate-at-read is simpler and never
        mutates data implicitly. A run created after this change has an
        empty blob ('[]'), so its hydration is one indexed child-table
        SELECT with no JSON blob to parse at all.

        Args:
            conn: An open connection (read or write) -- used for the
                child-table query; a bare ``sqlite3.Row`` has no DB access
                of its own, so this can no longer be a ``@staticmethod``.
            rows: The ``agent_runs`` rows to convert.

        Returns:
            One dict per input row, in the same order, with ``steps`` a
            list of dicts (blob steps then child-row steps, in order) and
            ``budget`` JSON-decoded.
        """
        rows = list(rows)
        child_by_run = self._batch_hydrate_steps(conn, [r["id"] for r in rows])
        records: list[dict] = []
        for row in rows:
            record = dict(row)
            blob_steps = json.loads(record["steps"] or "[]")
            record["steps"] = blob_steps + child_by_run.get(record["id"], [])
            record["budget"] = (
                json.loads(record["budget"]) if record["budget"] else None
            )
            records.append(record)
        return records

    def _row_to_dict(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
        """Single-row convenience wrapper around :meth:`_rows_to_dicts`."""
        return self._rows_to_dicts(conn, [row])[0]

    @staticmethod
    def _metadata_row_to_dict(row: sqlite3.Row) -> dict:
        """Row -> dict for the metadata-only read path (AC#2).

        No ``steps`` key at all -- deliberately, not ``[]`` and not
        ``None``: every caller of the metadata-only methods below is
        audited to never touch ``record["steps"]`` (see their docstrings
        for exactly which real call site each replaced and why it is
        provably steps-free), so a future caller that reaches for it by
        mistake gets a loud ``KeyError`` instead of silently reading "no
        steps recorded" off a query that never asked the DB about steps
        at all. This never touches ``agent_run_steps`` and never
        ``json.loads``es the legacy blob -- the caller's SELECT (see
        ``_METADATA_COLUMNS``) doesn't even fetch the ``steps`` column.
        """
        record = dict(row)
        record["budget"] = json.loads(record["budget"]) if record["budget"] else None
        return record

    def create_run(
        self,
        *,
        conversation_id: str,
        agent_kind: str,
        task: str | None = None,
        parent_run_id: str | None = None,
        budget: dict | None = None,
        assistant_message_id: str | None = None,
        agent_definition: str | None = None,
        definition_fingerprint: str | None = None,
        resumed_from_run_id: str | None = None,
        spawn_event_id: str | None = None,
        run_id: str | None = None,
        work_chain_id: str | None = None,
        resolved_provider: str | None = None,
        resolved_model: str | None = None,
        resolved_base_url: str | None = None,
        resolved_params_json: str | None = None,
        fallback_targets_json: str | None = None,
        active_fallback_index: int = 0,
    ) -> str:
        """Create a new run record in ``running`` status.

        Args:
            conversation_id: The owning Console conversation's id.
            agent_kind: Caller-owned kind, such as ``"primary"``,
                ``"subagent"``, or ``"local_command"``.
            task: A generic run label or sub-agent task; ``None`` when the
                caller does not record one.
            parent_run_id: The parent run's id for a sub-agent; ``None``
                for a primary run.
            budget: The run's ``RunBudget`` serialized to a dict, stored
                as JSON for later inspection; ``None`` if not recorded.
            assistant_message_id: The persisted id of the assistant reply
                this run produced, if already known at creation time;
                ``None`` (the common case) when it will be recorded later
                via ``set_run_assistant_message_id`` once the reply is
                persisted.
            agent_definition: The name of the agent definition used for
                this run, if spawned from a definition; ``None`` otherwise.
            definition_fingerprint: The fingerprint hash of the agent
                definition used for this run, for audit trail purposes;
                ``None`` if not applicable.
            resumed_from_run_id: For a CONTINUATION of a finished
                sub-agent (fleet PR3b Task 4): the run id this run was
                seeded from. ``None`` for every ordinary run.
            spawn_event_id: Stable parent Trace event that caused this run.
                ``None`` for primary and legacy runs.
            run_id: Preallocated stable identity; generated when omitted.
            work_chain_id: Immutable accepted-work lineage. Children inherit
                their parent's chain when omitted; legacy roots remain NULL.
            resolved_provider: v21 (ADR-344, TASK-32477): the provider the
                spawn actually routed to after preset resolution; ``None``
                when routing was not resolved at spawn time.
            resolved_model: The resolved model id; ``None`` likewise.
            resolved_base_url: The resolved endpoint base URL; ``None``
                likewise.
            resolved_params_json: The resolved sampling params as a raw
                JSON object string, stored verbatim for resume to reuse;
                ``None`` likewise.

        Returns:
            The newly created run's id (a hex UUID4).
        """
        self._require_execution_owner()
        run_id = run_id or uuid.uuid4().hex
        now = _now_iso()
        with self.transaction() as conn:
            if parent_run_id:
                parent = conn.execute(
                    "SELECT conversation_id, work_chain_id FROM agent_runs WHERE id=?",
                    (parent_run_id,),
                ).fetchone()
                if parent is not None:
                    if parent["conversation_id"] != conversation_id:
                        raise ValueError("parent chain scope mismatch")
                    if parent["work_chain_id"] is not None:
                        if (
                            work_chain_id is not None
                            and work_chain_id != parent["work_chain_id"]
                        ):
                            raise ValueError("child chain conflicts with parent")
                        work_chain_id = parent["work_chain_id"]
            if work_chain_id is not None:
                chain = self.automatic_work._chain(conn, work_chain_id)
                if chain["conversation_id"] != conversation_id:
                    raise ValueError("run chain scope mismatch")
            conn.execute(
                """INSERT INTO agent_runs
                   (id, conversation_id, parent_run_id, agent_kind, task,
                    status, steps, result, budget, created_at, updated_at,
                    assistant_message_id, agent_definition, definition_fingerprint,
                    resumed_from_run_id, spawn_event_id, work_chain_id,
                    resolved_provider, resolved_model,
                    resolved_base_url, resolved_params_json, fallback_targets_json, active_fallback_index)
                   VALUES (?, ?, ?, ?, ?, 'running', '[]', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    conversation_id,
                    parent_run_id,
                    agent_kind,
                    task,
                    json.dumps(budget) if budget is not None else None,
                    now,
                    now,
                    assistant_message_id,
                    agent_definition,
                    definition_fingerprint,
                    resumed_from_run_id,
                    spawn_event_id,
                    work_chain_id,
                    resolved_provider,
                    resolved_model,
                    resolved_base_url,
                    resolved_params_json,
                    fallback_targets_json,
                    active_fallback_index,
                ),
            )
        return run_id

    def create_agent_definition(self, defn: AgentDefinition) -> str:
        """Insert a definition; returns its id.

        Raises:
            ValueError: On validation failure, or a duplicate live name.
        """
        self._require_execution_owner()
        errors = validate_agent_definition(defn)
        if errors:
            raise ValueError("; ".join(errors))
        wall_cap = (
            float(defn.max_wall_seconds) if defn.max_wall_seconds is not None else None
        )
        definition_id = uuid.uuid4().hex
        now = _now_iso()
        try:
            with self.transaction() as conn:
                conn.execute(
                    """INSERT INTO agent_definitions
                       (id, name, description, instructions, tool_allowlist,
                        model, provider, params_json, fallback_models_json, enabled,
                        max_wall_seconds, deleted, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                    (
                        definition_id,
                        defn.name,
                        defn.description,
                        defn.instructions,
                        json.dumps(list(defn.tool_allowlist)),
                        defn.model,
                        defn.provider,
                        json.dumps(params_to_dict(defn.params)),
                        json.dumps(defn.fallback_models),
                        1 if defn.enabled else 0,
                        wall_cap,
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"an agent named '{defn.name}' already exists") from exc
        return definition_id

    def update_agent_definition(
        self, definition_id: str, defn: AgentDefinition
    ) -> None:
        """Replace a definition's fields (same raises as create).

        Raises:
            ValueError: On validation failure, a duplicate live name, or
                when ``definition_id`` doesn't match any live (non-deleted)
                row -- without this check a missing/soft-deleted id was a
                silent no-op and the caller (Settings ▸ Agents) would still
                report "Saved".
        """
        self._require_execution_owner()
        errors = validate_agent_definition(defn)
        if errors:
            raise ValueError("; ".join(errors))
        wall_cap = (
            float(defn.max_wall_seconds) if defn.max_wall_seconds is not None else None
        )
        try:
            with self.transaction() as conn:
                cursor = conn.execute(
                    """UPDATE agent_definitions
                       SET name = ?, description = ?, instructions = ?,
                           tool_allowlist = ?, model = ?, provider = ?,
                           params_json = ?, fallback_models_json = ?, enabled = ?,
                           max_wall_seconds = ?, updated_at = ?
                       WHERE id = ? AND deleted = 0""",
                    (
                        defn.name,
                        defn.description,
                        defn.instructions,
                        json.dumps(list(defn.tool_allowlist)),
                        defn.model,
                        defn.provider,
                        json.dumps(params_to_dict(defn.params)),
                        json.dumps(defn.fallback_models),
                        1 if defn.enabled else 0,
                        wall_cap,
                        _now_iso(),
                        definition_id,
                    ),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"agent definition not found: {definition_id}")
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"an agent named '{defn.name}' already exists") from exc

    def soft_delete_agent_definition(self, definition_id: str) -> None:
        self._require_execution_owner()
        with self.transaction() as conn:
            conn.execute(
                "UPDATE agent_definitions SET deleted = 1, updated_at = ? WHERE id = ?",
                (_now_iso(), definition_id),
            )

    def _definition_row_to_dict(self, row: sqlite3.Row) -> dict:
        data = {key: row[key] for key in row.keys()}
        data["tool_allowlist"] = json.loads(data["tool_allowlist"] or "[]")
        # v21 (ADR-344, TASK-32477): hand ``definition_from_row`` a decoded
        # params mapping under the ``params`` key -- the same contract
        # ``tool_allowlist`` above follows (JSON text in, decoded value
        # out). ``provider`` needs no decoding and flows through as-is.
        data["params"] = json.loads(data.pop("params_json") or "{}")
        data["fallback_models"] = json.loads(data.pop("fallback_models_json") or "[]")
        data.pop("deleted", None)
        return data

    def list_agent_definitions(self, enabled_only: bool = False) -> list[dict]:
        """Live (non-deleted) definitions ordered by name."""
        query = "SELECT * FROM agent_definitions WHERE deleted = 0"
        if enabled_only:
            query += " AND enabled = 1"
        query += " ORDER BY name"
        with self.connection() as conn:
            if not enabled_only:
                rows = conn.execute(query).fetchall()
            else:
                from tldw_chatbook.Chat.console_trace_read_budget import (
                    _TraceReadBudget,
                )

                from .mobile_consolidation_receipts import _imported_definition_ids

                if conn.in_transaction:
                    raise ValueError("mobile_owner_receipt_committed_snapshot_required")
                conn.execute("BEGIN")
                try:
                    imported = _imported_definition_ids(conn, _TraceReadBudget())
                    rows = [
                        row for row in conn.execute(query) if row["id"] not in imported
                    ]
                finally:
                    conn.rollback()
        return [self._definition_row_to_dict(row) for row in rows]

    def get_agent_definition(self, definition_id: str) -> dict | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent_definitions WHERE id = ? AND deleted = 0",
                (definition_id,),
            ).fetchone()
        return self._definition_row_to_dict(row) if row else None

    def append_steps(self, run_id: str, steps: list[dict]) -> None:
        """Append step records to a run's step log.

        task-18601 part A: this used to be read-modify-write on the whole
        ``agent_runs.steps`` JSON blob (read it, ``json.loads``, extend,
        ``json.dumps``, rewrite the whole column) -- O(n) work per call
        where n is every step ever recorded for the run, so O(n^2) over a
        run's lifetime. Measured on a real DB: the 2000th append cost 44x
        the 1st, ~5.4 minutes of write churn extrapolated to a 25k-step
        run. Now a pure ``INSERT`` into ``agent_run_steps`` -- no read of
        the existing log at all, just an existence check on ``run_id``
        (an indexed point lookup) and a ``SELECT MAX(seq)`` (also indexed,
        via the ``(run_id, seq)`` primary key -- SQLite answers a
        ``MAX(seq) WHERE run_id = ?`` by walking straight to the last
        matching index entry, not by scanning every row). ``agent_runs.
        steps`` itself is left untouched -- see ``_rows_to_dicts``'s
        dual-read docstring for how a run's full step list is reassembled
        at read time.

        Concurrency: computing ``next_seq`` and inserting the new rows
        both happen inside the SAME ``self.transaction()`` (``BEGIN
        IMMEDIATE``), which is this file's existing multi-writer-thread
        discipline (see ``transaction()``'s own docstring: "a primary run
        and its sub-agent runs" write concurrently today, each from its
        own thread's held connection). ``BEGIN IMMEDIATE`` acquires
        SQLite's single write lock up front, so a second thread's
        ``append_steps`` call on ANY run blocks (up to ``busy_timeout``)
        until this transaction commits or rolls back -- there is no
        window between the ``MAX(seq)`` read and the ``INSERT`` for a
        second writer to compute the same ``next_seq`` and collide on the
        ``(run_id, seq)`` primary key.

        Args:
            run_id: The run to append to.
            steps: Serialized ``AgentStep`` dicts, appended in order after
                any steps already recorded (both the legacy blob's steps
                and any already-inserted rows).

        Raises:
            KeyError: If ``run_id`` does not exist.
        """
        self._require_execution_owner()
        stamp = _now_iso()
        with self.transaction() as conn:
            exists = conn.execute(
                "SELECT 1 FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown run id: {run_id}")
            if steps:
                max_row = conn.execute(
                    "SELECT MAX(seq) AS max_seq FROM agent_run_steps WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                next_seq = (
                    int(max_row["max_seq"]) + 1
                    if max_row and max_row["max_seq"] is not None
                    else 0
                )
                conn.executemany(
                    "INSERT INTO agent_run_steps (run_id, seq, payload, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (run_id, next_seq + offset, json.dumps(step), stamp)
                        for offset, step in enumerate(steps)
                    ],
                )
            conn.execute(
                "UPDATE agent_runs SET updated_at = ? WHERE id = ?",
                (stamp, run_id),
            )

    def insert_steps_at_indices(
        self, run_id: str, steps: Sequence[tuple[int, dict]]
    ) -> None:
        """Insert caller-indexed steps without rewriting existing rows.

        Live capture calls this with one step; terminal recovery calls it
        with the complete outcome. Validation and canonical JSON encoding
        finish before the write lock. Under the lock, an identical retry is
        a no-op, missing rows are inserted, and divergent durable indices are
        collected. The transaction commits before ``AgentStepConflictError``
        reports those conflicts, so recovery never loses unrelated rows.
        Step inserts do not change ``agent_runs.updated_at`` because that
        timestamp records lifecycle transitions used by wake classification.

        Raises:
            KeyError: If ``run_id`` does not exist.
            TypeError: If an index or payload has the wrong type, or JSON
                serialization fails.
            ValueError: If an index is negative or disagrees with its payload.
            AgentStepConflictError: If one index has divergent payloads.
        """
        self._require_execution_owner()
        prepared: dict[int, str] = {}
        for index, payload in steps:
            canonical = _canonical_step_payload(index, payload)
            if index in prepared and prepared[index] != canonical:
                raise AgentStepConflictError(
                    f"conflicting step payloads for run index {index}"
                )
            prepared[index] = canonical

        stamp = _now_iso()
        conflicts: list[int] = []
        with self.transaction() as conn:
            exists = conn.execute(
                "SELECT 1 FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown run id: {run_id}")
            for index, canonical in prepared.items():
                existing = conn.execute(
                    "SELECT payload FROM agent_run_steps WHERE run_id = ? AND seq = ?",
                    (run_id, index),
                ).fetchone()
                if existing is not None:
                    try:
                        stored = json.dumps(
                            json.loads(existing["payload"]),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    except (TypeError, ValueError):
                        conflicts.append(index)
                        continue
                    if stored != canonical:
                        conflicts.append(index)
                    continue
                conn.execute(
                    "INSERT INTO agent_run_steps (run_id, seq, payload, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (run_id, index, canonical, stamp),
                )
        if conflicts:
            indices = ", ".join(str(index) for index in conflicts)
            raise AgentStepConflictError(
                f"step payload conflicts with durable indices: {indices}"
            )

    def set_status(
        self,
        run_id: str,
        status: str,
        result: str | None = None,
        *,
        budget_tokens: int | None = None,
    ) -> bool:
        """Update a run's terminal (or in-progress) status.

        A run already in a terminal status is never rewritten (first-writer-wins),
        because an abandoned child thread can persist after the coordinator recorded
        a terminal status, and we must not overwrite that with a late update.

        Args:
            run_id: The run to update.
            status: The new status (e.g. ``"done"``, ``"stuck"``,
                ``"error"``, ``"cancelled"``, ``"superseded"``).
            result: The final answer text (primary) or sub-agent result
                text; when ``None`` the existing ``result`` column is left
                unchanged (``COALESCE``), so a status-only update never
                clobbers a previously recorded result.
            budget_tokens: Completed run-budget counter, which may include
                cache weighting or estimates. The first known value is kept;
                a late outcome may fill NULL after cancellation without
                replacing the terminal status or result. None keeps it unknown.

        Returns:
            True if the run was updated (a row changed), False if the run is
            already terminal or does not exist. Filling an unknown budget
            counter alone does not change this status-update return value.
        """
        self._require_execution_owner()
        if budget_tokens is not None and (
            type(budget_tokens) is not int or not 0 <= budget_tokens < 2**63
        ):
            raise ValueError("budget_tokens must be a nonnegative SQLite integer")
        placeholders = ",".join("?" for _ in TERMINAL_RUN_STATUSES)
        with self.transaction() as conn:
            if budget_tokens is not None:
                conn.execute(
                    "UPDATE agent_runs SET budget_tokens = ? "
                    "WHERE id = ? AND budget_tokens IS NULL",
                    (budget_tokens, run_id),
                )
            cursor = conn.execute(
                "UPDATE agent_runs SET status = ?, "
                "result = COALESCE(?, result), updated_at = ? "
                f"WHERE id = ? AND status NOT IN ({placeholders})",
                (status, result, _now_iso(), run_id, *sorted(TERMINAL_RUN_STATUSES)),
            )
        return cursor.rowcount > 0

    def set_terminal_with_step(
        self,
        run_id: str,
        status: str,
        result: str | None,
        terminal_step: dict,
        *,
        budget_tokens: int | None = None,
    ) -> bool:
        """Atomically persist a first-writer terminal state and observation."""
        self._require_execution_owner()
        if status not in TERMINAL_RUN_STATUSES:
            raise ValueError("status must be terminal")
        if budget_tokens is not None and (
            type(budget_tokens) is not int or not 0 <= budget_tokens < 2**63
        ):
            raise ValueError("budget_tokens must be a nonnegative SQLite integer")
        index = terminal_step.get("index")
        canonical = _canonical_step_payload(index, terminal_step)
        placeholders = ",".join("?" for _ in TERMINAL_RUN_STATUSES)
        stamp = _now_iso()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT status FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown run id: {run_id}")
            existing = conn.execute(
                "SELECT payload FROM agent_run_steps WHERE run_id = ? AND seq = ?",
                (run_id, index),
            ).fetchone()
            if existing is not None:
                stored = json.dumps(
                    json.loads(existing["payload"]),
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if stored != canonical:
                    raise AgentStepConflictError(
                        f"step payload conflicts with durable index: {index}"
                    )
            if budget_tokens is not None:
                conn.execute(
                    "UPDATE agent_runs SET budget_tokens = ? "
                    "WHERE id = ? AND budget_tokens IS NULL",
                    (budget_tokens, run_id),
                )
            if row["status"] in TERMINAL_RUN_STATUSES:
                return False
            if existing is None:
                conn.execute(
                    "INSERT INTO agent_run_steps (run_id, seq, payload, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (run_id, index, canonical, stamp),
                )
            cursor = conn.execute(
                "UPDATE agent_runs SET status = ?, "
                "result = COALESCE(?, result), updated_at = ? "
                f"WHERE id = ? AND status NOT IN ({placeholders})",
                (status, result, stamp, run_id, *sorted(TERMINAL_RUN_STATUSES)),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("terminal status changed during transaction")
        return True

    def continuation_budget(self, conversation_id: str, run_id: str) -> dict | None:
        """Read this sub-agent's recorded budget and continuation ancestors.

        Each run is counted once; siblings, primary runs, and foreign
        conversations are excluded. Missing history/counters or cycles leave
        the result partial. This is budget accounting, not billed provider usage.

        Args:
            conversation_id: Conversation whose ancestry may be read.
            run_id: Selected sub-agent run, including that run in the sum.

        Returns:
            Budget tokens, run and recorded-run counts, and completeness;
            None if the selected sub-agent is not in this conversation.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """WITH RECURSIVE chain AS (
                    SELECT id, resumed_from_run_id, budget_tokens, status
                    FROM agent_runs
                    WHERE id = ? AND conversation_id = ? AND agent_kind = 'subagent'
                    UNION
                    SELECT parent.id, parent.resumed_from_run_id,
                           parent.budget_tokens, parent.status
                    FROM agent_runs AS parent JOIN chain
                      ON parent.id = chain.resumed_from_run_id
                    WHERE parent.conversation_id = ? AND parent.agent_kind = 'subagent'
                ) SELECT resumed_from_run_id, budget_tokens, status FROM chain""",
                (run_id, conversation_id, conversation_id),
            ).fetchall()
        if not rows:
            return None
        recorded = [
            row["budget_tokens"] for row in rows if row["budget_tokens"] is not None
        ]
        return {
            "budget_tokens": sum(recorded),
            "run_count": len(rows),
            "recorded_run_count": len(recorded),
            "complete": (
                len(recorded) == len(rows)
                and any(row["resumed_from_run_id"] is None for row in rows)
                and all(row["status"] in TERMINAL_RUN_STATUSES for row in rows)
            ),
        }

    def reconcile_orphaned_runs(self) -> int:
        """Mark runs left ``running`` by a crashed process as ``error``.

        A hard crash between run start (``create_run`` -> ``running``) and run
        end (``set_status`` at finalize) leaves a row stuck ``running``
        forever. On an execution-owned open, flip those rows to ``error``
        with a default ``result`` (preserving any partial result via COALESCE).
        The physical run-store lease excludes a competing process before this
        sweep, including explicit calls; read-only handles always refuse it.

        No-ops (returns ``0`` without touching the database) for in-memory
        databases and for any file path already reconciled once in this
        process (tracked via ``_swept_paths``). The guard lives here, not
        just in ``__init__``'s auto-call, so a later *explicit* call to this
        method within the same process is also a no-op -- it must not sweep
        up a run that legitimately started running after the first sweep
        (e.g. one created by this same still-live process).

        The path is registered in ``_swept_paths`` only *after* the sweep's
        transaction has committed successfully (i.e. after the ``with
        self.transaction()`` block below exits normally). ``transaction()``
        rolls back and re-raises on any error -- e.g. a transient
        ``sqlite3.OperationalError: database is locked`` -- so registering
        beforehand would leave the path permanently marked "swept" even
        though nothing was actually reconciled, silently defeating AC#2's
        crash-recovery guarantee for the rest of the process. A clean sweep
        that finds zero orphaned rows still registers the path (it commits
        successfully; it just has nothing to update).

        Recovery remains lazy: the first execution-capable open sweeps once.
        Non-owning inspection can see unreconciled rows, but cannot execute or
        turn their persisted status into live-process authority (ADR-244).

        Returns:
            The number of rows reconciled (``0`` if skipped by a guard).

        Raises:
            Exception: Re-raised (from ``transaction()``) on any error
                while sweeping; the path is left unregistered so a later
                call in this process retries the sweep.
        """
        from .mobile_import_authority import run_allowed

        self._require_execution_owner()
        if self.is_memory_db or self.db_path_str in self._swept_paths:
            return 0
        with self.transaction() as conn:
            # TASK-32804.10: step payloads for the terminal-row scan are
            # hydrated once through the class's chunked batch hydrate
            # (no N+1) and memoised here, instead of one SELECT +
            # json.loads per run inside the sweep.
            _observation_steps: dict[str, list[dict]] = {}

            def run_observations(run_id: str) -> tuple[list[dict], int, str]:
                if run_id not in _observation_steps:
                    _observation_steps[run_id] = self._batch_hydrate_steps(
                        conn, [run_id]
                    ).get(run_id, [])
                parsed = _observation_steps[run_id]
                ordered = [
                    step
                    for step in parsed
                    if isinstance(step.get("owner_seq"), int)
                    and isinstance(step.get("index"), int)
                ]
                latest = max(
                    ordered,
                    key=lambda step: (step["owner_seq"], step["index"]),
                    default=None,
                )
                owner_seq = latest["owner_seq"] if latest is not None else -1
                parent = (
                    f"agent-step:{run_id}:{latest['index']}"
                    if latest is not None
                    else f"agent-run:{run_id}"
                )
                return parsed, owner_seq, parent

            def insert_recovery_diagnostic(
                run_id: str,
                index: int,
                summary: str,
                field_states: dict[str, str],
            ) -> None:
                _steps, owner_seq, parent = run_observations(run_id)
                diagnostic = {
                    "index": index,
                    "kind": "capture_failed",
                    "summary": summary,
                    "created_at": observed_at,
                    "status": "incomplete",
                    "owner_seq": owner_seq + 1,
                    "parent_event_id": parent,
                    "source_event_id": None,
                    "field_states": {
                        "payload": "capture_failed",
                        **field_states,
                    },
                    "sensitivity": "diagnostic",
                }
                canonical = _canonical_step_payload(index, diagnostic)
                conn.execute(
                    "INSERT OR IGNORE INTO agent_run_steps "
                    "(run_id, seq, payload, created_at) VALUES (?, ?, ?, ?)",
                    (run_id, index, canonical, observed_at),
                )

            orphan_rows = conn.execute(
                "SELECT id, conversation_id, assistant_message_id "
                "FROM agent_runs WHERE status = 'running' "
                "AND agent_kind IN ('primary', 'subagent')"
            ).fetchall()
            orphan_rows = [row for row in orphan_rows if run_allowed(conn, row["id"])]
            orphan_ids = [row["id"] for row in orphan_rows]
            local_orphan_ids = [
                row["id"]
                for row in conn.execute(
                    "SELECT id FROM agent_runs WHERE status = 'running' "
                    "AND agent_kind = 'local_command'"
                ).fetchall()
            ]
            local_orphan_ids = [
                identity for identity in local_orphan_ids if run_allowed(conn, identity)
            ]
            observed_at = _now_iso()
            diagnostic_index = AGENT_LIFECYCLE_INDEX_BASE + 500
            for orphan in orphan_rows:
                run_id = str(orphan["id"])
                self._publish_console_activity_in_transaction(
                    conn,
                    origin="fleet_survivor",
                    logical_outcome_id=f"fleet-run:{run_id}",
                    status="failed",
                    session_id=None,
                    conversation_id=str(orphan["conversation_id"]),
                    run_id=run_id,
                    assistant_message_id=orphan["assistant_message_id"],
                )
                insert_recovery_diagnostic(
                    run_id,
                    diagnostic_index,
                    "Terminal state repaired after app restart",
                    {"reconciliation": "observed"},
                )
                conn.execute(
                    "UPDATE agent_runs SET status = 'error', "
                    "result = COALESCE(result, 'Interrupted by app restart'), "
                    "updated_at = ? WHERE id = ? AND status = 'running'",
                    (observed_at, run_id),
                )
            for run_id in local_orphan_ids:
                conn.execute(
                    "UPDATE agent_runs SET status = 'error', updated_at = ? "
                    "WHERE id = ? AND status = 'running' "
                    "AND agent_kind = 'local_command'",
                    (observed_at, run_id),
                )
            terminal_kind = {
                "done": "agent_run_completed",
                "cancelled": "agent_run_cancelled",
                "superseded": "agent_run_superseded",
                "error": "agent_run_failed",
                "stuck": "agent_run_failed",
            }
            terminal_rows = conn.execute(
                "SELECT id, status FROM agent_runs WHERE status != 'running' "
                "AND agent_kind IN ('primary', 'subagent')"
            ).fetchall()
            terminal_rows = [
                row for row in terminal_rows if run_allowed(conn, row["id"])
            ]
            # Pre-load the whole scan's step payloads in one batched read so
            # run_observations below never queries per row (TASK-32804.10).
            _hydrated_terminal = self._batch_hydrate_steps(
                conn, [row["id"] for row in terminal_rows]
            )
            for _terminal_row in terminal_rows:
                _observation_steps.setdefault(
                    _terminal_row["id"], _hydrated_terminal.get(_terminal_row["id"], [])
                )
            split_rows = 0
            repaired_orphans = set(orphan_ids)
            for row in terminal_rows:
                if row["id"] in repaired_orphans:
                    continue
                expected_kind = terminal_kind.get(row["status"])
                if expected_kind is None:
                    continue
                steps, _owner_seq, _parent = run_observations(row["id"])
                if any(step.get("kind") == expected_kind for step in steps):
                    continue
                insert_recovery_diagnostic(
                    row["id"],
                    AGENT_LIFECYCLE_INDEX_BASE + 501,
                    "Preexisting terminal state lacked lifecycle capture",
                    {
                        "reconciliation": "observed",
                        expected_kind: "not_observed",
                    },
                )
                split_rows += 1
            rowcount = len(orphan_ids) + len(local_orphan_ids) + split_rows
        self._swept_paths.add(self.db_path_str)
        return rowcount

    def set_run_assistant_message_id(
        self, run_id: str, assistant_message_id: str | None
    ) -> None:
        """Record the persisted id of the assistant reply a run produced.

        Args:
            run_id: The run to update.
            assistant_message_id: The persisted message id of the
                assistant reply this run produced; ``None`` clears a
                previously recorded id.
        """
        self._require_execution_owner()
        with self.transaction() as conn:
            conn.execute(
                "UPDATE agent_runs SET assistant_message_id = ?, "
                "updated_at = ? WHERE id = ?",
                (assistant_message_id, _now_iso(), run_id),
            )

    def get_run(self, run_id: str) -> dict | None:
        """Fetch one run record.

        Args:
            run_id: The run to fetch.

        Returns:
            The run as a dict (``steps``/``budget`` JSON-decoded), or
            ``None`` if ``run_id`` does not exist.
        """
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            return self._row_to_dict(conn, row) if row else None

    def get_run_metadata(self, run_id: str) -> dict | None:
        """Fetch one run's METADATA ONLY -- never touches the step log.

        task-18601 part A, AC#2: a plain single-row SELECT over
        ``_METADATA_COLUMNS`` (everything except ``steps``), so this
        never fetches the ``steps`` blob off the page, never queries
        ``agent_run_steps``, and never ``json.loads``es anything but
        ``budget``. The returned dict has NO ``steps`` key at all -- see
        ``_metadata_row_to_dict`` for why that is deliberate.

        Use this instead of :meth:`get_run` wherever the caller only
        inspects status/budget/result/task/etc, never
        ``record["steps"]``. Two real call sites were switched to this
        when it was added: ``ConsoleFleetWakeCoordinator._rows_for``
        (the pending-wake poll -- ``compose_wake_notice`` only reads
        id/agent_definition/status/task/result) and
        ``AgentService.send_to_agent``'s "run finished in an earlier
        session" check (only reads agent_kind/conversation_id/status).
        :meth:`get_run` keeps its full (steps-hydrating) contract
        unchanged for every other caller -- e.g.
        ``change_review_screen.tool_touched_relpaths``, which reads
        ``record["steps"]`` directly.

        Args:
            run_id: The run to fetch.

        Returns:
            The run as a dict with ``budget`` JSON-decoded and NO
            ``steps`` key, or ``None`` if ``run_id`` does not exist.
        """
        with self.connection() as conn:
            row = conn.execute(
                f"SELECT {self._METADATA_COLUMNS} FROM agent_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        return self._metadata_row_to_dict(row) if row else None

    def get_run_fresh(self, run_id: str) -> dict | None:
        """Fetch one run through a dedicated, immediately-closed connection.

        task-15863: the per-thread held connection (``_held_connection``)
        is a WAL reader, and in Python's ``sqlite3`` ANY unfinalized
        statement on a connection holds its implicit read transaction
        open -- pinning that connection's snapshot. Every later read on
        the same thread then reports the world as of the pin: live
        verification caught the auto-wake notice labelling a child
        ``running`` a full minute after its terminal ``done`` committed.
        This escape hatch reads through a brand-new connection that
        cannot inherit any pinned snapshot; callers use it when a held
        read returns a state the caller can PROVE stale (the wake path's
        rule: a settled child's row can never legitimately read
        non-terminal).

        In-memory databases fall back to the held read: a second
        connection to ``:memory:`` opens a different, empty database.

        Args:
            run_id: The run to fetch.

        Returns:
            The run as a dict (``steps``/``budget`` JSON-decoded), or
            ``None`` if ``run_id`` does not exist.
        """
        if self.is_memory_db:
            return self.get_run(run_id)
        with core_operation(self):
            conn = self._get_connection()
            try:
                row = conn.execute(
                    "SELECT * FROM agent_runs WHERE id = ?", (run_id,)
                ).fetchone()
                return self._row_to_dict(conn, row) if row else None
            finally:
                conn.close()

    def get_run_metadata_fresh(self, run_id: str) -> dict | None:
        """``get_run_metadata`` through the same dedicated-connection
        escape hatch ``get_run_fresh`` uses -- see that method's
        docstring for the pinned-snapshot rationale (task-15863). Used by
        ``ConsoleFleetWakeCoordinator._rows_for``'s re-read-on-stale-
        non-terminal path, which previously called ``get_run_fresh`` for
        a result it only ever inspects ``status``/``wake_delivered_at``
        on.

        Args:
            run_id: The run to read.

        Returns:
            The same metadata-only dict ``get_run_metadata`` returns (no
            ``steps`` key), or ``None`` if no run has that id.

        Raises:
            sqlite3.Error: Propagated unchanged from the read. The private
                connection is closed either way.
        """
        if self.is_memory_db:
            return self.get_run_metadata(run_id)
        with core_operation(self):
            conn = self._get_connection()
            try:
                row = conn.execute(
                    f"SELECT {self._METADATA_COLUMNS} FROM agent_runs WHERE id = ?",
                    (run_id,),
                ).fetchone()
                return self._metadata_row_to_dict(row) if row else None
            finally:
                conn.close()

    def get_run_resolved_target(self, run_id: str) -> dict | None:
        """Fetch the v21 resolved-target snapshot for ``run_id``.

        ADR-344 (TASK-32477, Task 8): the spawn resolver's frozen target --
        where this run ACTUALLY ran -- which a resume/continuation reuses
        instead of re-resolving the (possibly edited) preset live.

        Args:
            run_id: The run to fetch the snapshot for.

        Returns:
            ``{"provider", "model", "base_url", "params_json"}`` with the
            raw column values (``params_json`` kept as the raw JSON object
            string, exactly as stored), or ``None`` when the row does not
            exist or carries no snapshot (NULL ``resolved_provider`` --
            every legacy pre-v21 row), so callers fall back to live
            re-resolution.
        """
        with self.connection() as conn:
            row = conn.execute(
                "SELECT resolved_provider, resolved_model,"
                " resolved_base_url, resolved_params_json, fallback_targets_json, active_fallback_index"
                " FROM agent_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        if row[4] is not None:
            targets = json.loads(row[4])
            index = row[5]
            if not isinstance(index, int) or not 0 <= index < len(targets):
                raise ValueError("invalid frozen fallback index")
            return {
                key: targets[index][key]
                for key in ("provider", "model", "base_url", "params_json")
            }
        return {
            "provider": row[0],
            "model": row[1],
            "base_url": row[2],
            "params_json": row[3],
        }

    def get_run_fallback_state(self, run_id: str) -> dict | None:
        """Read original audit identity and selected immutable candidate."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT fallback_targets_json, active_fallback_index FROM agent_runs WHERE id=?",
                (run_id,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        targets = json.loads(row[0])
        if type(row[1]) is not int or not 0 <= row[1] < len(targets):
            raise ValueError("invalid frozen fallback index")
        return {
            "targets_json": row[0],
            "active_index": row[1],
            "active_target": targets[row[1]],
            "original_target": targets[0],
        }

    def set_run_active_fallback(self, run_id: str, index: int) -> None:
        """Persist selection before dispatch; failed persistence stops fallback."""
        self._require_execution_owner()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT fallback_targets_json, active_fallback_index FROM agent_runs WHERE id=?",
                (run_id,),
            ).fetchone()
            if row is None or not row[0]:
                raise ValueError("no frozen fallback targets")
            targets = json.loads(row[0])
            if type(index) is not int or not row[1] < index < len(targets):
                raise ValueError("invalid fallback target index")
            conn.execute(
                "UPDATE agent_runs SET active_fallback_index=?, updated_at=? WHERE id=?",
                (index, _now_iso(), run_id),
            )

    def latest_primary_run(self, conversation_id: str) -> dict | None:
        """Fetch the newest non-superseded PRIMARY run for a conversation.

        A single bounded query (``LIMIT 1``) so hot callers (the user-Stop
        path's run-anchor lookup) never materialize the whole run history;
        interleaved newer sub-agent runs cannot hide the newest primary
        because the kind filter is in the SQL.

        Args:
            conversation_id: The conversation whose runs to inspect.

        Returns:
            The newest matching run as a dict (``steps``/``budget``
            JSON-decoded), or ``None`` when the conversation has no
            non-superseded primary run.
        """
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent_runs WHERE conversation_id = ? "
                "AND agent_kind = 'primary' AND status != 'superseded' "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
            return self._row_to_dict(conn, row) if row else None

    def latest_primary_run_metadata(self, conversation_id: str) -> dict | None:
        """``latest_primary_run`` METADATA ONLY -- never touches the step log.

        task-18601 part A, AC#2: same query/ordering as
        :meth:`latest_primary_run`, but over ``_METADATA_COLUMNS`` (no
        ``steps``, no ``agent_run_steps`` query). Both of that method's
        real callers only ever read ``id``/``assistant_message_id``
        (``ConsoleAgentController.latest_primary_run_id`` and its
        assistant-message-anchor sibling in
        ``Chat/console_agent_bridge.py``) -- neither touches
        ``record["steps"]`` -- so they were switched to this.
        :meth:`latest_primary_run` keeps its full contract for any future
        caller that does need steps.

        Args:
            conversation_id: The conversation whose runs to inspect.

        Returns:
            The newest matching run as a dict with ``budget`` JSON-
            decoded and NO ``steps`` key, or ``None`` when the
            conversation has no non-superseded primary run.
        """
        with self.connection() as conn:
            row = conn.execute(
                f"SELECT {self._METADATA_COLUMNS} FROM agent_runs "
                "WHERE conversation_id = ? "
                "AND agent_kind = 'primary' AND status != 'superseded' "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        return self._metadata_row_to_dict(row) if row else None

    def get_report_event_tail(self, conversation_id: str, *, limit: int = 500) -> tuple[dict, ...]:
        """Read bounded step facts without hydrating task, result, or step bodies."""
        import time

        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("report agent event limit")
        with self.connection() as conn:
            previous_busy = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
            deadline = time.monotonic() + 5.0
            work = 0

            def stop_read():
                nonlocal work
                work += 1000
                return int(work >= 1_000_000 or time.monotonic() >= deadline)

            try:
                conn.set_progress_handler(stop_read, 1000)
                conn.execute("PRAGMA busy_timeout = 200")
                rows = conn.execute(
                    """WITH scoped_steps AS (
                         SELECT runs.rowid AS run_order, runs.id AS run_id,
                                runs.parent_run_id, runs.status AS run_status,
                                runs.agent_kind, runs.resolved_provider AS provider,
                                runs.resolved_model AS model, steps.seq AS step_index,
                                steps.created_at AS stored_at,
                                CASE WHEN length(CAST(steps.payload AS BLOB)) <= 65536
                                          AND json_valid(steps.payload)
                                     THEN steps.payload END AS bounded
                           FROM agent_run_steps AS steps
                           JOIN agent_runs AS runs ON runs.id = steps.run_id
                          WHERE runs.conversation_id = ?
                     )
                     SELECT run_id, parent_run_id, run_status, agent_kind, provider, model,
                            step_index,
                            CASE WHEN json_type(bounded, '$.owner_seq') = 'integer'
                                      AND json_extract(bounded, '$.owner_seq') >= 0
                                 THEN json_extract(bounded, '$.owner_seq')
                                 ELSE step_index END AS seq,
                            NULLIF(substr(json_extract(bounded, '$.created_at'), 1, 64), '') AS created_at,
                            stored_at,
                            COALESCE(substr(json_extract(bounded, '$.kind'), 1, 128), 'unavailable') AS event_kind,
                            substr(json_extract(bounded, '$.tool_name'), 1, 128) AS tool_name,
                            COALESCE(substr(json_extract(bounded, '$.status'), 1, 128), 'unavailable') AS status,
                            COALESCE(substr(json_extract(bounded, '$.tool_outcome'), 1, 128), 'unavailable') AS tool_outcome,
                            CASE WHEN json_extract(bounded, '$.kind') = 'model_error'
                                      AND json_extract(bounded, '$.sensitivity') = 'diagnostic'
                                 THEN NULLIF(substr(json_extract(bounded, '$.summary'), 1, 200), '')
                                 END AS diagnostic_error
                       FROM scoped_steps
                      ORDER BY run_order DESC, seq DESC, step_index DESC LIMIT ?""",
                    (conversation_id, limit),
                ).fetchall()
            finally:
                conn.set_progress_handler(None, 0)
                conn.execute(f"PRAGMA busy_timeout = {previous_busy}")
        return tuple(dict(row) for row in reversed(rows))

    def list_runs(
        self,
        conversation_id: str,
        include_superseded: bool = True,
        limit: int | None = None,
        agent_kind: str | None = None,
    ) -> list[dict]:
        """List a conversation's run records, newest first.

        Args:
            conversation_id: The conversation to list runs for.
            include_superseded: When ``False``, excludes runs whose
                status is ``"superseded"``.
            limit: When set, caps the result to the ``limit`` most recent
                runs (``ORDER BY created_at DESC, id DESC``). ``None``
                (the default) returns every matching run, preserving prior
                behavior.
            agent_kind: When set, restricts to that exact caller-owned kind
                IN THE QUERY -- e.g.
                ``search_run_log``'s ``scope="conversation"`` (task-1273
                review finding A) wants only the conversation's PRIMARY
                runs, and filtering here (rather than fetching everything
                and discarding client-side) is what lets ``limit`` bound
                the actual number of ROWS RETURNED to what the caller can
                use, instead of a limit over an unfiltered set that a
                subagent-heavy conversation could still starve. ``None``
                (the default) applies no kind filter, preserving prior
                behavior.

        Returns:
            The matching runs as dicts, newest first.
        """
        query = "SELECT * FROM agent_runs WHERE conversation_id = ?"
        params: list = [conversation_id]
        if not include_superseded:
            query += " AND status != 'superseded'"
        if agent_kind is not None:
            query += " AND agent_kind = ?"
            params.append(agent_kind)
        query += " ORDER BY created_at DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return self._rows_to_dicts(conn, rows)

    def list_change_review_run_anchors(self, conversation_id: str) -> list[dict]:
        """Read primary run anchors without loading unrelated history payloads.

        Args:
            conversation_id: Console conversation whose markers are projected.

        Returns:
            Non-superseded primary IDs and assistant anchors, oldest first.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, assistant_message_id FROM agent_runs
                WHERE conversation_id = ? AND agent_kind = 'primary'
                    AND status != 'superseded'
                ORDER BY created_at ASC, id ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def read_subagent_result_page(
        self,
        conversation_id: str,
        run_id: str,
        *,
        char_start: int = 0,
        max_chars: int = 2000,
    ) -> dict | None:
        """Read only one conversation-bound child's scalar result window.

        Args:
            conversation_id: Canonical conversation owning this child.
            run_id: Exact subagent run to inspect.
            char_start: Unicode code-point offset into its result.
            max_chars: Window size, at most 2000 code points.

        Returns:
            Bounded inert result and continuation facts, or None for another scope.

        Raises:
            ValueError: Invalid identifiers or window coordinates.
        """
        from tldw_chatbook.Canvas.limits import validate_opaque_identifier

        validate_opaque_identifier(conversation_id)
        validate_opaque_identifier(run_id)
        if (
            type(char_start) is not int
            or not 0 <= char_start <= 100000000
            or type(max_chars) is not int
            or not 1 <= max_chars <= 2000
        ):
            raise ValueError("Invalid worker result window.")
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, status, updated_at, typeof(result) = 'text' AS available, "
                "CASE WHEN typeof(result) = 'text' THEN length(result) END AS total_chars, "
                "CASE WHEN typeof(result) = 'text' THEN substr(result, ?, ?) END AS text "
                "FROM agent_runs WHERE id = ? AND conversation_id = ? AND agent_kind = 'subagent'",
                (char_start + 1, max_chars, run_id, conversation_id),
            ).fetchone()
        if row is None:
            return None
        text = row["text"] if row["available"] else ""
        following = char_start + len(text)
        has_more = bool(row["available"] and following < row["total_chars"])
        return {
            "run_id": row["id"],
            "status": str(row["status"])[:64],
            "updated_at": str(row["updated_at"])[:64],
            "available": bool(row["available"]),
            "text": text,
            "char_start": char_start,
            "total_chars": row["total_chars"],
            "next_offset": following if has_more else None,
            "has_more": has_more,
        }

    def list_subagent_run_headers(
        self,
        conversation_id: str,
        *,
        before: tuple[str, str] | None = None,
        limit: int = 51,
    ) -> list[dict]:
        """Read a bounded newest-first page without loading run payloads.

        Includes superseded children for history inspection. The cursor is
        the preceding page's last (created_at, id) pair; concurrent inserts
        cannot shift later pages. See ADR-132.

        Raises:
            ValueError: Limit is outside 1..101 or the cursor is malformed.
        """
        if type(limit) is not int or not 1 <= limit <= 101:
            raise ValueError("history page limit must be an integer in 1..101")
        if before is not None and (
            not isinstance(before, tuple)
            or len(before) != 2
            or not all(isinstance(value, str) and value for value in before)
        ):
            raise ValueError("history cursor must contain a timestamp and run ID")
        query = (
            "SELECT id, CASE WHEN length(task) > 200 THEN substr(task, 1, 199) || '…' "
            "ELSE task END AS task, status, created_at, updated_at, budget_tokens, "
            "resumed_from_run_id FROM agent_runs "
            "WHERE conversation_id = ? AND agent_kind = 'subagent'"
        )
        params: list = [conversation_id]
        if before is not None:
            query += " AND (created_at, id) < (?, ?)"
            params.extend(before)
        query += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(limit)
        with self.connection() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]

    def count_runs(
        self,
        conversation_id: str,
        include_superseded: bool = True,
        agent_kind: str | None = None,
    ) -> int:
        """Count a conversation's run records, without materializing rows.

        task-1273 review finding A: a caller that only needs to know HOW
        MANY runs exist beyond a windowed ``list_runs(..., limit=N)`` call
        (to report an exact "N more exist" count) must not fetch every row
        just to take its length -- that is exactly the unbounded query the
        finding flagged. ``COUNT(*)`` returns a single row regardless of
        how many runs match, so pairing this with a ``limit``-bounded
        ``list_runs`` call keeps BOTH queries' returned size independent of
        the conversation's total run count.

        Args:
            conversation_id: The conversation to count runs for.
            include_superseded: When ``False``, excludes runs whose status
                is ``"superseded"`` -- mirrors ``list_runs``' own filter.
            agent_kind: When set, restricts the count to that exact
                caller-owned kind -- mirrors ``list_runs``'
                own filter. ``None`` (the default) counts every kind.

        Returns:
            The number of matching runs.
        """
        query = "SELECT COUNT(*) AS n FROM agent_runs WHERE conversation_id = ?"
        params: list = [conversation_id]
        if not include_superseded:
            query += " AND status != 'superseded'"
        if agent_kind is not None:
            query += " AND agent_kind = ?"
            params.append(agent_kind)
        with self.connection() as conn:
            row = conn.execute(query, params).fetchone()
        return int(row["n"])

    def list_running_run_ids(self) -> set[str]:
        """Every run id NOT in a terminal status, across ALL conversations.

        TASK-28238 phase 2 T7 final fix wave, I3 round 2. Process-wide,
        crash-safe liveness truth for callers (e.g.
        `AgentService._sweep_stale_agent_worktrees`) that must never treat
        a genuinely still-running run as safe to garbage-collect around --
        unlike any in-memory, coordinator-scoped source (a `FleetCoordinator`
        snapshot, or a single `AgentService` instance's own bookkeeping),
        this also protects a DIFFERENT conversation's live children sharing
        the same workspace root, which those sources cannot see at all.
        Mirrors `reconcile_orphaned_runs`'s own
        ``SELECT id FROM agent_runs WHERE status = ...`` shape, generalized
        to the full terminal set instead of hardcoding ``'running'``.

        Returns:
            The set of non-terminal run ids (empty when none are running).
        """
        placeholders = ",".join("?" for _ in TERMINAL_RUN_STATUSES)
        query = f"SELECT id FROM agent_runs WHERE status NOT IN ({placeholders})"
        with self.connection() as conn:
            rows = conn.execute(query, tuple(TERMINAL_RUN_STATUSES)).fetchall()
        return {row["id"] for row in rows}

    def local_command_resume_records(self, conversation_id: str) -> list[dict]:
        """Return bounded structural projections for local-command markers.

        SQL admits only the exact kind, exact two-step card shape, bounded
        metadata, and bounded JSON ``args`` objects. It never selects the
        full step payload or tool-result ``result``. The strict display
        parser remains the canonical validator for every field inside those
        bounded objects.
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                WITH eligible_local_commands AS MATERIALIZED (
                    SELECT
                        ar.rowid AS run_rowid,
                        ar.id,
                        ar.status,
                        ar.assistant_message_id,
                        ar.created_at,
                        call_step.rowid AS call_step_rowid,
                        result_step.rowid AS result_step_rowid
                    FROM agent_runs AS ar
                    JOIN agent_run_steps AS call_step
                      ON call_step.run_id = ar.id AND call_step.seq = 0
                    JOIN agent_run_steps AS result_step
                      ON result_step.run_id = ar.id AND result_step.seq = 1
                    WHERE ar.conversation_id = ?
                      AND ar.agent_kind = 'local_command'
                      AND ar.status != 'superseded'
                      AND typeof(ar.id) = 'text'
                      AND length(CAST(ar.id AS BLOB)) BETWEEN 1 AND 128
                      AND (
                          ar.assistant_message_id IS NULL
                          OR (
                              typeof(ar.assistant_message_id) = 'text'
                              AND length(CAST(
                                  ar.assistant_message_id AS BLOB
                              )) BETWEEN 1 AND 128
                          )
                      )
                      AND typeof(ar.status) = 'text'
                      AND length(CAST(ar.status AS BLOB))
                          BETWEEN 1 AND ?
                      AND typeof(ar.created_at) = 'text'
                      AND length(CAST(ar.created_at AS BLOB))
                          BETWEEN 1 AND ?
                      AND typeof(ar.steps) = 'text'
                      AND length(CAST(ar.steps AS BLOB))
                          BETWEEN 2 AND ?
                      AND typeof(call_step.payload) = 'text'
                      AND length(CAST(call_step.payload AS BLOB))
                          BETWEEN 2 AND ?
                      AND typeof(result_step.payload) = 'text'
                      AND length(CAST(result_step.payload AS BLOB))
                          BETWEEN 2 AND ?
                      AND (
                          SELECT COUNT(*) FROM agent_run_steps AS all_steps
                          WHERE all_steps.run_id = ar.id
                      ) = 2
                ), projected AS (
                    SELECT
                        CAST(eligible.id AS BLOB) AS id,
                        CAST(eligible.status AS BLOB) AS status,
                        CAST(eligible.assistant_message_id AS BLOB)
                            AS assistant_message_id,
                        eligible.created_at,
                        CAST(json_extract(
                            call_step.payload, '$.args'
                        ) AS BLOB) AS call_args_json,
                        CAST(json_extract(
                            result_step.payload, '$.args'
                        ) AS BLOB) AS result_args_json,
                        CAST(json_extract(
                            result_step.payload, '$.status'
                        ) AS BLOB) AS result_status
                    FROM eligible_local_commands AS eligible
                    JOIN agent_runs AS ar ON ar.rowid = eligible.run_rowid
                    JOIN agent_run_steps AS call_step
                      ON call_step.rowid = eligible.call_step_rowid
                    JOIN agent_run_steps AS result_step
                      ON result_step.rowid = eligible.result_step_rowid
                    WHERE json_valid(call_step.payload) = 1
                      AND json_valid(result_step.payload) = 1
                      AND CASE WHEN json_valid(ar.steps) = 1
                               THEN json_type(ar.steps) END = 'array'
                      AND CASE WHEN json_valid(ar.steps) = 1
                               THEN json_array_length(ar.steps) END = 0
                      AND json_type(call_step.payload, '$') = 'object'
                      AND json_type(call_step.payload, '$.index') = 'integer'
                      AND json_extract(call_step.payload, '$.index') = 0
                      AND json_type(call_step.payload, '$.kind') = 'text'
                      AND json_extract(call_step.payload, '$.kind') = 'tool_call'
                      AND json_type(call_step.payload, '$.tool_name') = 'text'
                      AND json_extract(call_step.payload, '$.tool_name') = 'raw_cli'
                      AND json_type(call_step.payload, '$.args') = 'object'
                      AND length(CAST(json_extract(
                          call_step.payload, '$.args'
                      ) AS BLOB)) BETWEEN 2 AND ?
                      AND json_type(result_step.payload, '$') = 'object'
                      AND json_type(result_step.payload, '$.index') = 'integer'
                      AND json_extract(result_step.payload, '$.index') = 1
                      AND json_type(result_step.payload, '$.kind') = 'text'
                      AND json_extract(result_step.payload, '$.kind') = 'tool_result'
                      AND json_type(result_step.payload, '$.tool_name') = 'text'
                      AND json_extract(result_step.payload, '$.tool_name') = 'raw_cli'
                      AND json_type(result_step.payload, '$.args') = 'object'
                      AND length(CAST(json_extract(
                          result_step.payload, '$.args'
                      ) AS BLOB)) BETWEEN 2 AND ?
                      AND json_type(result_step.payload, '$.status') = 'text'
                      AND length(CAST(json_extract(
                          result_step.payload, '$.status'
                      ) AS BLOB)) BETWEEN 1 AND 16
                )
                SELECT
                    id,
                    status,
                    assistant_message_id,
                    call_args_json,
                    result_args_json,
                    result_status
                FROM projected
                ORDER BY created_at ASC, id ASC
                """,
                (
                    conversation_id,
                    _LOCAL_COMMAND_STATUS_BYTES,
                    _LOCAL_COMMAND_CREATED_AT_BYTES,
                    _LOCAL_COMMAND_STEPS_JSON_BYTES,
                    _LOCAL_COMMAND_CALL_PAYLOAD_BYTES,
                    _LOCAL_COMMAND_RESULT_PAYLOAD_BYTES,
                    _LOCAL_COMMAND_CALL_ARGS_JSON_BYTES,
                    _LOCAL_COMMAND_RESULT_ARGS_JSON_BYTES,
                ),
            ).fetchall()

        records: list[dict] = []
        for row in rows:
            try:
                encoded_fields = (
                    row["id"],
                    row["status"],
                    row["call_args_json"],
                    row["result_args_json"],
                    row["result_status"],
                )
                if any(type(value) is not bytes for value in encoded_fields):
                    continue
                (
                    run_id,
                    status,
                    call_args_json,
                    result_args_json,
                    result_status,
                ) = (value.decode("utf-8") for value in encoded_fields)
                encoded_anchor = row["assistant_message_id"]
                if encoded_anchor is None:
                    anchor = None
                elif type(encoded_anchor) is bytes:
                    anchor = encoded_anchor.decode("utf-8")
                else:
                    continue
                if (
                    not run_id.strip()
                    or len(run_id.encode("utf-8")) > 128
                    or (
                        anchor is not None
                        and (not anchor.strip() or len(anchor.encode("utf-8")) > 128)
                    )
                ):
                    continue
                call_args = json.loads(call_args_json)
                result_args = json.loads(result_args_json)
                if type(call_args) is not dict or type(result_args) is not dict:
                    continue
            except (TypeError, ValueError, UnicodeError, json.JSONDecodeError):
                continue
            records.append(
                {
                    "id": run_id,
                    "agent_kind": "local_command",
                    "status": status,
                    "assistant_message_id": anchor,
                    "steps": [
                        {
                            "index": 0,
                            "kind": "tool_call",
                            "tool_name": "raw_cli",
                            "args": call_args,
                        },
                        {
                            "index": 1,
                            "kind": "tool_result",
                            "tool_name": "raw_cli",
                            "status": result_status,
                            "args": result_args,
                        },
                    ],
                }
            )
        return records

    def undelivered_wake_runs(self, conversation_id: str) -> list[dict]:
        """Sub-agent SURVIVOR runs whose result no wake has delivered yet.

        PR3a-2 Task 5 (auto-wake). The durable definition of "owed to the
        supervisor", composed entirely from run rows so it survives screen
        teardown and app restart:

        - a sub-agent run of ``conversation_id`` in a real terminal state
          (``done``/``error``/``cancelled`` -- never ``superseded``: a
          superseded row is retracted work, delivering it would announce a
          result a retry already replaced);
        - whose ``wake_delivered_at`` ledger column is still NULL;
        - with no durable automatic-attempt claim (including an uncertain
          attempt retained for review); releasing a proven pre-start claim
          makes the result eligible again;
        - whose parent run is itself terminal AND terminal-stamped no later
          than the child (``child.updated_at >= parent.updated_at``): a
          child that settled BEFORE its parent's turn ended was collected
          in-turn by ``wait_agents``/the end-of-turn net and is the turn's
          own news, never a wake's. A survivor by construction settles
          after its parent's terminal write. The comparison is on ISO-8601
          UTC strings of one fixed format (``_now_iso``), where
          lexicographic order IS chronological order. ``>=`` (not ``>``)
          so a restart-reconcile sweep that stamps an orphaned child and
          its parent in the same pass still reports the child.

        Rows come back oldest-settled first, so a coalesced wake notice
        reads in the order the children actually finished.

        Args:
            conversation_id: The bridge's durable conversation id.

        Returns:
            Matching run records (``steps``/``budget`` JSON-decoded),
            oldest ``updated_at`` first.
        """
        from .mobile_import_authority import run_allowed

        with self.connection() as conn:
            rows = conn.execute(
                "SELECT child.* FROM agent_runs AS child "
                "JOIN agent_runs AS parent ON parent.id = child.parent_run_id "
                "WHERE child.conversation_id = ? "
                "AND child.agent_kind = 'subagent' "
                "AND child.wake_delivered_at IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM automatic_wake_claims AS claim WHERE claim.run_id=child.id) "
                "AND child.status IN ('done', 'error', 'cancelled') "
                "AND NOT EXISTS (SELECT 1 FROM workflow_task_attempts w WHERE w.run_id=child.id) "
                f"AND parent.status IN ({', '.join('?' for _ in TERMINAL_RUN_STATUSES)}) "
                "AND child.updated_at >= parent.updated_at "
                "ORDER BY child.updated_at ASC, child.id ASC",
                (conversation_id, *sorted(TERMINAL_RUN_STATUSES)),
            ).fetchall()
            return self._rows_to_dicts(
                conn, [row for row in rows if run_allowed(conn, row["id"])]
            )

    def pending_wake_conversation_ids(self) -> tuple[str, ...]:
        """Discover saved survivor results, including claims awaiting review.

        Attention badges are a view projection and never the discovery index.
        This projection reads identity only; result bodies are loaded per session.
        """
        from .mobile_import_authority import run_allowed

        with self.connection() as conn:
            rows = conn.execute(
                "SELECT child.id, child.conversation_id FROM agent_runs AS child "
                "JOIN agent_runs AS parent ON parent.id=child.parent_run_id "
                "WHERE child.wake_delivered_at IS NULL AND child.agent_kind!='primary' "
                "AND child.status IN ('done','error','cancelled') "
                "AND NOT EXISTS (SELECT 1 FROM workflow_task_attempts w WHERE w.run_id=child.id) "
                f"AND parent.status IN ({', '.join('?' for _ in TERMINAL_RUN_STATUSES)}) "
                "AND child.updated_at>=parent.updated_at ORDER BY child.conversation_id",
                tuple(sorted(TERMINAL_RUN_STATUSES)),
            ).fetchall()
            return tuple(
                sorted(
                    {
                        str(row["conversation_id"])
                        for row in rows
                        if run_allowed(conn, row["id"])
                    }
                )
            )

    def pending_wake_results(self, conversation_id: str) -> list[dict]:
        """Read pending survivor identity and status without loading run bodies."""
        from .mobile_import_authority import run_allowed

        with self.connection() as conn:
            rows = conn.execute(
                "SELECT child.id, child.status, child.work_chain_id FROM agent_runs AS child "
                "JOIN agent_runs AS parent ON parent.id=child.parent_run_id "
                "WHERE child.conversation_id=? AND child.wake_delivered_at IS NULL "
                "AND child.agent_kind!='primary' AND child.status IN ('done','error','cancelled') "
                "AND NOT EXISTS (SELECT 1 FROM workflow_task_attempts w WHERE w.run_id=child.id) "
                f"AND parent.status IN ({', '.join('?' for _ in TERMINAL_RUN_STATUSES)}) "
                "AND child.updated_at>=parent.updated_at ORDER BY child.updated_at, child.id",
                (conversation_id, *sorted(TERMINAL_RUN_STATUSES)),
            ).fetchall()
            return [dict(row) for row in rows if run_allowed(conn, row["id"])]

    def mark_wake_delivered(self, run_ids: Sequence[str]) -> int:
        """Stamp runs as wake-delivered; already-stamped rows are left alone.

        PR3a-2 Task 5. Called by the wake coordinator ONLY after the wake
        turn was actually accepted (never at compose/schedule time -- a
        refused wake must leave every run undelivered so the retry still
        finds it). First-writer-wins per row (``wake_delivered_at IS
        NULL`` in the WHERE), so a duplicate stamp -- e.g. the immediate
        path and a mount claim racing -- can never move an existing
        delivery timestamp. ``updated_at`` is deliberately NOT bumped:
        that column records the run's own lifecycle (terminal time), which
        :meth:`undelivered_wake_runs`' survivor comparison depends on.

        Args:
            run_ids: The run ids the accepted wake actually carried.

        Returns:
            How many rows were newly stamped.
        """
        from .mobile_import_authority import run_allowed

        self._require_execution_owner()
        ids = [str(run_id) for run_id in run_ids if run_id]
        if not ids:
            return 0
        with self.transaction() as conn:
            ids = [identity for identity in ids if run_allowed(conn, identity)]
            if not ids:
                return 0
            placeholders = ", ".join("?" for _ in ids)
            cursor = conn.execute(
                "UPDATE agent_runs SET wake_delivered_at = ? "
                f"WHERE id IN ({placeholders}) AND wake_delivered_at IS NULL",
                (_now_iso(), *ids),
            )
        return int(cursor.rowcount or 0)

    def count_subagent_runs(self, conversation_id: str) -> int:
        """Count a conversation's sub-agent runs (all statuses, historical).

        Args:
            conversation_id: The conversation to count sub-agent runs for.

        Returns:
            The number of runs with ``agent_kind == "subagent"`` for that
            conversation, regardless of status.
        """
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM agent_runs "
                "WHERE conversation_id = ? AND agent_kind = 'subagent'",
                (conversation_id,),
            ).fetchone()
        return int(row["n"])

    def count_subagents_by_conversation(
        self,
        conversation_ids: list[str],
    ) -> dict[str, int]:
        """Count sub-agent runs for many conversations in a single query.

        Plan-B Task 7 Finding A: the Console conversation browser's
        ``[N Sub-Agents]`` badge previously called ``count_subagent_runs``
        once per visible conversation row (opening a fresh sqlite
        connection each time) on every 0.2s rail poll tick -- up to ~75
        connections/queries per tick. This batches all of them into one
        parameterized ``GROUP BY`` query.

        Args:
            conversation_ids: The conversations to count sub-agent runs
                for. Duplicates and blank entries are ignored.

        Returns:
            Mapping of ``conversation_id -> count`` for conversations that
            have at least one sub-agent run. A conversation with zero
            sub-agent runs is simply absent from the mapping (not present
            with a ``0`` value) -- callers should treat a missing key as
            zero, matching plain ``GROUP BY`` semantics.
        """
        ids = [cid for cid in dict.fromkeys(conversation_ids) if cid]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT conversation_id, COUNT(*) AS n FROM agent_runs "
                f"WHERE agent_kind = 'subagent' AND conversation_id IN ({placeholders}) "
                "GROUP BY conversation_id",
                ids,
            ).fetchall()
        return {row["conversation_id"]: int(row["n"]) for row in rows}

    def supersede_run_tree(self, run_id: str) -> int:
        """Mark an exact primary and terminal direct sub-agents superseded.

        PR3a-1 Task 2 lets a sub-agent outlive its turn, so a still-
        ``running`` child is not a dead attempt -- it is a live cross-turn
        survivor a retry/regenerate/variant call must not disturb. Flipping
        a row straight to ``superseded`` (itself a member of
        ``TERMINAL_RUN_STATUSES``) would not stop its live worker thread;
        it would only make ``set_status``'s first-writer-wins guard
        silently drop that run's real terminal write when it finishes for
        real, losing its result. So this only ever touches rows already in
        a terminal status -- a live row is skipped entirely and settles
        normally through its own later ``set_status`` call.

        This guard applies to the run identified by ``run_id`` itself, not
        just its children: a first draft assumed ``run_turn``'s own
        "the primary's record is always persisted before this returns"
        guarantee made the *target* primary always terminal by the time
        this runs. That guarantee is real but narrower than it looks -- it
        only covers ``run_turn``'s OWN coroutine returning, not a
        *different, earlier* run whose coroutine already returned to the
        UI (e.g. via Stop) while its ``asyncio.to_thread`` worker survives
        Task cancellation and keeps running. ``supersede_run_id`` is
        resolved as the newest non-superseded primary for the whole
        conversation, not necessarily the run tied to the message being
        retried, so retrying an older failed message can reach a
        different, still-live, stopped-but-not-dead primary. Guarding the
        primary's own row the same way the child guard does closes that
        hole without adding a second code path.

        Args:
            run_id: The exact primary whose tree (itself + exact sub-agent
                rows with ``parent_run_id == run_id``) should be marked superseded.
                Used by retry/regenerate to retire a prior attempt while
                keeping it for drill-in history.

        Returns:
            The number of rows updated -- the run itself plus any direct
            sub-agent children, restricted to whichever of those were
            already terminal. A live row (primary or child) is not
            counted -- it stays parented and running, untouched.
        """
        self._require_execution_owner()
        placeholders = ",".join("?" for _ in TERMINAL_RUN_STATUSES)
        with self.transaction() as conn:
            cursor = conn.execute(
                "UPDATE agent_runs SET status = 'superseded', "
                "updated_at = ? WHERE ("
                "(id = ? AND agent_kind = 'primary') OR "
                "(parent_run_id = ? AND agent_kind = 'subagent' AND EXISTS ("
                "SELECT 1 FROM agent_runs AS parent "
                "WHERE parent.id = ? AND parent.agent_kind = 'primary'"
                "))"
                ") "
                f"AND status IN ({placeholders})",
                (
                    _now_iso(),
                    run_id,
                    run_id,
                    run_id,
                    *sorted(TERMINAL_RUN_STATUSES),
                ),
            )
            return cursor.rowcount


# Additive goal DDL stays with the existing storage owner: no startup import.
_GOAL_RUNS_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS goal_runs (
    id TEXT PRIMARY KEY,
    launch_id TEXT NOT NULL UNIQUE,
    payload_hash TEXT NOT NULL,
    request_json TEXT NOT NULL CHECK (length(CAST(request_json AS BLOB)) <= 131072),
    conversation_id TEXT NOT NULL UNIQUE,
    chain_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_chains(id),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
    status TEXT NOT NULL DEFAULT 'starting',
    pause_reason TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS goal_waits (
    goal_id TEXT PRIMARY KEY REFERENCES goal_runs(id),
    retry_at REAL NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS goal_iterations (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goal_runs(id),
    ordinal INTEGER NOT NULL CHECK (ordinal > 0),
    launch_id TEXT NOT NULL UNIQUE,
    attempt_id TEXT NOT NULL UNIQUE REFERENCES automatic_wake_attempts(id),
    run_id TEXT REFERENCES agent_runs(id),
    status TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision > 0),
    check_results_json TEXT NOT NULL DEFAULT '[]' CHECK (length(CAST(check_results_json AS BLOB)) <= 131072),
    evidence_refs_json TEXT NOT NULL DEFAULT '[]' CHECK (length(CAST(evidence_refs_json AS BLOB)) <= 8192),
    UNIQUE(goal_id, ordinal)
);
CREATE TABLE IF NOT EXISTS goal_reports (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goal_runs(id),
    iteration_id TEXT UNIQUE REFERENCES goal_iterations(id),
    payload_json TEXT NOT NULL CHECK (length(CAST(payload_json AS BLOB)) <= 65536)
);
CREATE TABLE IF NOT EXISTS goal_checkpoints (
    attempt_id TEXT PRIMARY KEY REFERENCES automatic_wake_attempts(id),
    goal_id TEXT NOT NULL REFERENCES goal_runs(id),
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) <= 131072)
);
CREATE TABLE IF NOT EXISTS goal_evidence (
    id TEXT PRIMARY KEY,
    goal_id TEXT NOT NULL REFERENCES goal_runs(id),
    attempt_id TEXT NOT NULL REFERENCES automatic_wake_attempts(id),
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) <= 131072)
);
CREATE TABLE IF NOT EXISTS goal_payload_reservations (
    attempt_id TEXT PRIMARY KEY REFERENCES automatic_wake_attempts(id),
    goal_id TEXT NOT NULL REFERENCES goal_runs(id),
    bytes INTEGER NOT NULL CHECK(bytes >= 0)
);
DROP TRIGGER IF EXISTS goal_launch_immutable;
CREATE TRIGGER goal_launch_immutable
BEFORE UPDATE OF launch_id, payload_hash, request_json, conversation_id, chain_id ON goal_runs
WHEN OLD.launch_id IS NOT NEW.launch_id OR OLD.payload_hash IS NOT NEW.payload_hash
 OR (OLD.request_json IS NOT NEW.request_json AND NOT (NEW.request_json='' AND NEW.status='removed'
     AND OLD.status IN ('completed','paused','awaiting_result_review','stopped')
     AND NOT EXISTS (SELECT 1 FROM goal_iterations i JOIN automatic_wake_attempts a ON a.id=i.attempt_id
         WHERE i.goal_id=OLD.id AND a.state IN ('prepared','accepted','review_required'))))
 OR OLD.conversation_id IS NOT NEW.conversation_id OR OLD.chain_id IS NOT NEW.chain_id
BEGIN SELECT RAISE(ABORT, 'goal launch is immutable'); END;

COMMIT;
"""


# Definition-time originals for the finite stock run-log availability read.
_RUN_LOG_PROBE_AGENT_BASES = AgentRunsDB.__bases__
_RUN_LOG_PROBE_INHERITED = (
    "_init_store_kernel",
    "_get_connection",
    "_held_connection",
    "connection",
    "transaction",
    "close",
    "_transaction_immediate_default",
)
_AGENT_RUNS_FACTORY_SLOTS = (
    (globals(), "AgentRunsDB", AgentRunsDB),
    (globals(), "BaseDB", BaseDB),
    (globals(), "SQLiteStoreKernel", SQLiteStoreKernel),
    (globals(), "_store_kernel", _store_kernel),
    (globals(), "_RUN_LOG_PROBE_AGENT_BASES", _RUN_LOG_PROBE_AGENT_BASES),
    (globals(), "_RUN_LOG_PROBE_INHERITED", _RUN_LOG_PROBE_INHERITED),
    (globals(), "__file__", __file__),
    (globals(), "__spec__", __spec__),
    (__spec__, "origin", getattr(__spec__, "origin", None)),
    (sys.modules, __name__, sys.modules[__name__]),
    (sys.modules, _store_kernel.__name__, _store_kernel),
    (vars(_store_kernel), "__name__", _store_kernel.__name__),
    (vars(_store_kernel), "__file__", _store_kernel.__file__),
    (vars(_store_kernel), "__spec__", _store_kernel.__spec__),
    (_store_kernel.__spec__, "origin", getattr(_store_kernel.__spec__, "origin", None)),
    (vars(_store_kernel), "SQLiteStoreKernel", SQLiteStoreKernel),
    (BaseDB, "_get_connection", vars(BaseDB)["_get_connection"]),
    (
        BaseDB._get_connection.__globals__,
        "connect_private_sqlite",
        BaseDB._get_connection.__globals__["connect_private_sqlite"],
    ),
    *(
        (AgentRunsDB, name, inspect.getattr_static(AgentRunsDB, name))
        for name in (
            "__init__",
            "_open_connection",
            "_configure_connection",
            "_kernel_sqlite_owner",
            "__getattribute__",
            "__dict__",
            *_RUN_LOG_PROBE_INHERITED,
        )
    ),
    *(
        (SQLiteStoreKernel, name, vars(SQLiteStoreKernel)[name])
        for name in (*_RUN_LOG_PROBE_INHERITED, "is_memory_db")
    ),
    *(
        (vars(_store_kernel), name, vars(_store_kernel)[name])
        for name in (
            "core_access",
            "core_cached_connection",
            "register_core_connection",
            "core_closing",
        )
    ),
)
_RUN_LOG_PROBE_SLOTS = (
    *_AGENT_RUNS_FACTORY_SLOTS,
    *(
        (AgentRunsDB, name, inspect.getattr_static(AgentRunsDB, name))
        for name in (
            "get_run_metadata",
            "latest_primary_run_metadata",
            "_metadata_row_to_dict",
        )
    ),
)
_RUN_LOG_PROBE_SOURCE = (
    globals(),
    __file__,
    __spec__,
    getattr(__spec__, "origin", None),
    _RUN_LOG_PROBE_SLOTS,
    tuple(
        (
            function,
            function.__code__,
            function.__globals__,
            function.__defaults__,
            function.__kwdefaults__,
            tuple((function.__kwdefaults__ or {}).items()),
            function.__closure__,
            tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
            vars(function).get("__wrapped__"),
        )
        for _owner, _name, descriptor in _RUN_LOG_PROBE_SLOTS
        if callable(descriptor) or isinstance(descriptor, (staticmethod, classmethod))
        for outer in (
            descriptor.__func__
            if isinstance(descriptor, (staticmethod, classmethod))
            else descriptor,
        )
        if hasattr(outer, "__code__")
        for function in (
            outer,
            *((outer.__wrapped__,) if hasattr(outer, "__wrapped__") else ()),
            *(
                (outer.__wrapped__.__wrapped__,)
                if hasattr(outer, "__wrapped__")
                and hasattr(outer.__wrapped__, "__wrapped__")
                else ()
            ),
        )
    ),
)
_CHANGE_REVIEW_FACTORY_SOURCES = tuple(
    ((function, code, defaults, kwdefaults, items), defining, closure, cells, wrapped)
    for function, code, defining, defaults, kwdefaults, items, closure, cells, wrapped
    in _RUN_LOG_PROBE_SOURCE[5]
)


# Exact current badge callbacks; custom callbacks retain their original path.
from inspect import getattr_static as _badge_count_getattr_static

_CONVERSATION_SUBAGENT_COUNT_CALLBACK = (
    AgentRunsDB,
    "count_subagents_by_conversation",
    AgentRunsDB.count_subagents_by_conversation,
    AgentRunsDB.count_subagents_by_conversation.__code__,
    AgentRunsDB.count_subagents_by_conversation.__globals__,
    AgentRunsDB.__getattribute__,
    _badge_count_getattr_static(AgentRunsDB, "__dict__"),
)
del _badge_count_getattr_static


# Bind the preceding public reader in its defining module before bridge use.
_CHANGE_REVIEW_LIST_RUNS_SOURCE = (
    AgentRunsDB.list_runs, AgentRunsDB.list_runs.__code__,
    AgentRunsDB.list_runs.__defaults__,
)


# Direct defining callbacks for finite marker presentation.
_CHANGE_REVIEW_READ_SOURCES = tuple(
    (
        name,
        inspect.getattr_static(AgentRunsDB, name),
        tuple(
            (
                function,
                function.__code__,
                function.__defaults__,
                function.__kwdefaults__,
                tuple((function.__kwdefaults__ or {}).items()),
            )
            for function in (
                outer,
                *((outer.__wrapped__,) if hasattr(outer, "__wrapped__") else ()),
                *(
                    (outer.__wrapped__.__wrapped__,)
                    if hasattr(outer, "__wrapped__")
                    and hasattr(outer.__wrapped__, "__wrapped__")
                    else ()
                ),
            )
        ),
    )
    for name in (
        "list_runs",
        "list_change_review_run_anchors",
        "change_snapshots_for_conversation",
        "_open_connection",
        "_configure_connection",
        "connection",
        "_held_connection",
        "_get_connection",
        "close",
    )
    for outer in (inspect.getattr_static(AgentRunsDB, name),)
)


@contextmanager
def _schema_upgrade_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    previous_sync = int(conn.execute("PRAGMA synchronous").fetchone()[0])
    conn.execute("PRAGMA synchronous=FULL")
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.execute(f"PRAGMA synchronous={previous_sync}")


def _upgrade_workflow_schema(conn: sqlite3.Connection) -> None:
    installed = {
        row[0] for row in conn.execute(
            "SELECT version FROM schema_version WHERE version BETWEEN 26 AND 31"
        )
    }
    if len(installed) == 6:
        return

    from . import recovery_workflow_schema as schema

    for version, migration in (
        (26, None),
        (27, schema.WORKFLOW_ADMISSION_MIGRATION),
        (28, schema.WORKFLOW_CHECKPOINT_MIGRATION),
        (29, schema.WORKFLOW_WINDOW_MIGRATION),
        (30, schema.WORKFLOW_REPAIR_INPUT_MIGRATION),
        (31, schema.WORKFLOW_RECOVERY_REVIEW_MIGRATION),
    ):
        if version in installed:
            continue
        with _schema_upgrade_transaction(conn):
            if conn.execute(
                "SELECT 1 FROM schema_version WHERE version=?", (version,)
            ).fetchone():
                continue
            if migration is None:
                from .sql_validation import split_migration_statements

                migration = split_migration_statements(
                    _WORKFLOW_RUNS_SCHEMA, error_type=sqlite3.DatabaseError
                )
                migration.append("INSERT INTO schema_version(version) VALUES (26)")
            for statement in migration:
                conn.execute(statement)


def _upgrade_mobile_schema(conn: sqlite3.Connection) -> None:
    # Native workflow versions 26–31 retain their installed meanings (ADR-356).
    installed = {
        row[0] for row in conn.execute(
            "SELECT version FROM schema_version WHERE version BETWEEN 32 AND 33"
        )
    }
    for version in (32, 33):
        if version in installed:
            continue
        with _schema_upgrade_transaction(conn):
            if conn.execute(
                "SELECT 1 FROM schema_version WHERE version=?", (version,)
            ).fetchone():
                continue
            if version == 32:
                from .console_command_receipts import COMMAND_RECEIPT_MIGRATION as migration
            else:
                from .mobile_import_authority import AGENT_RUNS_MIGRATION as migration
            for statement in migration:
                conn.execute(statement)


# ADR-285 passive workflow persistence; no runtime imports at ordinary DB open.
_WORKFLOW_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_runs (
    id TEXT PRIMARY KEY,
    launch_id TEXT NOT NULL UNIQUE,
    payload_hash TEXT NOT NULL,
    request_json TEXT NOT NULL CHECK(length(CAST(request_json AS BLOB)) <= 131072),
    conversation_id TEXT NOT NULL,
    chain_id TEXT NOT NULL UNIQUE REFERENCES automatic_work_chains(id),
    control_revision INTEGER NOT NULL DEFAULT 1 CHECK(typeof(control_revision)='integer' AND control_revision>0),
    progress_cursor INTEGER NOT NULL DEFAULT 0 CHECK(typeof(progress_cursor)='integer' AND progress_cursor>=0),
    status TEXT NOT NULL DEFAULT 'awaiting_plan' CHECK(status IN ('awaiting_plan','awaiting_approval','running','paused','stopped','completed','closed','recovery_required','removed','awaiting_resume')),
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_workflow_conversation ON workflow_runs(conversation_id, created_at DESC, id);
CREATE TABLE IF NOT EXISTS workflow_plan_revisions (
    workflow_id TEXT NOT NULL REFERENCES workflow_runs(id),
    revision INTEGER NOT NULL CHECK(typeof(revision)='integer' AND revision>0),
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) <= 131072),
    PRIMARY KEY(workflow_id, revision)
);
CREATE TABLE IF NOT EXISTS workflow_phases (
    workflow_id TEXT NOT NULL,
    plan_revision INTEGER NOT NULL,
    phase_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 1 AND 6),
    PRIMARY KEY(workflow_id, plan_revision, phase_id),
    UNIQUE(workflow_id, plan_revision, ordinal),
    FOREIGN KEY(workflow_id, plan_revision) REFERENCES workflow_plan_revisions(workflow_id, revision)
);
CREATE TABLE IF NOT EXISTS workflow_tasks (
    workflow_id TEXT NOT NULL,
    plan_revision INTEGER NOT NULL,
    phase_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 1 AND 12),
    PRIMARY KEY(workflow_id, plan_revision, phase_id, task_id),
    UNIQUE(workflow_id, plan_revision, task_id),
    FOREIGN KEY(workflow_id, plan_revision, phase_id) REFERENCES workflow_phases(workflow_id, plan_revision, phase_id)
);
CREATE TABLE IF NOT EXISTS workflow_phase_attempts (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    plan_revision INTEGER NOT NULL,
    phase_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(typeof(ordinal)='integer' AND ordinal>0),
    native_attempt_id TEXT UNIQUE REFERENCES automatic_wake_attempts(id),
    status TEXT NOT NULL CHECK(status IN ('prepared','accepted','completed','failed','uncertain','closed')),
    retirement TEXT NOT NULL DEFAULT 'pending' CHECK(retirement IN ('pending','drained','unknown')),
    UNIQUE(workflow_id, plan_revision, phase_id, ordinal),
    FOREIGN KEY(workflow_id, plan_revision, phase_id) REFERENCES workflow_phases(workflow_id, plan_revision, phase_id)
);
CREATE TABLE IF NOT EXISTS workflow_task_attempts (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    plan_revision INTEGER NOT NULL,
    phase_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(typeof(ordinal)='integer' AND ordinal>0),
    run_id TEXT UNIQUE REFERENCES agent_runs(id),
    native_attempt_id TEXT UNIQUE REFERENCES automatic_wake_attempts(id),
    status TEXT NOT NULL CHECK(status IN ('prepared','accepted','completed','failed','uncertain','closed')),
    retirement TEXT NOT NULL DEFAULT 'pending' CHECK(retirement IN ('pending','drained','unknown')),
    UNIQUE(id, workflow_id),
    UNIQUE(workflow_id, plan_revision, task_id, ordinal),
    FOREIGN KEY(workflow_id, plan_revision, phase_id, task_id) REFERENCES workflow_tasks(workflow_id, plan_revision, phase_id, task_id)
);
CREATE TABLE IF NOT EXISTS workflow_decisions (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    plan_revision INTEGER NOT NULL,
    phase_id TEXT NOT NULL,
    control_revision INTEGER NOT NULL CHECK(control_revision>0),
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) <= 131072),
    UNIQUE(workflow_id, control_revision),
    FOREIGN KEY(workflow_id, plan_revision, phase_id) REFERENCES workflow_phases(workflow_id, plan_revision, phase_id)
);
CREATE TABLE IF NOT EXISTS workflow_payload_reservations (
    attempt_id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    bytes INTEGER NOT NULL CHECK(typeof(bytes)='integer' AND bytes BETWEEN 1 AND 131072),
    state TEXT NOT NULL CHECK(state IN ('reserved','published','removed')),
    FOREIGN KEY(attempt_id, workflow_id) REFERENCES workflow_task_attempts(id, workflow_id)
);
CREATE TABLE IF NOT EXISTS workflow_results (
    attempt_id TEXT PRIMARY KEY REFERENCES workflow_payload_reservations(attempt_id),
    workflow_id TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) <= 131072),
    FOREIGN KEY(attempt_id, workflow_id) REFERENCES workflow_task_attempts(id, workflow_id)
);
CREATE TABLE IF NOT EXISTS workflow_active_intervals (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflow_runs(id),
    owner_id TEXT NOT NULL,
    started_at REAL NOT NULL CHECK(started_at>=0),
    ended_at REAL CHECK(ended_at>=started_at),
    charged_seconds REAL NOT NULL DEFAULT 0 CHECK(charged_seconds>=0)
);
CREATE TRIGGER IF NOT EXISTS workflow_launch_immutable
BEFORE UPDATE OF id, launch_id, payload_hash, request_json, conversation_id, chain_id ON workflow_runs
BEGIN SELECT RAISE(ABORT, 'workflow launch is immutable'); END;
CREATE TRIGGER IF NOT EXISTS workflow_plan_immutable
BEFORE UPDATE ON workflow_plan_revisions
BEGIN SELECT RAISE(ABORT, 'workflow plan is immutable'); END;
CREATE TRIGGER IF NOT EXISTS workflow_decision_immutable
BEFORE UPDATE ON workflow_decisions
BEGIN SELECT RAISE(ABORT, 'workflow decision is immutable'); END;
CREATE TRIGGER IF NOT EXISTS workflow_result_immutable
BEFORE UPDATE ON workflow_results
BEGIN SELECT RAISE(ABORT, 'workflow result is immutable'); END;
"""


def reject_incompatible_preview(db_path: str | Path) -> None:
    """Refuse unmerged preview metadata before any schema-ready writer access."""
    import time

    from .mobile_preview_lineage import (
        _existing_preview_target,
        _reject_preview_connection,
    )
    from .private_sqlite import connect_private_sqlite

    target = _existing_preview_target(db_path)
    if target is None:
        return
    selected, identity = target
    deadline = time.monotonic() + 5.0
    connection = connect_private_sqlite(
        "db.agent_runs.read",
        selected,
        read_only=True,
        must_exist=True,
        immutable=False,
        expected_identity=identity,
        operation_deadline=deadline,
        timeout=5.0,
    )
    try:
        _reject_preview_connection(connection, "runs", deadline)
    finally:
        connection.close()
