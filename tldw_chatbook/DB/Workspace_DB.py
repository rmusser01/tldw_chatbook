"""SQLite persistence for local workspace operating contexts."""

from __future__ import annotations

import inspect
import sqlite3
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from os import stat_result
from pathlib import Path
from typing import Union

from tldw_chatbook.DB import declare_store
from . import store_kernel as _store_kernel
from .base_db import BaseDB
from .store_kernel import SQLiteStoreKernel


@declare_store("db.workspaces", closer="close", policy="db.base")
class WorkspaceDB(SQLiteStoreKernel, BaseDB):
    """Database wrapper for local workspace registry state.

    task-3011: connections are held per thread (the ChaChaNotes
    `_get_thread_connection` idiom, simplified). The old `closing()`-per-use
    shape opened a brand-new private-SQLite connection for every query —
    1,352 of them during a single Console screen push (0.64s of first
    paint, cProfile in task-2902's notes).
    """

    _CURRENT_SCHEMA_VERSION = 18
    _MIGRATE_V8_TO_V9_STATEMENTS = (
        "CREATE TABLE workspace_binding_authority (binding_id TEXT PRIMARY KEY, revision INTEGER NOT NULL CHECK (typeof(revision) = 'integer' AND revision > 0))",
        'CREATE TRIGGER workspace_binding_authority_insert AFTER INSERT ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(NEW.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END',
        'CREATE TRIGGER workspace_binding_authority_update AFTER UPDATE ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(NEW.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END',
        'CREATE TRIGGER workspace_binding_authority_delete AFTER DELETE ON workspace_runtime_bindings BEGIN INSERT INTO workspace_binding_authority(binding_id,revision) VALUES(OLD.binding_id,1) ON CONFLICT(binding_id) DO UPDATE SET revision=revision+1; END',
        'CREATE TRIGGER workspace_binding_authority_workspace AFTER UPDATE OF archived,authority ON workspace_records BEGIN UPDATE workspace_binding_authority SET revision=revision+1 WHERE binding_id IN (SELECT binding_id FROM workspace_runtime_bindings WHERE workspace_id=NEW.workspace_id); END',
    )
    _MIGRATE_V2_TO_V3_SQL = """BEGIN IMMEDIATE;

CREATE TABLE research_source_operations (
    operation_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    data_source TEXT NOT NULL CHECK (data_source IN ('local', 'server')),
    server_profile_id TEXT NOT NULL DEFAULT '',
    principal_id TEXT NOT NULL DEFAULT '',
    workspace_id TEXT NOT NULL,
    ingest_job_id TEXT NOT NULL DEFAULT '',
    canonical_item_type TEXT NOT NULL CHECK (
        canonical_item_type IN ('local_library', 'server_media')
    ),
    canonical_item_id TEXT NOT NULL DEFAULT '',
    workspace_source_id TEXT NOT NULL DEFAULT '',
    desired_selected INTEGER NOT NULL DEFAULT 1 CHECK (desired_selected IN (0, 1)),
    catalog_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        catalog_status IN ('pending', 'in_progress', 'succeeded', 'failed')
    ),
    association_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        association_status IN ('pending', 'in_progress', 'succeeded', 'failed')
    ),
    readiness_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        readiness_status IN ('pending', 'in_progress', 'succeeded', 'failed')
    ),
    error_stage TEXT DEFAULT NULL CHECK (
        error_stage IS NULL OR error_stage IN ('catalog', 'association', 'readiness')
    ),
    error_code TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK (
        (data_source = 'local'
         AND server_profile_id = ''
         AND principal_id = ''
         AND canonical_item_type = 'local_library')
        OR
        (data_source = 'server'
         AND server_profile_id <> ''
         AND canonical_item_type = 'server_media')
    )
);

CREATE INDEX idx_research_source_operations_incomplete
ON research_source_operations (
    catalog_status,
    association_status,
    readiness_status,
    created_at,
    operation_id
);

INSERT OR IGNORE INTO schema_version (version) VALUES (3);

COMMIT;
"""
    _MIGRATE_V3_TO_V4_SQL = """BEGIN IMMEDIATE;

DELETE FROM workspace_memberships
WHERE item_type = 'note' AND role = 'note_pending';

CREATE TABLE research_quick_note_receipts (
    receipt_id TEXT PRIMARY KEY CHECK (length(trim(receipt_id)) BETWEEN 1 AND 1024),
    data_source TEXT NOT NULL DEFAULT 'local' CHECK (data_source = 'local'),
    workspace_id TEXT NOT NULL CHECK (length(trim(workspace_id)) BETWEEN 1 AND 1024),
    local_user_id TEXT NOT NULL CHECK (length(trim(local_user_id)) BETWEEN 1 AND 1024),
    operation_token TEXT NOT NULL CHECK (length(trim(operation_token)) BETWEEN 1 AND 1024),
    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'delete')),
    canonical_note_id TEXT NOT NULL CHECK (length(trim(canonical_note_id)) BETWEEN 1 AND 1024),
    expected_version INTEGER DEFAULT NULL CHECK (
        (operation_kind = 'create' AND expected_version IS NULL)
        OR
        (operation_kind = 'delete'
         AND expected_version IS NOT NULL
         AND expected_version >= 1)
    ),
    state TEXT NOT NULL DEFAULT 'pending' CHECK (
        state IN ('pending', 'owner_committed')
    ),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (
        (state = 'pending' AND revision = 1)
        OR (state = 'owner_committed' AND revision >= 2)
    ),
    created_at TEXT NOT NULL CHECK (length(trim(created_at)) BETWEEN 1 AND 128),
    updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) BETWEEN 1 AND 128),
    FOREIGN KEY(workspace_id)
        REFERENCES workspace_records(workspace_id)
        ON DELETE CASCADE,
    UNIQUE(workspace_id, local_user_id, operation_token, operation_kind)
);

CREATE INDEX idx_research_quick_note_receipts_reconcile
ON research_quick_note_receipts (
    local_user_id,
    state,
    updated_at,
    receipt_id
);

CREATE INDEX idx_research_quick_note_receipts_owner
ON research_quick_note_receipts (
    workspace_id,
    local_user_id,
    operation_kind,
    canonical_note_id
);

INSERT OR IGNORE INTO schema_version (version) VALUES (4);

COMMIT;
"""
    _MIGRATE_V4_TO_V5_SQL = """BEGIN IMMEDIATE;

-- The proof-less receipt format cannot establish a canonical Notes commit.
-- Replace only that unsafe ledger; Workspace-only migration cannot infer that
-- any ordinary membership is a receipt projection from its ID or blank title.

DROP TABLE research_quick_note_receipts;

CREATE TABLE research_quick_note_receipts (
    receipt_id TEXT PRIMARY KEY CHECK (length(trim(receipt_id)) BETWEEN 1 AND 1024),
    data_source TEXT NOT NULL DEFAULT 'local' CHECK (data_source = 'local'),
    server_profile_id TEXT NOT NULL DEFAULT '' CHECK (server_profile_id = ''),
    principal_id TEXT NOT NULL DEFAULT '' CHECK (principal_id = ''),
    workspace_id TEXT NOT NULL CHECK (length(trim(workspace_id)) BETWEEN 1 AND 1024),
    local_user_id TEXT NOT NULL CHECK (length(trim(local_user_id)) BETWEEN 1 AND 1024),
    operation_token TEXT NOT NULL CHECK (length(trim(operation_token)) BETWEEN 1 AND 1024),
    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'delete')),
    canonical_note_id TEXT NOT NULL CHECK (length(trim(canonical_note_id)) BETWEEN 1 AND 1024),
    owner_proof TEXT NOT NULL CHECK (length(trim(owner_proof)) BETWEEN 32 AND 256),
    lease_token TEXT NOT NULL CHECK (length(trim(lease_token)) BETWEEN 32 AND 256),
    lease_expires_at TEXT NOT NULL CHECK (length(trim(lease_expires_at)) BETWEEN 1 AND 128),
    expected_version INTEGER DEFAULT NULL CHECK (
        (operation_kind = 'create' AND expected_version IS NULL)
        OR
        (operation_kind = 'delete'
         AND expected_version IS NOT NULL
         AND expected_version >= 1)
    ),
    state TEXT NOT NULL DEFAULT 'pending' CHECK (
        state IN ('pending', 'owner_committed', 'blocked')
    ),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (
        (state = 'pending' AND revision >= 1)
        OR (state IN ('owner_committed', 'blocked') AND revision >= 2)
    ),
    failure_count INTEGER NOT NULL DEFAULT 0 CHECK (failure_count BETWEEN 0 AND 3),
    next_retry_at TEXT NOT NULL CHECK (length(trim(next_retry_at)) BETWEEN 1 AND 128),
    blocked_reason_code TEXT NOT NULL DEFAULT '' CHECK (
        blocked_reason_code IN (
            '', 'proof_mismatch', 'owner_conflict',
            'owner_unavailable', 'registry_failure'
        )
    ),
    created_at TEXT NOT NULL CHECK (length(trim(created_at)) BETWEEN 1 AND 128),
    updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) BETWEEN 1 AND 128),
    CHECK (state <> 'blocked' OR blocked_reason_code <> ''),
    CHECK (
        julianday(created_at) IS NOT NULL
        AND julianday(updated_at) IS NOT NULL
        AND julianday(lease_expires_at) IS NOT NULL
        AND julianday(next_retry_at) IS NOT NULL
        AND julianday(updated_at) >= julianday(created_at)
        AND julianday(lease_expires_at) >= julianday(created_at)
        AND julianday(next_retry_at) >= julianday(created_at)
    ),
    FOREIGN KEY(workspace_id)
        REFERENCES workspace_records(workspace_id)
        ON DELETE CASCADE,
    UNIQUE(
        data_source, server_profile_id, principal_id, workspace_id,
        local_user_id, operation_token, operation_kind
    )
);

CREATE INDEX idx_research_quick_note_receipts_reconcile
ON research_quick_note_receipts (
    local_user_id,
    state,
    next_retry_at,
    lease_expires_at,
    updated_at,
    receipt_id
);

CREATE INDEX idx_research_quick_note_receipts_owner
ON research_quick_note_receipts (
    workspace_id,
    local_user_id,
    operation_kind,
    canonical_note_id
);

INSERT OR IGNORE INTO schema_version (version) VALUES (5);

COMMIT;
"""
    _MIGRATE_V5_TO_V6_SQL = """BEGIN IMMEDIATE;

ALTER TABLE research_quick_note_receipts
RENAME TO research_quick_note_receipts_v5;

CREATE TABLE research_quick_note_receipts (
    receipt_id TEXT PRIMARY KEY CHECK (length(trim(receipt_id)) BETWEEN 1 AND 1024),
    data_source TEXT NOT NULL DEFAULT 'local' CHECK (data_source = 'local'),
    server_profile_id TEXT NOT NULL DEFAULT '' CHECK (server_profile_id = ''),
    principal_id TEXT NOT NULL DEFAULT '' CHECK (principal_id = ''),
    workspace_id TEXT NOT NULL CHECK (length(trim(workspace_id)) BETWEEN 1 AND 1024),
    local_user_id TEXT NOT NULL CHECK (length(trim(local_user_id)) BETWEEN 1 AND 1024),
    operation_token TEXT NOT NULL CHECK (length(trim(operation_token)) BETWEEN 1 AND 1024),
    operation_kind TEXT NOT NULL CHECK (operation_kind IN ('create', 'delete')),
    canonical_note_id TEXT NOT NULL CHECK (length(trim(canonical_note_id)) BETWEEN 1 AND 1024),
    owner_proof TEXT NOT NULL CHECK (length(trim(owner_proof)) BETWEEN 32 AND 256),
    lease_token TEXT NOT NULL CHECK (length(trim(lease_token)) BETWEEN 32 AND 256),
    lease_expires_at TEXT NOT NULL CHECK (length(trim(lease_expires_at)) BETWEEN 1 AND 128),
    abandon_after TEXT NOT NULL CHECK (length(trim(abandon_after)) BETWEEN 1 AND 128),
    expected_version INTEGER DEFAULT NULL CHECK (
        (operation_kind = 'create' AND expected_version IS NULL)
        OR
        (operation_kind = 'delete'
         AND expected_version IS NOT NULL
         AND expected_version >= 1)
    ),
    state TEXT NOT NULL DEFAULT 'pending' CHECK (
        state IN ('pending', 'owner_committed', 'projection_committed', 'blocked')
    ),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (
        (state = 'pending' AND revision >= 1)
        OR (state = 'owner_committed' AND revision >= 2)
        OR (state = 'projection_committed' AND revision >= 3)
        OR (state = 'blocked' AND revision >= 2)
    ),
    failure_count INTEGER NOT NULL DEFAULT 0 CHECK (failure_count BETWEEN 0 AND 3),
    next_retry_at TEXT NOT NULL CHECK (length(trim(next_retry_at)) BETWEEN 1 AND 128),
    blocked_reason_code TEXT NOT NULL DEFAULT '' CHECK (
        blocked_reason_code IN (
            '', 'proof_mismatch', 'owner_conflict', 'owner_missing',
            'owner_unavailable', 'registry_failure'
        )
    ),
    created_at TEXT NOT NULL CHECK (length(trim(created_at)) BETWEEN 1 AND 128),
    updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) BETWEEN 1 AND 128),
    CHECK (state <> 'blocked' OR blocked_reason_code <> ''),
    CHECK (
        julianday(created_at) IS NOT NULL
        AND julianday(updated_at) IS NOT NULL
        AND julianday(lease_expires_at) IS NOT NULL
        AND julianday(abandon_after) IS NOT NULL
        AND julianday(next_retry_at) IS NOT NULL
        AND julianday(updated_at) >= julianday(created_at)
        AND julianday(lease_expires_at) >= julianday(created_at)
        AND julianday(abandon_after) >= julianday(created_at)
        AND julianday(next_retry_at) >= julianday(created_at)
    ),
    FOREIGN KEY(workspace_id)
        REFERENCES workspace_records(workspace_id)
        ON DELETE CASCADE,
    UNIQUE(
        data_source, server_profile_id, principal_id, workspace_id,
        local_user_id, operation_token, operation_kind
    )
);

INSERT INTO research_quick_note_receipts (
    receipt_id, data_source, server_profile_id, principal_id, workspace_id,
    local_user_id, operation_token, operation_kind, canonical_note_id,
    owner_proof, lease_token, lease_expires_at, abandon_after,
    expected_version, state, revision, failure_count, next_retry_at,
    blocked_reason_code, created_at, updated_at
)
SELECT
    receipt_id, data_source, server_profile_id, principal_id, workspace_id,
    local_user_id, operation_token, operation_kind, canonical_note_id,
    owner_proof, lease_token, lease_expires_at,
    datetime(created_at, '+7 days'),
    expected_version, state, revision, failure_count, next_retry_at,
    blocked_reason_code, created_at, updated_at
FROM research_quick_note_receipts_v5;

DROP TABLE research_quick_note_receipts_v5;

CREATE INDEX idx_research_quick_note_receipts_reconcile
ON research_quick_note_receipts (
    local_user_id,
    state,
    next_retry_at,
    lease_expires_at,
    updated_at,
    receipt_id
);

CREATE INDEX idx_research_quick_note_receipts_owner
ON research_quick_note_receipts (
    workspace_id,
    local_user_id,
    operation_kind,
    canonical_note_id
);

INSERT OR IGNORE INTO schema_version (version) VALUES (6);

COMMIT;
"""

    #: BaseDB-provenance (ADR-353): connections open through BaseDB's
    #: per-call path under the db.base owner; participants identity
    #: stays db.base, so no per-store policy entry is minted.
    _kernel_sqlite_owner = "db.base"

    def __init__(self, db_path: Union[str, Path], client_id: str = "default") -> None:
        self._init_store_kernel()
        self._join_connection_registry(db_path)  # quit's idle close (TASK-39117)
        try:
            super().__init__(db_path, client_id)
        except BaseException:
            self.close()
            raise

    def _open_connection(
        self, *, operation_deadline: float | None = None
    ) -> sqlite3.Connection:
        """Open through BaseDB's db.base path (ADR-353 provenance section)."""
        return BaseDB._get_connection(
            self, operation_deadline=operation_deadline, check_same_thread=False
        )

    def _configure_connection(
        self, conn: sqlite3.Connection, *, operation_deadline: float | None = None
    ) -> sqlite3.Connection:
        """Workspace per-connection policy (kernel wraps registration/gating).

        NORMAL is safe under WAL (app-crash-safe; only an OS/power crash
        can lose the last commit, acceptable for this local registry cache)
        and avoids an fsync per commit -- DELETE+FULL's writer-exclusive-
        locks-readers behavior was a stall candidate on this held-
        connection, query-heavy path (task-15465). Unconditional:
        synchronous is per-connection, so every held connection needs it
        re-applied.

        task-3012/task-15480: a held (long-lived) connection needs true
        autocommit. Python's default isolation mode auto-BEGINs on any DML,
        and an implicit transaction accumulated outside ``transaction()``
        makes the explicit ``BEGIN`` there fail -- and silently ROLLS BACK
        bare DML on close. Audited at task-15480: every ``connection()``
        call site in Workspaces/registry_service.py is read-only and this
        class's own sites self-commit or don't write.
        """

        def execute(sql: str) -> None:
            if operation_deadline is not None:
                remaining = operation_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Workspace connection budget exhausted")
                conn.execute(f"PRAGMA busy_timeout = {max(0, int(remaining * 1000))}")
            conn.execute(sql)

        if operation_deadline is not None:
            conn.set_progress_handler(
                lambda: int(time.monotonic() >= operation_deadline), 100
            )
        try:
            execute("PRAGMA foreign_keys = ON")
            if not self.is_memory_db:
                execute("PRAGMA journal_mode = WAL")
            execute("PRAGMA synchronous = NORMAL")
            conn.isolation_level = None
            if (
                operation_deadline is not None
                and time.monotonic() >= operation_deadline
            ):
                raise TimeoutError("Workspace connection budget exhausted")
        except sqlite3.OperationalError as exc:
            if operation_deadline is not None and (
                time.monotonic() >= operation_deadline
                or any(
                    word in str(exc).lower() for word in ("locked", "busy", "interrupt")
                )
            ):
                raise TimeoutError("Workspace connection setup timed out") from exc
            raise
        finally:
            if operation_deadline is not None:
                conn.set_progress_handler(None, 0)
                conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    #: Workspace's contract keeps the deferred-BEGIN default (registry
    #: read-then-write sites defer the lock; explicit immediate=True sites
    #: still win). A kernel class attribute instead of a method override
    #: (ADR-353 tri-state).
    _transaction_immediate_default = False

    def _initialize_schema(self) -> None:
        """Initialize the local workspace registry schema."""
        reject_incompatible_preview(self.db_path_str)

        with self.connection() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY NOT NULL
                );
                INSERT OR IGNORE INTO schema_version (version) VALUES (1);

                CREATE TABLE IF NOT EXISTS workspace_records (
                    workspace_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    authority TEXT NOT NULL,
                    sync_status TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspace_memberships (
                    membership_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    item_type TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'source',
                    transfer_policy TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(workspace_id)
                        REFERENCES workspace_records(workspace_id)
                        ON DELETE CASCADE,
                    UNIQUE(workspace_id, item_type, item_id, role)
                );

                CREATE TABLE IF NOT EXISTS workspace_runtime_bindings (
                    binding_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    binding_kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    locator TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(workspace_id)
                        REFERENCES workspace_records(workspace_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workspace_handoff_audit (
                    audit_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    manifest_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(workspace_id)
                        REFERENCES workspace_records(workspace_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workspace_rag_scopes (
                    workspace_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(workspace_id)
                        REFERENCES workspace_records(workspace_id)
                        ON DELETE CASCADE
                );

                -- TASK-1979: per-workspace change-review toggle. Absent
                -- row = enabled (opt-out), mirroring the scopes table's
                -- co-location rationale.
                CREATE TABLE IF NOT EXISTS workspace_change_review (
                    workspace_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(workspace_id)
                        REFERENCES workspace_records(workspace_id)
                        ON DELETE CASCADE
                );
                """
            )
            conn.commit()

            # v2 migration: add case-insensitive unique index on non-archived
            # names. task-19565: this runner is the single source (the
            # decorative workspaces_v1_to_v2 .sql twin was deleted).
            version_row = conn.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone()
            version = int(version_row[0] or 0) if version_row is not None else 0
            v2_index_exists = (
                conn.execute(
                    """
                SELECT 1 FROM sqlite_master
                WHERE type = 'index' AND name = 'idx_workspace_records_name_ci'
                """
                ).fetchone()
                is not None
            )
            v3_table_exists = (
                conn.execute(
                    """
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'research_source_operations'
                """
                ).fetchone()
                is not None
            )
            v4_table_exists = (
                conn.execute(
                    """
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'research_quick_note_receipts'
                """
                ).fetchone()
                is not None
            )
            v5_receipt_exists = False
            if v4_table_exists:
                v5_receipt_exists = "owner_proof" in {
                    str(row[1])
                    for row in conn.execute(
                        "PRAGMA table_info(research_quick_note_receipts)"
                    ).fetchall()
                }
            v6_receipt_exists = False
            if v4_table_exists:
                v6_receipt_exists = "abandon_after" in {
                    str(row[1])
                    for row in conn.execute(
                        "PRAGMA table_info(research_quick_note_receipts)"
                    ).fetchall()
                }
            needs_v9 = version < 9
            needs_v2 = version < 2 or not v2_index_exists
            needs_v3 = version < 3 or not v3_table_exists
            needs_v4 = version < 4 or not v4_table_exists
            needs_v5 = version < 5 or not v5_receipt_exists
            needs_v6 = version < 6 or not v6_receipt_exists
            v7_backfill_exists = (
                conn.execute(
                    """
                SELECT 1 FROM sqlite_master
                WHERE type = 'table' AND name = 'workspace_agent_backfill'
                """
                ).fetchone()
                is not None
            )
            needs_v7 = version < 7 or not v7_backfill_exists
            with self.transaction() as read_conn:
                needs_v8 = version < 8 or "assistant_defaults_explicit_none" not in {
                    row[1]
                    for row in read_conn.execute("PRAGMA table_info(workspace_records)")
                }
            needs_v10 = version < 10 or not {
                "archived_at",
                "archive_revision",
            }.issubset(
                row[1] for row in conn.execute("PRAGMA table_info(workspace_records)")
            )
            rows: list[tuple[str, str]] = []
            if needs_v2:
                # Reads only here; all v2 writes happen below inside self.transaction().
                rows = conn.execute(
                    """
                    SELECT workspace_id, name
                    FROM workspace_records
                    WHERE archived = 0
                    ORDER BY created_at ASC, workspace_id ASC
                    """
                ).fetchall()

        if not needs_v2:
            if needs_v3:
                self._migrate_v2_to_v3()
            if needs_v4:
                self._migrate_v3_to_v4()
            if needs_v5:
                self._migrate_v4_to_v5()
            if needs_v6:
                self._migrate_v5_to_v6()
            if needs_v7:
                self._migrate_v6_to_v7()
            if needs_v8:
                self._migrate_v7_to_v8()
            if needs_v9:
                self._migrate_v8_to_v9()
            if needs_v10:
                self._migrate_v9_to_v10()
            if version < 11 and self._CURRENT_SCHEMA_VERSION >= 11:
                self._migrate_v10_to_v11()
            if version < 12 and self._CURRENT_SCHEMA_VERSION >= 12:
                self._migrate_v11_to_v12()
            if version < 13 and self._CURRENT_SCHEMA_VERSION >= 13:
                self._migrate_v12_to_v13()
            if version < 14 and self._CURRENT_SCHEMA_VERSION >= 14:
                self._migrate_v13_to_v14()
            if version < 15 and self._CURRENT_SCHEMA_VERSION >= 15:
                self._migrate_v14_to_v15()
            if version < 16 and self._CURRENT_SCHEMA_VERSION >= 16:
                self._migrate_v15_to_v16()
            if version < 17 and self._CURRENT_SCHEMA_VERSION >= 17:
                self._migrate_v16_to_v17()
            if version < 18 and self._CURRENT_SCHEMA_VERSION >= 18:
                self._migrate_v17_to_v18()
            return

        # Reserve every existing non-archived name up front (stripped, casefolded)
        # so renames below can never collide with a retained first-of-group row,
        # nor with a pre-existing unrelated name that already looks like a
        # generated suffix (e.g. a real "Foo (2)").
        reserved = {name.strip().casefold() for _, name in rows}

        groups: dict[str, list[tuple[str, str]]] = {}
        for workspace_id, name in rows:
            groups.setdefault(name.strip().casefold(), []).append((workspace_id, name))

        # For groups with >1 row, keep the first (earliest-created) row as-is
        # and rename the rest against the shared `reserved` set.
        renames: list[tuple[str, str]] = []  # (workspace_id, new_name)
        for group in groups.values():
            if len(group) <= 1:
                continue
            for idx, (workspace_id, orig_name) in enumerate(group[1:], start=2):
                base = orig_name.strip()
                candidate = f"{base} ({idx})"
                suffix = idx
                while candidate.casefold() in reserved:
                    suffix += 1
                    candidate = f"{base} ({suffix})"
                reserved.add(candidate.casefold())
                renames.append((workspace_id, candidate))

        # All v2 writes run inside one transaction so a mid-migration failure
        # (e.g. the unique index hitting an unresolved collision) rolls back
        # atomically instead of leaving the database half-migrated.
        with self.transaction() as write_conn:
            for workspace_id, candidate in renames:
                write_conn.execute(
                    "UPDATE workspace_records SET name = ? WHERE workspace_id = ?",
                    (candidate, workspace_id),
                )
            # SQLite lower() is ASCII-only, so the index is the coarse backstop
            # while the service-level casefold() check remains the primary, broader guard
            write_conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_workspace_records_name_ci
                ON workspace_records (lower(name)) WHERE archived = 0
                """
            )
            write_conn.execute(
                "INSERT OR IGNORE INTO schema_version (version) VALUES (2)"
            )

        if needs_v3:
            self._migrate_v2_to_v3()
        if needs_v4:
            self._migrate_v3_to_v4()
        if needs_v5:
            self._migrate_v4_to_v5()
        if needs_v6:
            self._migrate_v5_to_v6()
        if needs_v7:
            self._migrate_v6_to_v7()
        if needs_v8:
            self._migrate_v7_to_v8()
        if needs_v9:
            self._migrate_v8_to_v9()
        if needs_v10:
            self._migrate_v9_to_v10()
        if version < 11 and self._CURRENT_SCHEMA_VERSION >= 11:
            self._migrate_v10_to_v11()
        if version < 12 and self._CURRENT_SCHEMA_VERSION >= 12:
            self._migrate_v11_to_v12()
        if version < 13 and self._CURRENT_SCHEMA_VERSION >= 13:
            self._migrate_v12_to_v13()
        if version < 14 and self._CURRENT_SCHEMA_VERSION >= 14:
            self._migrate_v13_to_v14()
        if version < 15 and self._CURRENT_SCHEMA_VERSION >= 15:
            self._migrate_v14_to_v15()
        if version < 16 and self._CURRENT_SCHEMA_VERSION >= 16:
            self._migrate_v15_to_v16()
        if version < 17 and self._CURRENT_SCHEMA_VERSION >= 17:
            self._migrate_v16_to_v17()
        if version < 18 and self._CURRENT_SCHEMA_VERSION >= 18:
            self._migrate_v17_to_v18()

    def hold_imported_bindings(
        self,
        cursor: sqlite3.Connection | sqlite3.Cursor,
        operation_id: str,
        binding_ids: Sequence[str],
    ) -> None:
        """Hold exact runtime bindings atomically with their imported rows."""
        from .mobile_import_authority import hold_authorities

        with self.connection() as conn:
            hold_authorities(
                conn,
                cursor,
                operation_id,
                (("binding", identity) for identity in binding_ids),
                workspace=True,
            )

    def imported_binding_allowed(self, binding_id: str) -> bool:
        """A saved binding and a live folder do not constitute import review."""
        from .mobile_import_authority import authority_allowed

        with self.connection() as conn:
            return authority_allowed(conn, "binding", binding_id)

    def _migrate_v2_to_v3(self) -> None:
        """Add durable Research source-operation intent and stage receipts."""

        with self.connection() as conn:
            try:
                conn.executescript(self._MIGRATE_V2_TO_V3_SQL)
            except Exception:
                conn.rollback()
                raise

    def _migrate_v3_to_v4(self) -> None:
        """Add payload-free durable receipts for Local Quick Notes."""

        with self.connection() as conn:
            try:
                conn.executescript(self._MIGRATE_V3_TO_V4_SQL)
            except Exception:
                conn.rollback()
                raise

    def _migrate_v4_to_v5(self) -> None:
        """Replace unverifiable receipts with proof- and lease-bound intents."""

        with self.connection() as conn:
            try:
                conn.executescript(self._MIGRATE_V4_TO_V5_SQL)
            except Exception:
                conn.rollback()
                raise

    def _migrate_v5_to_v6(self) -> None:
        """Add lease-fenced recovery stages and durable abandonment grace."""

        with self.connection() as conn:
            try:
                conn.executescript(self._MIGRATE_V5_TO_V6_SQL)
            except Exception:
                conn.rollback()
                raise

    def _migrate_v6_to_v7(self) -> None:
        """Add per-workspace reference-backed assistant defaults.

        Adds the ``assistant_defaults`` JSON column plus the agent backfill
        completion flag table. (task-19565: this runner is the single
        source; the decorative workspaces_v6_to_v7 .sql twin was deleted.)
        """

        with self.transaction() as write_conn:
            columns = {
                row[1]
                for row in write_conn.execute("PRAGMA table_info(workspace_records)")
            }
            if "assistant_defaults" not in columns:
                write_conn.execute(
                    "ALTER TABLE workspace_records ADD COLUMN assistant_defaults TEXT"
                )
            write_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workspace_agent_backfill (
                    key TEXT PRIMARY KEY,
                    completed_at TEXT NOT NULL
                )
                """
            )
            write_conn.execute(
                "INSERT OR IGNORE INTO schema_version (version) VALUES (7)"
            )

    def _migrate_v7_to_v8(self) -> None:
        """Retain deliberate None defaults across provisioning and restart (ADR-139)."""
        with self.transaction() as conn:
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(workspace_records)")
            }
            if "assistant_defaults_explicit_none" not in columns:
                conn.execute(
                    "ALTER TABLE workspace_records ADD COLUMN "
                    "assistant_defaults_explicit_none INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (assistant_defaults_explicit_none IN (0, 1))"
                )
            conn.execute("INSERT OR IGNORE INTO schema_version (version) VALUES (8)")

    def _migrate_v8_to_v9(self) -> None:
        """Install non-cascading binding authority witnesses atomically (ADR-241)."""
        with self.transaction(immediate=True) as conn:
            for statement in self._MIGRATE_V8_TO_V9_STATEMENTS:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO workspace_binding_authority SELECT binding_id,1 FROM workspace_runtime_bindings"
            )
            conn.execute("INSERT INTO schema_version(version) VALUES(9)")

    def _migrate_v9_to_v10(self) -> None:
        """Add local archive chronology and monotonic lifecycle revisions (ADR-166)."""
        migration_path = (
            Path(__file__).parent
            / "migrations"
            / "workspaces_v9_to_v10_archive_chronology.sql"
        )
        with self.transaction(immediate=True) as conn:
            for statement in migration_path.read_text(encoding="utf-8").split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute("INSERT INTO schema_version (version) VALUES (10)")

    def _migrate_v10_to_v11(self) -> None:
        """Install workspace identity and exchange receipts in their native database."""
        from .workspace_sync_migration import owned_workspace_migration

        with self.transaction(immediate=True) as conn:
            if conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 10:
                for statement in owned_workspace_migration():
                    conn.execute(statement)

    def _migrate_v11_to_v12(self) -> None:
        """Install Research source order and portable association identities."""
        from .workspace_sync_migration import research_source_migration

        with self.transaction(immediate=True) as conn:
            if conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 11:
                for statement in research_source_migration():
                    conn.execute(statement)

    def _migrate_v12_to_v13(self) -> None:
        """Install recoverable Research Quick Note relationships."""
        from .workspace_sync_migration import research_quick_note_migration

        with self.transaction(immediate=True) as conn:
            if conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 12:
                for statement in research_quick_note_migration():
                    conn.execute(statement)

    def _migrate_v13_to_v14(self) -> None:
        """Add independent saved Studio snapshots and conditional receipts."""
        from .workspace_sync_migration import research_studio_migration

        with self.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                == 13
            ):
                for statement in research_studio_migration():
                    conn.execute(statement)

    def _migrate_v14_to_v15(self) -> None:
        """Separate Studio originals from their paginated metadata."""
        from .workspace_sync_migration import research_studio_files_migration

        with self.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                == 14
            ):
                for statement in research_studio_files_migration():
                    conn.execute(statement)

    def _migrate_v15_to_v16(self) -> None:
        """Install mobile consolidation receipts and imported binding holds (ADR-244)."""
        from .mobile_import_authority import WORKSPACE_MIGRATION

        with self.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                == 15
            ):
                for statement in WORKSPACE_MIGRATION:
                    conn.execute(statement)

    def _migrate_v16_to_v17(self) -> None:
        """Add generation provenance to output links without copying owner content."""
        from .workspace_sync_migration import output_metadata_migration

        with self.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                == 16
            ):
                for statement in output_metadata_migration():
                    conn.execute(statement)

    def _migrate_v17_to_v18(self) -> None:
        """Add durable, payload-free cross-authority Copy receipts."""
        from .workspace_sync_migration import copy_receipts_migration

        with self.transaction(immediate=True) as conn:
            if (
                conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                == 17
            ):
                for statement in copy_receipts_migration():
                    conn.execute(statement)

    def get_schema_version(self) -> int:
        """Return the initialized schema version."""

        with self.connection() as conn:
            row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0] or 0) if row is not None else 0

    def is_agent_backfill_complete(self, key: str = "assistant_defaults") -> bool:
        """Whether the one-time agent backfill named ``key`` has completed.

        Args:
            key: ``"assistant_defaults"`` (the v7 workspace assistant-defaults
                backfill) or ``"full_agent_tools_upgrade"`` (TASK-34100.5.3.2,
                the light-surface upgrade's marker).
        """

        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM workspace_agent_backfill WHERE key = ?", (key,)
            ).fetchone()
        return row is not None

    def mark_agent_backfill_complete(self, key: str = "assistant_defaults") -> None:
        """Record that the one-time agent backfill named ``key`` has completed."""

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspace_agent_backfill (key, completed_at)
                VALUES (?, ?)
                """,
                (key, datetime.now(timezone.utc).isoformat()),
            )

    def has_runtime_binding(self, binding_kinds: tuple[str, ...]) -> bool:
        """Whether any workspace has a runtime binding of one of these kinds.

        TASK-34100.5.3.2: a folder or SSH binding is one of the signals that
        a profile uses agent features.
        """

        if not binding_kinds:
            return False
        placeholders = ", ".join("?" for _ in binding_kinds)
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM workspace_runtime_bindings "
                f"WHERE binding_kind IN ({placeholders}) LIMIT 1",
                tuple(binding_kinds),
            ).fetchone()
        return row is not None


# Definition-time originals for the finite stock run-log availability read.
_RUN_LOG_PROBE_WORKSPACE_BASES = WorkspaceDB.__bases__
_RUN_LOG_PROBE_INHERITED = (
    "_init_store_kernel",
    "_get_connection",
    "_held_connection",
    "connection",
    "close",
)
_RUN_LOG_PROBE_SLOTS = (
    (globals(), "WorkspaceDB", WorkspaceDB),
    (globals(), "BaseDB", BaseDB),
    (globals(), "SQLiteStoreKernel", SQLiteStoreKernel),
    (globals(), "_store_kernel", _store_kernel),
    (globals(), "_RUN_LOG_PROBE_WORKSPACE_BASES", _RUN_LOG_PROBE_WORKSPACE_BASES),
    (globals(), "_RUN_LOG_PROBE_INHERITED", _RUN_LOG_PROBE_INHERITED),
    (sys.modules, _store_kernel.__name__, _store_kernel),
    (vars(_store_kernel), "__name__", _store_kernel.__name__),
    (vars(_store_kernel), "__file__", _store_kernel.__file__),
    (vars(_store_kernel), "__spec__", _store_kernel.__spec__),
    (_store_kernel.__spec__, "origin", getattr(_store_kernel.__spec__, "origin", None)),
    (vars(_store_kernel), "SQLiteStoreKernel", SQLiteStoreKernel),
    (SQLiteStoreKernel, "is_memory_db", vars(SQLiteStoreKernel)["is_memory_db"]),
    (WorkspaceDB, "_kernel_sqlite_owner", vars(WorkspaceDB)["_kernel_sqlite_owner"]),
    (WorkspaceDB, "_transaction_immediate_default", False),
    (SQLiteStoreKernel, "_transaction_immediate_default", True),
    (BaseDB, "_get_connection", vars(BaseDB)["_get_connection"]),
    (
        BaseDB._get_connection.__globals__,
        "connect_private_sqlite",
        BaseDB._get_connection.__globals__["connect_private_sqlite"],
    ),
    *(
        (WorkspaceDB, name, inspect.getattr_static(WorkspaceDB, name))
        for name in (
            "__init__",
            "_initialize_schema",
            "_open_connection",
            "_configure_connection",
            "transaction",
            *_RUN_LOG_PROBE_INHERITED,
        )
    ),
    *(
        (SQLiteStoreKernel, name, vars(SQLiteStoreKernel)[name])
        for name in (*_RUN_LOG_PROBE_INHERITED, "transaction")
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


def reject_incompatible_preview(db_path: str | Path) -> None:
    """Refuse unmerged preview metadata before any schema-ready writer access."""
    from .mobile_preview_lineage import _existing_preview_target

    target = _existing_preview_target(db_path)
    if target is not None:
        _reject_incompatible_preview_target(*target)


def _reject_incompatible_preview_target(selected: Path, identity: stat_result) -> None:
    from .mobile_preview_lineage import _reject_preview_connection
    from .private_sqlite import connect_private_sqlite

    deadline = time.monotonic() + 60.0
    connection = connect_private_sqlite(
        "db.workspaces.preflight",
        selected,
        read_only=True,
        must_exist=True,
        immutable=False,
        expected_identity=identity,
        operation_deadline=deadline,
        timeout=5.0,
    )
    try:
        _reject_preview_connection(connection, "workspaces", deadline)
    finally:
        connection.close()
