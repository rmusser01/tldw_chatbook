"""Durable dry-run sync state for server parity handoff flows."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, TYPE_CHECKING

from tldw_chatbook.DB import declare_store
from tldw_chatbook.Backup_Recovery.participants import (
    core_access,
    core_getter,
    register_core_connection,
)
from tldw_chatbook.DB.base_db import BaseDB
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from tldw_chatbook.DB.sql_validation import validate_column_name
from tldw_chatbook.runtime_policy.server_parity_models import SourceAuthority
from tldw_chatbook.Sync_Interop.sync_state import NOTES_ORGANIZATION_DOMAINS

if TYPE_CHECKING:
    from tldw_chatbook.tldw_api import SyncV2Envelope


_MAPPING_STATUSES = {
    "candidate",
    "confirmed",
    "stale",
    "conflict",
    "orphaned_local",
    "orphaned_remote",
    "unsupported",
}
_BOTH_SIDE_STATUSES = {"confirmed", "stale", "conflict"}
_LOCAL_NULL_ALLOWED = {"candidate", "orphaned_remote", "unsupported"}
_REMOTE_NULL_ALLOWED = {"candidate", "orphaned_local", "unsupported"}
_SYNC_V2_PROFILE_MODES = {
    "local_only",
    "local_first",
    "local_first_sync",
    "server_frontend",
}
_SYNC_V2_OUTBOX_STATUSES = {"pending", "dispatched"}
_SYNC_V2_CONFLICT_RESOLUTION_STATUSES = {
    "open",
    "retry",
    "keep-local",
    "accept-remote",
    "duplicate-fork",
    "defer-later",
}
SYNC_V2_CONFLICT_REVIEW_DEFAULT_LIMIT = 100
SYNC_STATE_SCHEMA_VERSION = 9
_FILTER_UNSET = object()
_PERSONAL_CONTEXT_LINK_STATES = {
    "review_required",
    "applying",
    "local_rebaseline_complete",
    "completing",
    "reconciling",
    "complete",
    "attention_required",
}


@dataclass(frozen=True, slots=True)
class SyncIdentityMappingRecord:
    mapping_id: int
    source_authority: SourceAuthority
    server_profile_id: str | None
    authenticated_principal_id: str | None
    workspace_scope: str | None
    domain: str
    entity_type: str
    local_entity_id: str | None
    remote_entity_id: str | None
    mapping_status: str
    source_scope_key: str
    local_side_key: str | None
    remote_side_key: str | None
    details: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RemotePullCursorRecord:
    source_authority: SourceAuthority
    server_profile_id: str | None
    authenticated_principal_id: str | None
    workspace_scope: str | None
    domain: str
    remote_collection: str
    cursor: str | None
    source_scope_key: str


def _current_task() -> asyncio.Task | None:
    try:
        return asyncio.current_task()
    except RuntimeError:  # Synchronous worker, possibly before asyncio.run().
        return None


class _ProfileReader:
    """One lazy, statement-only handle for a single automatic callback."""

    def __init__(self, repository: SyncStateRepository) -> None:
        self.repository = repository
        self.thread = threading.current_thread()
        self.task = _current_task()
        self.conn: sqlite3.Connection | None = None
        self.identity: tuple[int, ...] | None = None
        self.closed = False

    def owns(self, repository: SyncStateRepository) -> bool:
        # asyncio.to_thread copies context variables, never SQLite ownership.
        return (
            not self.closed
            and self.repository is repository
            and self.thread is threading.current_thread()
            and (self.task is None or self.task is _current_task())
        )

    def _check_file(self) -> None:
        info = self.repository.db_path.lstat()
        identity = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_nlink)
        if self.identity is None:
            self.identity = identity
        elif identity != self.identity:
            raise sqlite3.OperationalError("Sync enrollment file changed")

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        from tldw_chatbook.Backup_Recovery.participants import core_operation

        # Acquire admission for each statement. Never keep an operation or
        # a transaction open while awaiting the network.
        with core_operation(self.repository):
            self._check_file()
            if self.conn is None:
                conn = self.repository._get_connection()
                try:
                    conn.isolation_level = None
                    conn.execute("PRAGMA query_only = ON")
                except BaseException:
                    conn.close()
                    raise
                self.conn = conn
            yield self.conn
            self._check_file()

    def close(self) -> None:
        self.closed = True
        if self.conn is not None:
            self.conn.close()
            self.conn = None


_profile_reader: ContextVar[_ProfileReader | None] = ContextVar(
    "automatic_sync_profile_reader", default=None
)


@contextmanager
def automatic_profile_reads(repository: object) -> Iterator[None]:
    """Reuse only the reader, never enrollment data, for one automatic operation."""
    if type(repository) is not SyncStateRepository or repository.is_memory_db:
        yield
        return
    reader = _ProfileReader(repository)
    token = _profile_reader.set(reader)
    try:
        yield
    finally:
        _profile_reader.reset(token)
        reader.close()


@contextmanager
def automatic_profile_worker() -> Iterator[None]:
    """Give one thread offload its own reader only during automatic dispatch."""
    parent = _profile_reader.get()
    if parent is None or parent.closed or parent.thread is threading.current_thread():
        yield
        return
    with automatic_profile_reads(parent.repository):
        yield


@declare_store("runtime.sync_state", policy="db.base")
class SyncStateRepository(BaseDB):
    """SQLite-backed sync/mirror repository and local-first outbox."""

    def __init__(self, db_path: str | Path, client_id: str = "default") -> None:
        self._memory_conn: sqlite3.Connection | None = None
        # TASK-21105: file-backed schema creation (16 DDL statements) is
        # deferred to the first connection (initialize_schema=False below);
        # a local-only user who never reaches a sync surface pays nothing
        # at boot. ``:memory:`` (the app's parity-build fallback) stays
        # eager so its single cached connection binds to the constructing
        # thread, exactly as before.
        self._schema_ready = False
        self._schema_lock = threading.Lock()
        super().__init__(db_path, client_id, initialize_schema=False)
        if self.is_memory_db:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        """Create the schema exactly once, on first connection (TASK-21105).

        Single-flight under a lock: sync/mirror reads run from thread
        workers. A failed attempt leaves ``_schema_ready`` False so the
        next operation retries.
        """
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            self._initialize_schema()
            self._schema_ready = True

    @core_getter
    def _get_connection(self) -> sqlite3.Connection:
        self._ensure_schema()
        return self._open_connection()

    def _open_connection(self) -> sqlite3.Connection:
        """Open a raw connection without the first-use schema ensure.

        ``_initialize_schema`` must use this directly: it runs inside
        ``_ensure_schema``'s lock, and going through ``_get_connection``
        there would deadlock on the non-reentrant lock.

        task-22224 EXCEPTION -- both branches deliberately keep the legacy
        default isolation level instead of ``isolation_level = None`` (the
        held-connection rule in ``Library_Ingest_Jobs_DB.py``'s module
        docstring, the store template). Every write path here relies on
        implicit transactions: ``transaction()`` is a bare ``with conn:``
        and several write bodies are multi-statement spans ended by a
        trailing ``conn.commit()`` (``record_identity_mapping``'s mapping
        INSERT plus its per-conflict-type report INSERTs;
        ``clear_server_profile_state``'s eight DELETEs;
        ``mark_sync_v2_outbox_push_results``' paired UPDATEs). Flipping to
        autocommit would silently strip their atomicity. The degradation
        risk is bounded: nothing issues an explicit BEGIN on these
        connections, and only the ``:memory:`` branch HOLDS one (the
        file-backed branch opens per call). Converting this store means
        adding an explicit-BEGIN manager and auditing every commit span --
        its own task; do NOT copy this pattern into new stores.
        """
        if getattr(self, "is_memory_db", False):
            if self._memory_conn is None:
                self._memory_conn = connect_private_sqlite(
                    "sync.state",
                    ":memory:",
                )
                self._memory_conn.row_factory = sqlite3.Row
                self._memory_conn.execute("PRAGMA foreign_keys = ON")
                # synchronous is harmless (and a no-op performance-wise) on an
                # in-memory database; set for uniformity with the file-backed
                # branch below (task-15465).
                self._memory_conn.execute("PRAGMA synchronous = NORMAL")
            return self._memory_conn
        core_access(self)
        conn = super()._get_connection()
        register_core_connection(self, conn)
        try:
            core_access(self)
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            # NORMAL is safe under WAL (app-crash-safe; only an OS/power crash can
            # lose the last commit, acceptable for this local dry-run sync/mirror
            # store) and avoids an fsync per commit (task-15465).
            conn.execute("PRAGMA synchronous = NORMAL")
            core_access(self)
            return conn
        except BaseException:
            conn.close()
            raise

    def close(self) -> None:
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    @property
    def is_durable(self) -> bool:
        """Whether committed rows survive process exit."""
        return not self.is_memory_db

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Commit/rollback and retire file handles on their creating thread."""
        from tldw_chatbook.Backup_Recovery.participants import repository_participant

        operation = (
            nullcontext()
            if self.is_memory_db
            else repository_participant(self).operation()
        )
        with operation:
            conn = self._get_connection()
            try:
                with conn:
                    yield conn
            finally:
                if not self.is_memory_db:
                    conn.close()

    def _initialize_schema(self) -> None:
        # Raw connection: runs under _ensure_schema's lock (TASK-21105).
        # File-backed: one short-lived connection, closed below (:memory:
        # keeps its shared cached connection open). The inner ``with conn``
        # transaction block is load-bearing: _record_schema_version runs
        # bare DML whose implicit transaction it commits -- closing without
        # it would roll the version stamp back.
        conn = self._open_connection()
        try:
            with conn:
                conn.executescript(
                    """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY NOT NULL
                );
                INSERT OR IGNORE INTO schema_version (version) VALUES (5);

                CREATE TABLE IF NOT EXISTS sync_identity_mappings (
                    mapping_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_scope_key TEXT NOT NULL,
                    local_side_key TEXT,
                    remote_side_key TEXT,
                    source_authority TEXT NOT NULL,
                    server_profile_id TEXT,
                    authenticated_principal_id TEXT,
                    workspace_scope TEXT,
                    domain TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    local_entity_id TEXT,
                    remote_entity_id TEXT,
                    mapping_status TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sync_identity_scope
                    ON sync_identity_mappings(source_scope_key, mapping_status, mapping_id);

                CREATE INDEX IF NOT EXISTS idx_sync_identity_local_side
                    ON sync_identity_mappings(local_side_key)
                    WHERE local_side_key IS NOT NULL;

                CREATE INDEX IF NOT EXISTS idx_sync_identity_remote_side
                    ON sync_identity_mappings(remote_side_key)
                    WHERE remote_side_key IS NOT NULL;

                CREATE TABLE IF NOT EXISTS sync_conflict_reports (
                    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conflict_type TEXT NOT NULL,
                    source_scope_key TEXT NOT NULL,
                    local_side_key TEXT,
                    remote_side_key TEXT,
                    domain TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sync_conflict_scope
                    ON sync_conflict_reports(source_scope_key, conflict_id);

                CREATE TABLE IF NOT EXISTS sync_profile_state (
                    source_authority TEXT NOT NULL,
                    server_profile_id TEXT NOT NULL,
                    authenticated_principal_id TEXT NOT NULL,
                    workspace_scope TEXT NOT NULL,
                    profile_mode TEXT NOT NULL DEFAULT 'local_only',
                    device_id TEXT,
                    dataset_id TEXT,
                    dataset_cursors TEXT NOT NULL DEFAULT '{}',
                    capabilities TEXT NOT NULL DEFAULT '{}',
                    dry_run_metadata TEXT NOT NULL DEFAULT '{}',
                    last_error TEXT,
                    last_mirror_report_id INTEGER,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (
                        source_authority,
                        server_profile_id,
                        authenticated_principal_id,
                        workspace_scope
                    )
                );

                CREATE TABLE IF NOT EXISTS remote_pull_cursors (
                    source_scope_key TEXT NOT NULL,
                    remote_collection TEXT NOT NULL,
                    source_authority TEXT NOT NULL,
                    server_profile_id TEXT,
                    authenticated_principal_id TEXT,
                    workspace_scope TEXT,
                    domain TEXT NOT NULL,
                    cursor TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (source_scope_key, remote_collection)
                );

                CREATE TABLE IF NOT EXISTS mirror_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_scope_key TEXT NOT NULL,
                    source_authority TEXT NOT NULL,
                    server_profile_id TEXT,
                    authenticated_principal_id TEXT,
                    workspace_scope TEXT,
                    domain TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    write_enabled INTEGER NOT NULL,
                    report TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS domain_sync_eligibility (
                    domain TEXT PRIMARY KEY,
                    sync_eligible INTEGER NOT NULL,
                    write_enabled INTEGER NOT NULL,
                    reason_codes TEXT NOT NULL,
                    details TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_v2_local_outbox (
                    outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_scope_key TEXT NOT NULL,
                    server_profile_id TEXT NOT NULL,
                    authenticated_principal_id TEXT NOT NULL,
                    workspace_scope TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    client_envelope_id TEXT NOT NULL,
                    envelope TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    accepted_result TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    dispatched_at TEXT,
                    UNIQUE(source_scope_key, dataset_id, client_envelope_id)
                );

                CREATE INDEX IF NOT EXISTS idx_sync_v2_outbox_scope_status
                    ON sync_v2_local_outbox(source_scope_key, dataset_id, status, outbox_id);

                CREATE TABLE IF NOT EXISTS sync_v2_remote_heads (
                    source_scope_key TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    object_id TEXT NOT NULL,
                    server_cursor INTEGER NOT NULL,
                    object_revision INTEGER,
                    payload_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (source_scope_key, dataset_id, domain, object_id)
                );

                CREATE TABLE IF NOT EXISTS sync_v2_source_projection_receipts (
                    source_scope_key TEXT NOT NULL,
                    server_profile_id TEXT NOT NULL,
                    authenticated_principal_id TEXT NOT NULL,
                    workspace_scope TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_entity_id TEXT NOT NULL,
                    source_version INTEGER NOT NULL,
                    source_payload_hash TEXT NOT NULL,
                    client_envelope_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (
                        source_scope_key,
                        dataset_id,
                        domain,
                        source_entity_id,
                        source_version,
                        source_payload_hash
                    ),
                    FOREIGN KEY (
                        source_scope_key, dataset_id, client_envelope_id
                    ) REFERENCES sync_v2_local_outbox (
                        source_scope_key, dataset_id, client_envelope_id
                    ) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sync_v2_conflict_reviews (
                    conflict_review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_scope_key TEXT NOT NULL,
                    server_profile_id TEXT NOT NULL,
                    authenticated_principal_id TEXT NOT NULL,
                    workspace_scope TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_conflict_key TEXT NOT NULL,
                    conflict_kind TEXT NOT NULL,
                    item_label TEXT NOT NULL,
                    cause TEXT NOT NULL,
                    local_summary TEXT NOT NULL,
                    remote_summary TEXT NOT NULL,
                    recovery_options TEXT NOT NULL,
                    resolution_status TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    resolved_at TEXT,
                    UNIQUE(source_scope_key, dataset_id, source_conflict_key)
                );

                CREATE INDEX IF NOT EXISTS idx_sync_v2_conflict_reviews_scope
                    ON sync_v2_conflict_reviews(source_scope_key, dataset_id, resolution_status, conflict_review_id);

                CREATE TABLE IF NOT EXISTS personal_context_link_state (
                    server_profile_id TEXT NOT NULL,
                    authenticated_principal_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    authority_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    integrity_key_id TEXT NOT NULL,
                    key_record_id TEXT NOT NULL,
                    purge_generation INTEGER NOT NULL,
                    bootstrap_cursor TEXT NOT NULL,
                    sync_transport_cursor TEXT NOT NULL,
                    confirmed_cursor TEXT,
                    bootstrap_heads TEXT NOT NULL DEFAULT '{}',
                    expected_heads TEXT NOT NULL DEFAULT '{}',
                    reviewed_lineage TEXT NOT NULL DEFAULT '[]',
                    plan_id TEXT NOT NULL,
                    rebaseline_version INTEGER NOT NULL,
                    attention_code TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (server_profile_id, authenticated_principal_id)
                );
                """
                )
                self._ensure_sync_v2_profile_columns(conn)
                self._ensure_sync_v2_outbox_columns(conn)
                self._ensure_personal_context_link_columns(conn)
                self._record_schema_version(conn)
        finally:
            if not getattr(self, "is_memory_db", False):
                conn.close()

    def record_identity_mapping(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        domain: str,
        entity_type: str,
        local_entity_id: str | None,
        remote_entity_id: str | None,
        mapping_status: str,
        details: Mapping[str, Any] | None = None,
    ) -> SyncIdentityMappingRecord:
        _validate_mapping_status(
            mapping_status=mapping_status,
            local_entity_id=local_entity_id,
            remote_entity_id=remote_entity_id,
        )
        source_scope_key = _source_scope_key(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            entity_type=entity_type,
        )
        local_side_key = _side_key(source_scope_key, "local", local_entity_id)
        remote_side_key = _side_key(source_scope_key, "remote", remote_entity_id)
        now = _utc_now()
        status_to_store = mapping_status

        with self.transaction() as conn:
            conflict_types = self._detect_identity_conflicts(
                conn,
                source_scope_key=source_scope_key,
                local_side_key=local_side_key,
                remote_side_key=remote_side_key,
                remote_entity_id=remote_entity_id,
                local_entity_id=local_entity_id,
            )
            if conflict_types:
                status_to_store = "conflict"

            cursor = conn.execute(
                """
                INSERT INTO sync_identity_mappings (
                    source_scope_key,
                    local_side_key,
                    remote_side_key,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    entity_type,
                    local_entity_id,
                    remote_entity_id,
                    mapping_status,
                    details,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_scope_key,
                    local_side_key,
                    remote_side_key,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    entity_type,
                    local_entity_id,
                    remote_entity_id,
                    status_to_store,
                    _json_dumps(details or {}),
                    now,
                    now,
                ),
            )
            mapping_id = int(cursor.lastrowid)
            for conflict_type in conflict_types:
                conn.execute(
                    """
                    INSERT INTO sync_conflict_reports (
                        conflict_type,
                        source_scope_key,
                        local_side_key,
                        remote_side_key,
                        domain,
                        entity_type,
                        details,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conflict_type,
                        source_scope_key,
                        local_side_key,
                        remote_side_key,
                        domain,
                        entity_type,
                        _json_dumps({"mapping_id": mapping_id}),
                        now,
                    ),
                )
            conn.commit()

        return SyncIdentityMappingRecord(
            mapping_id=mapping_id,
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            entity_type=entity_type,
            local_entity_id=local_entity_id,
            remote_entity_id=remote_entity_id,
            mapping_status=status_to_store,
            source_scope_key=source_scope_key,
            local_side_key=local_side_key,
            remote_side_key=remote_side_key,
            details=details or {},
        )

    def list_identity_mappings(
        self,
        *,
        source_authority: SourceAuthority | None = None,
        server_profile_id: str | None = None,
        authenticated_principal_id: str | None = None,
        workspace_scope: str | None = None,
        domain: str | None = None,
        entity_type: str | None = None,
    ) -> list[SyncIdentityMappingRecord]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM sync_identity_mappings
                WHERE (? IS NULL OR source_authority = ?)
                  AND (? IS NULL OR server_profile_id = ?)
                  AND (? IS NULL OR authenticated_principal_id = ?)
                  AND (? IS NULL OR workspace_scope = ?)
                  AND (? IS NULL OR domain = ?)
                  AND (? IS NULL OR entity_type = ?)
                ORDER BY mapping_id ASC
                """,
                (
                    source_authority,
                    source_authority,
                    server_profile_id,
                    server_profile_id,
                    authenticated_principal_id,
                    authenticated_principal_id,
                    workspace_scope,
                    workspace_scope,
                    domain,
                    domain,
                    entity_type,
                    entity_type,
                ),
            ).fetchall()
        return [self._mapping_from_row(row) for row in rows]

    def list_conflict_reports(
        self,
        *,
        source_authority: SourceAuthority | None | object = _FILTER_UNSET,
        server_profile_id: str | None | object = _FILTER_UNSET,
        authenticated_principal_id: str | None | object = _FILTER_UNSET,
        workspace_scope: str | None | object = _FILTER_UNSET,
        domain: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        limit = _normalize_optional_limit(limit)
        where_clause, params = _conflict_report_filters(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
        )
        with self.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM sync_conflict_reports
                {where_clause}
                ORDER BY conflict_id ASC
                LIMIT COALESCE(?, -1)
                """,
                (*params, limit),
            ).fetchall()
        reports = [dict(row) for row in rows]
        for report in reports:
            report["details"] = json.loads(report["details"])
        return reports

    def count_conflict_reports(
        self,
        *,
        source_authority: SourceAuthority | None | object = _FILTER_UNSET,
        server_profile_id: str | None | object = _FILTER_UNSET,
        authenticated_principal_id: str | None | object = _FILTER_UNSET,
        workspace_scope: str | None | object = _FILTER_UNSET,
        domain: str | None = None,
    ) -> int:
        where_clause, params = _conflict_report_filters(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
        )
        with self.transaction() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS count
                FROM sync_conflict_reports
                {where_clause}
                """,
                params,
            ).fetchone()
        return int(row["count"] if row is not None else 0)

    def set_remote_pull_cursor(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        domain: str,
        remote_collection: str,
        cursor: str | None,
    ) -> RemotePullCursorRecord:
        source_scope_key = _source_scope_key(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            entity_type="*",
        )
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO remote_pull_cursors (
                    source_scope_key,
                    remote_collection,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    cursor,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_scope_key, remote_collection)
                DO UPDATE SET
                    cursor = excluded.cursor,
                    updated_at = excluded.updated_at
                """,
                (
                    source_scope_key,
                    remote_collection,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    cursor,
                    now,
                ),
            )
            conn.commit()
        return self.get_remote_pull_cursor(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            remote_collection=remote_collection,
        )

    def get_remote_pull_cursor(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        domain: str,
        remote_collection: str,
    ) -> RemotePullCursorRecord:
        source_scope_key = _source_scope_key(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            entity_type="*",
        )
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT cursor
                FROM remote_pull_cursors
                WHERE source_scope_key = ? AND remote_collection = ?
                """,
                (source_scope_key, remote_collection),
            ).fetchone()
        return RemotePullCursorRecord(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            remote_collection=remote_collection,
            cursor=row["cursor"] if row is not None else None,
            source_scope_key=source_scope_key,
        )

    def record_mirror_report(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        domain: str,
        report: Mapping[str, Any],
    ) -> dict[str, Any]:
        source_scope_key = _source_scope_key(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
            entity_type="*",
        )
        dry_run = bool(report.get("dry_run", True))
        write_enabled = bool(report.get("write_enabled", False))
        now = _utc_now()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO mirror_reports (
                    source_scope_key,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    dry_run,
                    write_enabled,
                    report,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_scope_key,
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    domain,
                    int(dry_run),
                    int(write_enabled),
                    _json_dumps(report),
                    now,
                ),
            )
            report_id = int(cursor.lastrowid)
            conn.commit()
        return {
            "report_id": report_id,
            "source_scope_key": source_scope_key,
            "domain": domain,
            "dry_run": dry_run,
            "write_enabled": write_enabled,
            "report": dict(report),
            "created_at": now,
        }

    def list_mirror_reports(self, *, domain: str | None = None) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM mirror_reports
                WHERE (? IS NULL OR domain = ?)
                ORDER BY report_id ASC
                """,
                (domain, domain),
            ).fetchall()
        reports = [dict(row) for row in rows]
        for report in reports:
            report["dry_run"] = bool(report["dry_run"])
            report["write_enabled"] = bool(report["write_enabled"])
            report["report"] = json.loads(report["report"])
        return reports

    def get_latest_mirror_report(
        self,
        *,
        source_authority: SourceAuthority | None | object = _FILTER_UNSET,
        server_profile_id: str | None | object = _FILTER_UNSET,
        authenticated_principal_id: str | None | object = _FILTER_UNSET,
        workspace_scope: str | None | object = _FILTER_UNSET,
        domain: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the newest mirror report for a domain without loading full history."""

        where_clause, params = _scoped_column_filters(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
        )
        with self.transaction() as conn:
            row = conn.execute(
                f"""
                SELECT *
                FROM mirror_reports
                {where_clause}
                ORDER BY report_id DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
        if row is None:
            return None
        report = dict(row)
        report["dry_run"] = bool(report["dry_run"])
        report["write_enabled"] = bool(report["write_enabled"])
        report["report"] = json.loads(report["report"])
        return report

    def clear_server_profile_state(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None = None,
    ) -> None:
        if not server_profile_id:
            raise ValueError("server_profile_id is required")
        scoped_params = (
            server_profile_id,
            authenticated_principal_id,
            authenticated_principal_id,
        )

        with self.transaction() as conn:
            conn.execute(
                """
                DELETE FROM sync_conflict_reports
                WHERE source_scope_key IN (
                    SELECT source_scope_key
                    FROM sync_identity_mappings
                    WHERE server_profile_id = ?
                      AND (? IS NULL OR authenticated_principal_id = ?)
                    UNION
                    SELECT source_scope_key
                    FROM remote_pull_cursors
                    WHERE server_profile_id = ?
                      AND (? IS NULL OR authenticated_principal_id = ?)
                    UNION
                    SELECT source_scope_key
                    FROM mirror_reports
                    WHERE server_profile_id = ?
                      AND (? IS NULL OR authenticated_principal_id = ?)
                )
                """,
                scoped_params * 3,
            )
            conn.execute(
                """
                DELETE FROM sync_identity_mappings
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                scoped_params,
            )
            conn.execute(
                """
                DELETE FROM remote_pull_cursors
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                scoped_params,
            )
            conn.execute(
                """
                DELETE FROM mirror_reports
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                scoped_params,
            )
            conn.execute(
                """
                DELETE FROM sync_profile_state
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                (
                    _scope_value(server_profile_id),
                    authenticated_principal_id,
                    _scope_value(authenticated_principal_id),
                ),
            )
            conn.execute(
                """
                DELETE FROM sync_v2_source_projection_receipts
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                (
                    _scope_value(server_profile_id),
                    authenticated_principal_id,
                    _scope_value(authenticated_principal_id),
                ),
            )
            conn.execute(
                """
                DELETE FROM sync_v2_local_outbox
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                (
                    _scope_value(server_profile_id),
                    authenticated_principal_id,
                    _scope_value(authenticated_principal_id),
                ),
            )
            conn.execute(
                """
                DELETE FROM sync_v2_conflict_reviews
                WHERE server_profile_id = ?
                  AND (? IS NULL OR authenticated_principal_id = ?)
                """,
                (
                    _scope_value(server_profile_id),
                    authenticated_principal_id,
                    _scope_value(authenticated_principal_id),
                ),
            )
            conn.commit()

    # TASK-40139 (owner ruling on TASK-40137): after a restore, the reviewed
    # sync-identity step clears the restored server identity for every server
    # profile, so the next sync registers a new device instead of acting as
    # the old one. Counted first, cleared in one transaction.
    _RESTORED_IDENTITY_COUNTS = (
        ("device_ids", "SELECT COUNT(*) FROM sync_profile_state WHERE device_id IS NOT NULL"),
        ("datasets", "SELECT COUNT(*) FROM sync_profile_state "
         "WHERE dataset_id IS NOT NULL OR dataset_cursors != '{}'"),
        ("pull_cursors", "SELECT COUNT(*) FROM remote_pull_cursors"),
        ("remote_heads", "SELECT COUNT(*) FROM sync_v2_remote_heads"),
        ("personal_context_links", "SELECT COUNT(*) FROM personal_context_link_state"),
        ("pending_outbox", "SELECT COUNT(*) FROM sync_v2_local_outbox "
         "WHERE status IN ('pending', 'dispatched')"),
        # Saved Prepare results, including the Notes organization client
        # profile id the old device registered (review r14pccB).
        ("prepare_results", "SELECT COUNT(*) FROM sync_profile_state "
         "WHERE dry_run_metadata != '{}'"),
    )

    @classmethod
    def _identity_counts_on(cls, conn: sqlite3.Connection) -> dict[str, int]:
        return {
            name: int(conn.execute(sql).fetchone()[0])
            for name, sql in cls._RESTORED_IDENTITY_COUNTS
        }

    def restored_identity_counts(self) -> dict[str, int]:
        """What ``clear_restored_identity`` removes, for the user to see first."""
        with self.transaction() as conn:
            return self._identity_counts_on(conn)

    def clear_restored_identity(
        self, *, expected: Mapping[str, int] | None = None
    ) -> None:
        """Clear device ids, dataset bindings and cursors, saved Prepare results,
        pull cursors, remote heads, Personal Context link state and the unsent
        outbox; Notes and Chat share these rows when no workspace is active.

        With ``expected``, the counts the user saw are compared inside the same
        write transaction, so nothing changes between the check and the clear.
        """
        with self.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if expected is not None and self._identity_counts_on(conn) != dict(expected):
                raise ValueError("sync_identity_counts_changed")
            conn.execute(
                "UPDATE sync_profile_state SET device_id = NULL, dataset_id = NULL, "
                "dataset_cursors = '{}', dry_run_metadata = '{}', updated_at = ?",
                (_utc_now(),),
            )
            for table in (
                "remote_pull_cursors",
                "sync_v2_remote_heads",
                "personal_context_link_state",
            ):
                conn.execute(f"DELETE FROM {table}")  # nosec B608 - fixed names
            # Receipts of unsent envelopes go too, so those changes queue again.
            conn.execute(
                "DELETE FROM sync_v2_source_projection_receipts WHERE EXISTS ("
                "SELECT 1 FROM sync_v2_local_outbox o "
                "WHERE o.source_scope_key = sync_v2_source_projection_receipts.source_scope_key "
                "AND o.dataset_id = sync_v2_source_projection_receipts.dataset_id "
                "AND o.client_envelope_id = sync_v2_source_projection_receipts.client_envelope_id "
                "AND o.status IN ('pending', 'dispatched'))"
            )
            conn.execute(
                "DELETE FROM sync_v2_local_outbox WHERE status IN ('pending', 'dispatched')"
            )

    def clear_personal_context_link_state(self) -> int:
        """Forget every restored Personal Context link (TASK-40139 AC#2)."""
        with self.transaction() as conn:
            return conn.execute("DELETE FROM personal_context_link_state").rowcount

    def enqueue_sync_v2_outbox_envelope(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        envelope: SyncV2Envelope | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a client envelope until a local-first sync push accepts it."""
        parsed = self._parse_outbox_envelope(envelope)
        if parsed.dataset_id != dataset_id:
            raise ValueError("outbox envelope dataset_id must match dataset_id")
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            return self._enqueue_sync_v2_outbox_in_transaction(
                conn,
                source_scope_key=source_scope_key,
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                dataset_id=dataset_id,
                parsed=parsed,
            )

    def enqueue_sync_v2_outbox_envelope_with_source_receipt(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        envelope: SyncV2Envelope | Mapping[str, Any],
        source_entity_id: str,
        source_version: int,
        source_payload_hash: str,
        supersede_object_history: bool = False,
    ) -> dict[str, Any]:
        """Atomically persist an envelope and its exact source projection receipt."""
        if type(supersede_object_history) is not bool:
            raise ValueError("supersede_object_history must be a boolean")
        parsed = self._parse_outbox_envelope(envelope)
        if parsed.dataset_id != dataset_id:
            raise ValueError("outbox envelope dataset_id must match dataset_id")
        if supersede_object_history and parsed.operation not in {"delete", "tombstone"}:
            raise ValueError("only a tombstone may supersede object history")
        if (
            parsed.payload_hash != source_payload_hash
            or parsed.object_id != source_entity_id
            or type(source_version) is not int
            or source_version < 1
        ):
            raise ValueError("source projection proof does not match envelope")
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        now = _utc_now()
        with self.transaction() as conn:
            outbox_entry = self._enqueue_sync_v2_outbox_in_transaction(
                conn,
                source_scope_key=source_scope_key,
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                dataset_id=dataset_id,
                parsed=parsed,
            )
            conn.execute(
                """
                INSERT INTO sync_v2_source_projection_receipts (
                    source_scope_key, server_profile_id,
                    authenticated_principal_id, workspace_scope, dataset_id,
                    domain, source_entity_id, source_version,
                    source_payload_hash, client_envelope_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (
                    source_scope_key, dataset_id, domain, source_entity_id,
                    source_version, source_payload_hash
                ) DO NOTHING
                """,
                (
                    source_scope_key,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    dataset_id,
                    parsed.domain,
                    source_entity_id,
                    source_version,
                    source_payload_hash,
                    parsed.client_envelope_id,
                    now,
                ),
            )
            row = conn.execute(
                """
                SELECT * FROM sync_v2_source_projection_receipts
                WHERE source_scope_key = ? AND dataset_id = ? AND domain = ?
                  AND source_entity_id = ? AND source_version = ?
                  AND source_payload_hash = ?
                """,
                (
                    source_scope_key,
                    dataset_id,
                    parsed.domain,
                    source_entity_id,
                    source_version,
                    source_payload_hash,
                ),
            ).fetchone()
            if row is None or row["client_envelope_id"] != parsed.client_envelope_id:
                raise RuntimeError("source projection receipt conflict")
            if supersede_object_history:
                conn.execute(
                    """
                    DELETE FROM sync_v2_local_outbox
                     WHERE source_scope_key = ? AND dataset_id = ? AND domain = ?
                       AND client_envelope_id != ?
                       AND json_extract(envelope, '$.object_id') = ?
                    """,
                    (
                        source_scope_key,
                        dataset_id,
                        parsed.domain,
                        parsed.client_envelope_id,
                        parsed.object_id,
                    ),
                )
            receipt = self._source_projection_receipt_from_row(row)
        return {"outbox_entry": outbox_entry, "receipt": receipt}

    def get_sync_v2_source_projection_receipt(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domain: str,
        source_entity_id: str,
        source_version: int,
        source_payload_hash: str,
    ) -> dict[str, Any] | None:
        """Return a scoped receipt only while its exact outbox row exists."""
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT receipt.*
                  FROM sync_v2_source_projection_receipts AS receipt
                  JOIN sync_v2_local_outbox AS outbox
                    ON outbox.source_scope_key = receipt.source_scope_key
                   AND outbox.dataset_id = receipt.dataset_id
                   AND outbox.client_envelope_id = receipt.client_envelope_id
                   AND outbox.domain = receipt.domain
                 WHERE receipt.source_scope_key = ?
                   AND receipt.server_profile_id = ?
                   AND receipt.authenticated_principal_id = ?
                   AND receipt.workspace_scope = ?
                   AND receipt.dataset_id = ? AND receipt.domain = ?
                   AND receipt.source_entity_id = ?
                   AND receipt.source_version = ?
                   AND receipt.source_payload_hash = ?
                """,
                (
                    source_scope_key,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    dataset_id,
                    domain,
                    source_entity_id,
                    source_version,
                    source_payload_hash,
                ),
            ).fetchone()
        return None if row is None else self._source_projection_receipt_from_row(row)

    def list_pending_sync_v2_outbox_envelopes(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domains: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return self.list_sync_v2_outbox_entries(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=dataset_id,
            status="pending",
            domains=domains,
        )

    def clear_pending_personal_context_outbox(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        device_id: str,
    ) -> int:
        """Remove only stale, unaccepted PC copies for one reviewed device binding."""

        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        removed = 0
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT outbox_id, envelope FROM sync_v2_local_outbox "
                "WHERE source_scope_key = ? AND dataset_id = ? "
                "AND status = 'pending' AND domain LIKE 'personal_context.%' "
                "ORDER BY outbox_id",
                (source_scope_key, dataset_id),
            ).fetchall()
            for row in rows:
                envelope = self._parse_outbox_envelope(json.loads(row["envelope"]))
                if envelope.device_id != device_id:
                    continue
                removed += conn.execute(
                    "DELETE FROM sync_v2_local_outbox WHERE outbox_id = ? "
                    "AND status = 'pending'",
                    (int(row["outbox_id"]),),
                ).rowcount
        return removed

    #: PR #3423 re-review 3 (m-3): the JSON path of the payload the push's
    #: purge guard reads (``LocalFirstSyncService._guarded_payload``) --
    #: ``$.payload`` when it is a non-empty object, else ``$.payload_clear``
    #: -- so the heal below drops exactly the link upserts the guard holds.
    _GUARDED_PAYLOAD_PATH_SQL = (
        "(CASE WHEN json_type(envelope, '$.payload') = 'object' "
        "AND json_extract(envelope, '$.payload') <> '{}' "
        "THEN '$.payload' ELSE '$.payload_clear' END)"
    )

    def discard_sync_v2_note_history(self, note_id: str) -> int:
        """Drop a note deleted for good from the outbox, keeping its tombstones.

        TASK-34000.29 (review R0, m-2). The rule this repository already
        states for object history -- only a tombstone may supersede it
        (``enqueue_sync_v2_outbox_envelope_with_source_receipt``): every
        envelope for the note's object in the Notes domains, in any source
        scope and any status, is deleted except its delete/tombstone
        envelopes. A queued upsert -- the note's title and text, encrypted
        or clear -- is never pushed after a purge, while a pending
        server-side delete still propagates. Source projection receipts go
        with their rows (``ON DELETE CASCADE``).

        PR #3423 Qodo 2: the same for the note's organization LINKS -- a
        ``notes.folder_link`` or note-subject ``notes.keyword_link`` upsert
        the organization drain already copied here is deleted, so no link to
        a note the server will not get is pushed; a link tombstone stays,
        as the note's own delete does. The link is read from the payload the
        push guard reads (``_GUARDED_PAYLOAD_PATH_SQL``, re-review 3 m-3).

        Args:
            note_id: The note just deleted for good.

        Returns:
            The number of outbox rows deleted.
        """
        with self.transaction() as conn:
            notes = conn.execute(
                "DELETE FROM sync_v2_local_outbox WHERE domain IN ('notes', 'notes.note') "
                "AND json_extract(envelope, '$.object_id') = ? "
                "AND json_extract(envelope, '$.operation') NOT IN ('delete', 'tombstone')",
                (str(note_id),),
            ).rowcount
            path = self._GUARDED_PAYLOAD_PATH_SQL
            links = conn.execute(
                "DELETE FROM sync_v2_local_outbox "
                "WHERE domain IN ('notes.folder_link', 'notes.keyword_link') "
                "AND json_extract(envelope, '$.operation') = 'upsert' "
                "AND (CASE WHEN domain = 'notes.folder_link' "
                f"THEN json_extract(envelope, {path} || '.note_id') "
                f"WHEN json_extract(envelope, {path} || '.subject_type') = 'note' "
                f"THEN json_extract(envelope, {path} || '.subject_id') END) = ?",
                (str(note_id),),
            ).rowcount
            return notes + links

    def discard_confirmed_note_history(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str,
        workspace_scope: str | None,
        dataset_id: str,
        note_ids: list[str],
    ) -> None:
        """Scrub a terminal owner's queued mutations and recoverable conflict copies."""
        if not note_ids:
            return
        key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        ids = json.dumps(note_ids)
        payload = self._GUARDED_PAYLOAD_PATH_SQL
        # Identity and dataset constrain every deletion. A different enrolled account
        # may have authored an unrelated Note under exactly the same wire identity.
        selected = f"""SELECT client_envelope_id FROM sync_v2_local_outbox
            WHERE source_scope_key=? AND dataset_id=? AND CASE
            WHEN domain IN ('notes','notes.note') THEN
                COALESCE(json_extract(envelope,'$.object_id'),json_extract(envelope,'$.entity_id'))
            WHEN domain='notes.folder_link' THEN json_extract(envelope,{payload} || '.note_id')
            WHEN domain='notes.keyword_link' AND json_extract(envelope,{payload} || '.subject_type')='note'
                THEN json_extract(envelope,{payload} || '.subject_id')
            WHEN domain='attachment.ref' AND json_extract(envelope,'$.adapter_version')=2
                AND json_extract(envelope,{payload} || '.parent_domain')='notes.note'
                AND json_extract(envelope,{payload} || '.parent_object_id')=json_extract(envelope,'$.parent_id')
                THEN json_extract(envelope,'$.parent_id')
            END IN (SELECT value FROM json_each(?))"""  # nosec B608 - only a fixed JSON path expression is interpolated
        with self.transaction() as conn:
            conn.execute(
                f"""DELETE FROM sync_v2_conflict_reviews WHERE source_scope_key=? AND dataset_id=?
                    AND (source_conflict_key IN ({selected}) OR (domain IN ('notes','notes.note') AND
                    (json_extract(details,'$.object_id') IN (SELECT value FROM json_each(?))
                     OR json_extract(details,'$.entity_id') IN (SELECT value FROM json_each(?)))))""",  # nosec B608 - selected is a fixed query, all identifiers are bound
                (key, dataset_id, key, dataset_id, ids, ids, ids),
            )
            conn.execute(
                f"""DELETE FROM sync_v2_remote_heads WHERE source_scope_key=? AND dataset_id=? AND (
                    (domain IN ('notes','notes.note') AND object_id IN (SELECT value FROM json_each(?)))
                    OR (domain,object_id) IN (SELECT domain,json_extract(envelope,'$.object_id')
                        FROM sync_v2_local_outbox WHERE source_scope_key=? AND dataset_id=?
                        AND client_envelope_id IN ({selected})))""",  # nosec B608 - fixed subquery with bound values
                (key, dataset_id, ids, key, dataset_id, key, dataset_id, ids),
            )
            conn.execute(
                f"""DELETE FROM sync_v2_local_outbox WHERE source_scope_key=? AND dataset_id=?
                    AND client_envelope_id IN ({selected})""",  # nosec B608 - fixed subquery with bound values
                (key, dataset_id, key, dataset_id, ids),
            )

    def sync_v2_note_ids_on_server(self, note_ids: list[str]) -> set[str]:
        """Which of ``note_ids`` a sync server has accepted a copy of.

        TASK-34000.29 (review R0, m-9): Delete forever removes a note from
        this device only, and its confirm says the server copy stays for
        these notes. A remote head is recorded when the server accepts an
        envelope for the object (``mark_sync_v2_outbox_push_results``), in
        any source scope. One statement for a Trash page.

        Args:
            note_ids: Note ids from one Trash page.

        Returns:
            The ids with a Notes-domain remote head.
        """
        ids = sorted({str(note_id) for note_id in note_ids})
        if not ids:
            return set()
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT DISTINCT object_id FROM sync_v2_remote_heads "
                "WHERE domain IN ('notes', 'notes.note') "
                "AND object_id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def get_sync_v2_outbox_entry(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        client_envelope_id: str,
    ) -> dict[str, Any] | None:
        """Return one exact durable destination row for crash recovery."""

        entries = self.list_sync_v2_outbox_entries(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=dataset_id,
            client_envelope_ids=[client_envelope_id],
        )
        return entries[0] if entries else None

    def has_pending_sync_v2_object(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domain: str,
        object_id: str,
        exclude_client_envelope_id: str | None = None,
    ) -> bool:
        """Return whether an earlier envelope for one object still awaits push."""

        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT client_envelope_id, envelope FROM sync_v2_local_outbox "
                "WHERE source_scope_key = ? AND dataset_id = ? AND domain = ? "
                "AND status = 'pending' ORDER BY outbox_id",
                (source_scope_key, dataset_id, domain),
            ).fetchall()
        for row in rows:
            if row["client_envelope_id"] == exclude_client_envelope_id:
                continue
            envelope = json.loads(row["envelope"])
            if envelope.get("object_id") == object_id:
                return True
        return False

    def get_sync_v2_remote_head(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domain: str,
        object_id: str,
    ) -> dict[str, Any] | None:
        """Return content-free CAS metadata for the last accepted object head."""

        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT server_cursor, object_revision, payload_hash "
                "FROM sync_v2_remote_heads WHERE source_scope_key = ? "
                "AND dataset_id = ? AND domain = ? AND object_id = ?",
                (source_scope_key, dataset_id, domain, object_id),
            ).fetchone()
        return None if row is None else dict(row)

    def record_sync_v2_remote_head(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domain: str,
        object_id: str,
        server_cursor: int,
        object_revision: int | None,
        payload_hash: str,
    ) -> None:
        """Persist only the remote CAS tuple after successful apply or push."""

        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            self._record_sync_v2_remote_head_in_transaction(
                conn,
                source_scope_key=source_scope_key,
                dataset_id=dataset_id,
                domain=domain,
                object_id=object_id,
                server_cursor=server_cursor,
                object_revision=object_revision,
                payload_hash=payload_hash,
            )

    def list_sync_v2_outbox_entries(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        status: str | None = None,
        domains: list[str] | None = None,
        client_envelope_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if status is not None and status not in _SYNC_V2_OUTBOX_STATUSES:
            allowed = ", ".join(sorted(_SYNC_V2_OUTBOX_STATUSES))
            raise ValueError(f"status must be one of: {allowed}")
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM sync_v2_local_outbox
                WHERE source_scope_key = ?
                  AND dataset_id = ?
                  AND (? IS NULL OR status = ?)
                ORDER BY outbox_id ASC
                """,
                (source_scope_key, dataset_id, status, status),
            ).fetchall()
        entries = [self._outbox_from_row(row) for row in rows]
        if domains:
            domain_set = set(domains)
            entries = [entry for entry in entries if entry["domain"] in domain_set]
        if client_envelope_ids:
            envelope_id_set = set(client_envelope_ids)
            entries = [
                entry
                for entry in entries
                if entry["client_envelope_id"] in envelope_id_set
            ]
        return entries

    def mark_sync_v2_outbox_push_results(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        accepted: list[Mapping[str, Any]],
        rejected: list[Mapping[str, Any]],
        conflicts: list[Mapping[str, Any]],
    ) -> dict[str, int]:
        """Update pending outbox entries from a Sync v2 push response."""

        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        accepted_by_id: dict[str, dict[str, Any]] = {}
        for item in accepted:
            client_envelope_id = item.get("client_envelope_id")
            if not client_envelope_id:
                continue
            result: dict[str, Any] = {"client_envelope_id": str(client_envelope_id)}
            server_cursor = item.get("server_cursor")
            if server_cursor is None:
                server_cursor = item.get("server_sequence")
            if server_cursor is not None:
                result["server_cursor"] = server_cursor
            if item.get("object_revision") is not None:
                result["object_revision"] = item["object_revision"]
            for field in (
                "apply_status",
                "apply_error_code",
                "apply_error_message",
            ):
                if item.get(field) is not None:
                    result[field] = item[field]
            accepted_by_id[str(client_envelope_id)] = result
        failure_by_id: dict[str, dict[str, Any]] = {}
        for item in rejected:
            client_envelope_id = item.get("client_envelope_id")
            if client_envelope_id:
                failure_by_id[str(client_envelope_id)] = dict(item)
        for item in conflicts:
            client_envelope_id = item.get("client_envelope_id")
            if client_envelope_id:
                failure = {"error_code": "conflict", **dict(item)}
                failure_by_id[str(client_envelope_id)] = failure

        now = _utc_now()
        dispatched = 0
        retained = 0
        with self.transaction() as conn:
            for client_envelope_id, accepted_result in sorted(accepted_by_id.items()):
                existing = conn.execute(
                    "SELECT domain, envelope FROM sync_v2_local_outbox "
                    "WHERE source_scope_key = ? AND dataset_id = ? "
                    "AND client_envelope_id = ? AND status = 'pending'",
                    (source_scope_key, dataset_id, client_envelope_id),
                ).fetchone()
                organization_result = (
                    existing is not None
                    and str(existing["domain"]) in NOTES_ORGANIZATION_DOMAINS
                )
                if (
                    organization_result
                    and accepted_result.get("apply_status") == "superseded"
                ):
                    terminal_error = {
                        "error_code": "notes_organization_superseded",
                        "message": (
                            "server superseded the intent without proving object state"
                        ),
                        "retryable": False,
                        "review_required": True,
                    }
                    cursor = conn.execute(
                        """
                        UPDATE sync_v2_local_outbox
                        SET status = 'dispatched',
                            attempt_count = attempt_count + 1,
                            last_error = ?,
                            accepted_result = ?,
                            updated_at = ?,
                            dispatched_at = ?
                        WHERE source_scope_key = ?
                          AND dataset_id = ?
                          AND client_envelope_id = ?
                          AND status = 'pending'
                        """,
                        (
                            _json_dumps(terminal_error),
                            _json_dumps(accepted_result),
                            now,
                            now,
                            source_scope_key,
                            dataset_id,
                            client_envelope_id,
                        ),
                    )
                    dispatched += cursor.rowcount
                    continue
                organization_retry = (
                    organization_result
                    and accepted_result.get("apply_status") != "applied"
                )
                if organization_retry:
                    cursor = conn.execute(
                        """
                        UPDATE sync_v2_local_outbox
                        SET status = 'pending',
                            attempt_count = attempt_count + 1,
                            last_error = ?,
                            accepted_result = ?,
                            updated_at = ?
                        WHERE source_scope_key = ?
                          AND dataset_id = ?
                          AND client_envelope_id = ?
                          AND status = 'pending'
                        """,
                        (
                            _json_dumps(accepted_result),
                            _json_dumps(accepted_result),
                            now,
                            source_scope_key,
                            dataset_id,
                            client_envelope_id,
                        ),
                    )
                    retained += cursor.rowcount
                    continue
                server_cursor = accepted_result.get("server_cursor")
                if existing is not None and server_cursor is not None:
                    envelope = self._parse_outbox_envelope(
                        json.loads(existing["envelope"])
                    )
                    object_revision = accepted_result.get("object_revision")
                    stamped = envelope.model_copy(
                        update={
                            "server_cursor": int(server_cursor),
                            "server_sequence": int(server_cursor),
                            "object_revision": (
                                envelope.object_revision
                                if object_revision is None
                                else int(object_revision)
                            ),
                        }
                    )
                    conn.execute(
                        "UPDATE sync_v2_local_outbox SET envelope = ? "
                        "WHERE source_scope_key = ? AND dataset_id = ? "
                        "AND client_envelope_id = ?",
                        (
                            stamped.model_dump_json(),
                            source_scope_key,
                            dataset_id,
                            client_envelope_id,
                        ),
                    )
                    self._record_sync_v2_remote_head_in_transaction(
                        conn,
                        source_scope_key=source_scope_key,
                        dataset_id=dataset_id,
                        domain=stamped.domain,
                        object_id=str(stamped.object_id),
                        server_cursor=int(server_cursor),
                        object_revision=stamped.object_revision,
                        payload_hash=stamped.payload_hash,
                    )
                cursor = conn.execute(
                    """
                    UPDATE sync_v2_local_outbox
                    SET status = 'dispatched',
                        attempt_count = attempt_count + 1,
                        last_error = NULL,
                        accepted_result = ?,
                        updated_at = ?,
                        dispatched_at = ?
                    WHERE source_scope_key = ?
                      AND dataset_id = ?
                      AND client_envelope_id = ?
                      AND status = 'pending'
                    """,
                    (
                        _json_dumps(accepted_result),
                        now,
                        now,
                        source_scope_key,
                        dataset_id,
                        client_envelope_id,
                    ),
                )
                dispatched += cursor.rowcount
            for client_envelope_id, failure in sorted(failure_by_id.items()):
                cursor = conn.execute(
                    """
                    UPDATE sync_v2_local_outbox
                    SET status = 'pending',
                        attempt_count = attempt_count + 1,
                        last_error = ?,
                        updated_at = ?
                    WHERE source_scope_key = ?
                      AND dataset_id = ?
                      AND client_envelope_id = ?
                      AND status = 'pending'
                    """,
                    (
                        _json_dumps(failure),
                        now,
                        source_scope_key,
                        dataset_id,
                        client_envelope_id,
                    ),
                )
                retained += cursor.rowcount
            conn.commit()
        return {"dispatched": dispatched, "retained": retained}

    @staticmethod
    def _record_sync_v2_remote_head_in_transaction(
        conn: sqlite3.Connection,
        *,
        source_scope_key: str,
        dataset_id: str,
        domain: str,
        object_id: str,
        server_cursor: int,
        object_revision: int | None,
        payload_hash: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO sync_v2_remote_heads (
                source_scope_key, dataset_id, domain, object_id,
                server_cursor, object_revision, payload_hash, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_scope_key, dataset_id, domain, object_id)
            DO UPDATE SET
                server_cursor = excluded.server_cursor,
                object_revision = excluded.object_revision,
                payload_hash = excluded.payload_hash,
                updated_at = excluded.updated_at
            WHERE excluded.server_cursor >= sync_v2_remote_heads.server_cursor
            """,
            (
                source_scope_key,
                dataset_id,
                domain,
                object_id,
                server_cursor,
                object_revision,
                payload_hash,
                _utc_now(),
            ),
        )

    def record_sync_v2_conflict_review(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domain: str,
        item_label: str,
        cause: str,
        local_summary: str,
        remote_summary: str,
        source_conflict_key: str,
        conflict_kind: str,
        recovery_options: Mapping[str, str],
        details: Mapping[str, Any] | None = None,
        resolution_status: str = "open",
    ) -> dict[str, Any]:
        """Persist or update a user-facing Sync v2 conflict review row."""

        if resolution_status not in _SYNC_V2_CONFLICT_RESOLUTION_STATUSES:
            allowed = ", ".join(sorted(_SYNC_V2_CONFLICT_RESOLUTION_STATUSES))
            raise ValueError(f"resolution_status must be one of: {allowed}")
        if not dataset_id:
            raise ValueError("dataset_id is required")
        for field_name, value in (
            ("domain", domain),
            ("item_label", item_label),
            ("cause", cause),
            ("local_summary", local_summary),
            ("remote_summary", remote_summary),
            ("source_conflict_key", source_conflict_key),
            ("conflict_kind", conflict_kind),
        ):
            if not str(value or "").strip():
                raise ValueError(f"{field_name} is required")
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sync_v2_conflict_reviews (
                    source_scope_key,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    dataset_id,
                    domain,
                    source_conflict_key,
                    conflict_kind,
                    item_label,
                    cause,
                    local_summary,
                    remote_summary,
                    recovery_options,
                    resolution_status,
                    details,
                    created_at,
                    updated_at,
                    resolved_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT(source_scope_key, dataset_id, source_conflict_key)
                DO UPDATE SET
                    domain = excluded.domain,
                    conflict_kind = excluded.conflict_kind,
                    item_label = excluded.item_label,
                    cause = excluded.cause,
                    local_summary = excluded.local_summary,
                    remote_summary = excluded.remote_summary,
                    recovery_options = excluded.recovery_options,
                    resolution_status = excluded.resolution_status,
                    details = excluded.details,
                    updated_at = excluded.updated_at,
                    resolved_at = CASE
                        WHEN excluded.resolution_status = 'open' THEN NULL
                        ELSE excluded.updated_at
                    END
                """,
                (
                    source_scope_key,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    dataset_id,
                    domain,
                    source_conflict_key,
                    conflict_kind,
                    item_label,
                    cause,
                    local_summary,
                    remote_summary,
                    _json_dumps(dict(recovery_options)),
                    resolution_status,
                    _json_dumps(dict(details or {})),
                    now,
                    now,
                ),
            )
            conn.commit()
        rows = self.list_sync_v2_conflict_reviews(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            dataset_id=dataset_id,
            source_conflict_key=source_conflict_key,
        )
        if not rows:
            raise RuntimeError("failed to persist Sync v2 conflict review")
        return rows[0]

    def list_sync_v2_conflict_reviews(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        domains: list[str] | None = None,
        source_conflict_key: str | None = None,
        resolution_status: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return durable Sync v2 conflict review rows for one profile dataset."""

        if (
            resolution_status is not None
            and resolution_status not in _SYNC_V2_CONFLICT_RESOLUTION_STATUSES
        ):
            allowed = ", ".join(sorted(_SYNC_V2_CONFLICT_RESOLUTION_STATUSES))
            raise ValueError(f"resolution_status must be one of: {allowed}")
        limit = (
            _normalize_optional_limit(limit) or SYNC_V2_CONFLICT_REVIEW_DEFAULT_LIMIT
        )
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        domain_values = tuple(
            dict.fromkeys(str(domain) for domain in domains or () if str(domain))
        )
        domain_clause = ""
        params: list[Any] = [
            source_scope_key,
            dataset_id,
            source_conflict_key,
            source_conflict_key,
            resolution_status,
            resolution_status,
        ]
        if domain_values:
            placeholders = ", ".join("?" for _ in domain_values)
            domain_clause = f" AND domain IN ({placeholders})"
            params.extend(domain_values)
        params.append(limit)
        with self.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM sync_v2_conflict_reviews
                WHERE source_scope_key = ?
                  AND dataset_id = ?
                  AND (? IS NULL OR source_conflict_key = ?)
                  AND (? IS NULL OR resolution_status = ?)
                  {domain_clause}
                ORDER BY conflict_review_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [self._sync_v2_conflict_review_from_row(row) for row in rows]

    def set_sync_profile_state(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        last_mirror_report_id: int | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sync_profile_state (
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    last_error,
                    last_mirror_report_id,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope
                )
                DO UPDATE SET
                    last_error = excluded.last_error,
                    last_mirror_report_id = excluded.last_mirror_report_id,
                    updated_at = excluded.updated_at
                """,
                (
                    source_authority,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    last_error,
                    last_mirror_report_id,
                    now,
                ),
            )
            conn.commit()
        state = self.get_sync_profile_state(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if state is None:
            raise RuntimeError("failed to persist sync profile state")
        return state

    def get_sync_profile_state(
        self,
        *,
        source_authority: SourceAuthority,
        server_profile_id: str | None,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM sync_profile_state
                WHERE source_authority = ?
                  AND server_profile_id = ?
                  AND authenticated_principal_id = ?
                  AND workspace_scope = ?
                """,
                (
                    source_authority,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                ),
            ).fetchone()
        if row is None:
            return None
        return {
            "source_authority": row["source_authority"],
            "server_profile_id": _restore_scope_value(row["server_profile_id"]),
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "workspace_scope": _restore_scope_value(row["workspace_scope"]),
            "last_error": row["last_error"],
            "last_mirror_report_id": row["last_mirror_report_id"],
            "updated_at": row["updated_at"],
        }

    def set_sync_v2_profile_state(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        profile_mode: str,
        device_id: str | None,
        dataset_id: str | None,
        dataset_cursors: Mapping[str, str | int] | None = None,
        capabilities: Mapping[str, Any] | None = None,
        dry_run_metadata: Mapping[str, Any] | None = None,
        last_error: str | None = None,
        last_mirror_report_id: int | None = None,
    ) -> dict[str, Any]:
        """Persist Sync v2 profile metadata without enabling content mutation."""

        if not server_profile_id:
            raise ValueError("server_profile_id is required")
        if profile_mode not in _SYNC_V2_PROFILE_MODES:
            allowed = ", ".join(sorted(_SYNC_V2_PROFILE_MODES))
            raise ValueError(f"profile_mode must be one of: {allowed}")
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sync_profile_state (
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope,
                    profile_mode,
                    device_id,
                    dataset_id,
                    dataset_cursors,
                    capabilities,
                    dry_run_metadata,
                    last_error,
                    last_mirror_report_id,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    source_authority,
                    server_profile_id,
                    authenticated_principal_id,
                    workspace_scope
                )
                DO UPDATE SET
                    profile_mode = excluded.profile_mode,
                    device_id = excluded.device_id,
                    dataset_id = excluded.dataset_id,
                    dataset_cursors = excluded.dataset_cursors,
                    capabilities = excluded.capabilities,
                    dry_run_metadata = excluded.dry_run_metadata,
                    last_error = excluded.last_error,
                    last_mirror_report_id = excluded.last_mirror_report_id,
                    updated_at = excluded.updated_at
                """,
                (
                    "server",
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    profile_mode,
                    device_id,
                    dataset_id,
                    _json_dumps(dict(dataset_cursors or {})),
                    _json_dumps(dict(capabilities or {})),
                    _json_dumps(dict(dry_run_metadata or {})),
                    last_error,
                    last_mirror_report_id,
                    now,
                ),
            )
            conn.commit()
        state = self.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if state is None:
            raise RuntimeError("failed to persist Sync v2 profile state")
        return state

    def reserve_sync_v2_enrollment_device(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        profile_mode: str,
        proposed_device_id: str,
    ) -> str | None:
        """Keep one device ID across enrollment attempts without creating a dataset."""
        if profile_mode not in _SYNC_V2_PROFILE_MODES:
            raise ValueError("Invalid Sync v2 profile mode")
        with self.transaction() as conn:
            row = conn.execute(
                """
                INSERT INTO sync_profile_state (
                    source_authority, server_profile_id, authenticated_principal_id,
                    workspace_scope, profile_mode, device_id, updated_at
                )
                VALUES ('server', ?, ?, ?, ?, ?, ?)
                ON CONFLICT (
                    source_authority, server_profile_id, authenticated_principal_id,
                    workspace_scope
                )
                DO UPDATE SET device_id = COALESCE(sync_profile_state.device_id, excluded.device_id)
                WHERE sync_profile_state.dataset_id IS NULL
                RETURNING device_id
                """,
                (
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    profile_mode,
                    proposed_device_id,
                    _utc_now(),
                ),
            ).fetchone()
            conn.commit()
        return row["device_id"] if row is not None else None

    def finish_sync_v2_enrollment(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        profile_mode: str,
        device_id: str,
        dataset_id: str,
        capabilities: Mapping[str, Any],
        dry_run_metadata: Mapping[str, Any],
    ) -> bool:
        """Record enrollment only while the reserved device has no dataset."""
        with self.transaction() as conn:
            updated = conn.execute(
                """
                UPDATE sync_profile_state
                SET profile_mode = ?, dataset_id = ?, capabilities = ?,
                    dry_run_metadata = json_patch(dry_run_metadata, ?), updated_at = ?
                WHERE source_authority = 'server'
                  AND server_profile_id = ?
                  AND authenticated_principal_id = ?
                  AND workspace_scope = ?
                  AND device_id = ?
                  AND dataset_id IS NULL
                """,
                (
                    profile_mode,
                    dataset_id,
                    _json_dumps(dict(capabilities)),
                    _json_dumps(dict(dry_run_metadata)),
                    _utc_now(),
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    device_id,
                ),
            ).rowcount
            conn.commit()
        return updated == 1

    def update_notes_organization_profile(
        self,
        enrollment: Mapping[str, Any],
        *,
        bootstrap_identity: str,
        dataset: Mapping[str, Any] | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> str:
        """Record organization metadata on the observed enrollment, preserving a matching Notes owner."""
        prior = enrollment["dataset_id"]
        target = dataset["dataset_id"] if dataset is not None else prior
        verified = (
            {"encryption_policy": dataset["encryption_policy"]}
            if dataset is not None
            else {}
        )
        with self.transaction() as conn:
            row = conn.execute(
                """UPDATE sync_profile_state
                   SET dry_run_metadata=json_insert(json_patch(dry_run_metadata,?),
                           '$.notes_organization_bootstrap_identity',?),
                       capabilities=coalesce(?,capabilities),
                       last_error=CASE WHEN ? THEN NULL ELSE last_error END,
                       dataset_cursors=CASE WHEN dataset_id IS NULL OR dataset_id IS ?
                                            THEN dataset_cursors ELSE '{}' END,
                       updated_at=CASE WHEN dataset_id IS ? THEN updated_at ELSE ? END,
                       dataset_id=?
                   WHERE source_authority='server' AND server_profile_id=? AND authenticated_principal_id=?
                     AND workspace_scope=? AND device_id=? AND dataset_id IS ? AND updated_at=?
                     AND (json_extract(dry_run_metadata,'$.manual_database_notes') IS NULL OR
                         (dataset_id=? AND json_extract(dry_run_metadata,'$.manual_database_notes.dataset_id')=?
                          AND json_extract(dry_run_metadata,'$.manual_database_notes.enrollment_revision')=updated_at))
                   RETURNING json_extract(dry_run_metadata,'$.notes_organization_bootstrap_identity')""",
                (
                    _json_dumps(verified),
                    bootstrap_identity,
                    _json_dumps(dict(capabilities))
                    if capabilities is not None
                    else None,
                    dataset is not None,
                    target,
                    target,
                    _utc_now(),
                    target,
                    _scope_value(enrollment["server_profile_id"]),
                    _scope_value(enrollment["authenticated_principal_id"]),
                    _scope_value(enrollment["workspace_scope"]),
                    enrollment["device_id"],
                    prior,
                    enrollment["updated_at"],
                    target,
                    target,
                ),
            ).fetchone()
            if row is None:
                raise ValueError(
                    "Notes organization requires the same enrolled dataset and device."
                )
            return row[0]

    def has_automatic_product(
        self,
        product: Literal[
            "database_notes",
            "chat",
            "media",
            "research",
            "reading",
            "personal_collections",
            "prompts",
        ],
    ) -> bool:
        """Avoid credential lookups and creating state on an unselected installation."""
        if product not in (
            "database_notes",
            "chat",
            "media",
            "research",
            "reading",
            "personal_collections",
            "prompts",
        ):
            raise ValueError("Unknown automatic sync product")
        if not self.is_durable or not Path(self.db_path).is_file():
            return False
        with self.transaction() as conn:
            return (
                conn.execute(
                    """SELECT 1 FROM sync_profile_state
                   WHERE source_authority='server' AND profile_mode='local_first_sync'
                     AND json_type(dry_run_metadata, ?)='text'
                   LIMIT 1""",
                    (f"$.automatic_{product}",),
                ).fetchone()
                is not None
            )

    def set_automatic_product(
        self,
        profile: Mapping[str, Any],
        *,
        product: Literal["database_notes", "chat", "media"],
        target: str,
        enabled: bool,
    ) -> bool:
        """Toggle only the scheduling grant on the selected native enrollment."""
        if product not in ("database_notes", "chat", "media"):
            raise ValueError("Unknown automatic sync product")
        key = f"manual_{product}"
        grant = f"$.automatic_{product}"
        selection = profile["dry_run_metadata"].get(key)
        if not isinstance(selection, dict) or not self.is_durable:
            return False
        with self.transaction() as conn:
            result = conn.execute(
                """
                UPDATE sync_profile_state
                   SET dry_run_metadata = CASE WHEN ?
                       THEN json_set(dry_run_metadata, ?, ?)
                       ELSE json_remove(dry_run_metadata, ?) END
                 WHERE source_authority='server' AND server_profile_id=?
                   AND authenticated_principal_id=? AND workspace_scope=?
                   AND device_id=? AND dataset_id=? AND updated_at=?
                   AND profile_mode='local_first_sync'
                   AND json_extract(dry_run_metadata,?)=json(?)
                   AND json_extract(dry_run_metadata,?) IS ?
                """,
                (
                    enabled,
                    grant,
                    target,
                    grant,
                    _scope_value(profile["server_profile_id"]),
                    _scope_value(profile["authenticated_principal_id"]),
                    _scope_value(profile["workspace_scope"]),
                    profile["device_id"],
                    profile["dataset_id"],
                    profile["updated_at"],
                    f"$.{key}",
                    _json_dumps(selection),
                    grant,
                    None if enabled else target,
                ),
            )
            return result.rowcount == 1

    def select_manual_database_notes(self, **selection) -> bool:
        """Record native Database Notes consent on its observed enrollment."""
        return self.select_manual_product(product="manual_database_notes", **selection)

    def select_manual_product(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str,
        workspace_scope: str | None,
        device_id: str,
        dataset_id: str,
        enrollment_revision: str,
        selection: Mapping[str, Any],
        authorize: Callable[[], None],
        previous_selection: Mapping[str, Any] | None = None,
        product: Literal["manual_database_notes", "manual_chat", "manual_media"],
    ) -> bool:
        """Add product consent to the observed enrollment without replacing its revision or cursors."""
        if product not in ("manual_database_notes", "manual_chat", "manual_media"):
            raise ValueError("Unknown product selection")
        if previous_selection is not None and (
            product != "manual_chat" or "attachments" in previous_selection
            or dict(selection) != {**previous_selection, "attachments": True}
        ):
            raise ValueError("Only the explicit Chat attachment upgrade may replace a selection")
        path = f"$.{product}"
        with self.transaction() as conn:
            authorize()
            selected = conn.execute(
                """
                UPDATE sync_profile_state AS p
                SET dry_run_metadata=json_set(
                    CASE WHEN ? THEN json_remove(dry_run_metadata,'$.automatic_chat')
                         ELSE dry_run_metadata END,?,json(?))
                WHERE source_authority='server' AND server_profile_id=? AND authenticated_principal_id=?
                  AND workspace_scope=? AND device_id=? AND dataset_id=? AND updated_at=?
                  AND profile_mode='local_first_sync' AND json_extract(dry_run_metadata,'$.enrollment_only')=1
                  AND json_extract(dry_run_metadata,?) IS json(?)
                  AND NOT EXISTS (
                    SELECT 1 FROM sync_profile_state other
                    WHERE other.rowid<>p.rowid AND json_extract(other.dry_run_metadata,?)=json(?)
                  )
                """,
                (
                    product == "manual_chat",
                    path,
                    _json_dumps(dict(selection)),
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    device_id,
                    dataset_id,
                    enrollment_revision,
                    path,
                    _json_dumps(dict(previous_selection))
                    if previous_selection is not None
                    else None,
                    path + ".source_identity",
                    _json_dumps(selection["source_identity"]),
                ),
            ).rowcount
            authorize()
            conn.commit()
        return selected == 1

    def refresh_sync_v2_profile_capabilities(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        device_id: str,
        dataset_id: str,
        capabilities: Mapping[str, Any],
        verified_encryption_policy: str | None = None,
    ) -> bool:
        """Refresh capabilities and fill missing verified trust on the same dataset."""
        with self.transaction() as conn:
            updated = conn.execute(
                """
                UPDATE sync_profile_state
                SET capabilities = ?,
                    dry_run_metadata = CASE
                        WHEN ? IS NULL THEN dry_run_metadata
                        ELSE json_insert(dry_run_metadata, '$.encryption_policy', ?)
                    END
                WHERE source_authority = 'server'
                  AND server_profile_id = ?
                  AND authenticated_principal_id = ?
                  AND workspace_scope = ?
                  AND device_id = ?
                  AND dataset_id = ?
                """,
                (
                    _json_dumps(dict(capabilities)),
                    verified_encryption_policy,
                    verified_encryption_policy,
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    device_id,
                    dataset_id,
                ),
            ).rowcount
            conn.commit()
        return updated == 1

    def get_sync_v2_profile_state(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any] | None:
        reader = _profile_reader.get()
        access = (
            reader.read()
            if reader is not None and reader.owns(self)
            else self.transaction()
        )
        with access as conn:
            row = conn.execute(
                """
                SELECT *
                FROM sync_profile_state
                WHERE source_authority = 'server'
                  AND server_profile_id = ?
                  AND authenticated_principal_id = ?
                  AND workspace_scope = ?
                """,
                (
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                ),
            ).fetchone()
        if row is None:
            return None
        return {
            "source_authority": row["source_authority"],
            "server_profile_id": _restore_scope_value(row["server_profile_id"]),
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "workspace_scope": _restore_scope_value(row["workspace_scope"]),
            "profile_mode": row["profile_mode"],
            "device_id": row["device_id"],
            "dataset_id": row["dataset_id"],
            "dataset_cursors": json.loads(row["dataset_cursors"]),
            "capabilities": json.loads(row["capabilities"]),
            "dry_run_metadata": json.loads(row["dry_run_metadata"]),
            "last_error": row["last_error"],
            "last_mirror_report_id": row["last_mirror_report_id"],
            "updated_at": row["updated_at"],
        }

    def select_reading_bookmarks(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str,
        workspace_scope: str | None,
        device_id: str,
        dataset_id: str,
        enrollment_revision: str,
        selection: Mapping[str, Any],
        authorize: Callable[[], None],
    ) -> bool:
        """Record the existing bookmark-only selection on its reviewed enrollment."""
        return self.select_library_product(
            feature="reading_bookmarks_v1",
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            device_id=device_id,
            dataset_id=dataset_id,
            enrollment_revision=enrollment_revision,
            selection=selection,
            authorize=authorize,
        )

    def set_automatic_library(
        self,
        *,
        product: Literal["research", "reading", "personal_collections", "prompts"],
        server_profile_id: str,
        authenticated_principal_id: str,
        workspace_scope: str | None,
        device_id: str,
        dataset_id: str,
        enrollment_revision: str,
        target: str | None,
        authorize: Callable[[], bool],
    ) -> bool:
        """Commit the reviewed grant without rotating the enrollment or its cursors."""
        selection_path = {
            "research": "$.owned_workspaces_v1",
            "reading": "$.reading_bookmarks_v1",
            "personal_collections": "$.personal_collections_v1",
            "prompts": "$.prompt_artifacts_v1",
        }[product]
        grant_path = f"$.automatic_{product}"
        if not self.is_durable:
            return False
        with self.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if not authorize():
                return False
            return (
                conn.execute(
                    """UPDATE sync_profile_state SET dry_run_metadata =
                       CASE WHEN ? IS NULL THEN json_remove(dry_run_metadata, ?)
                       ELSE json_set(dry_run_metadata, ?, ?) END
                   WHERE source_authority='server' AND server_profile_id=?
                     AND authenticated_principal_id=? AND workspace_scope=?
                     AND device_id=? AND dataset_id=? AND updated_at=?
                     AND profile_mode='local_first_sync'
                     AND json_type(dry_run_metadata,?)='object'""",
                    (
                        target,
                        grant_path,
                        grant_path,
                        target,
                        _scope_value(server_profile_id),
                        _scope_value(authenticated_principal_id),
                        _scope_value(workspace_scope),
                        device_id,
                        dataset_id,
                        enrollment_revision,
                        selection_path,
                    ),
                ).rowcount
                == 1
            )

    def select_library_product(
        self,
        *,
        feature: str,
        server_profile_id: str,
        authenticated_principal_id: str,
        workspace_scope: str | None,
        device_id: str,
        dataset_id: str,
        enrollment_revision: str,
        selection: Mapping[str, Any],
        authorize: Callable[[], None],
    ) -> bool:
        """Record a single product selection on the enrollment reviewed in Settings."""
        if feature not in (
            "reading_bookmarks_v1",
            "personal_collections_v1",
            "prompt_artifacts_v1",
            "owned_workspaces_v1",
            "research_workspace_sources_v1",
            "research_workspace_quick_notes_v1",
            "research_workspace_chat_v1",
            "research_workspace_chat_details_v2",
            "research_workspace_studio_v1",
            "research_workspace_studio_files_v2",
        ):
            raise ValueError("Unsupported library product selection")
        path = "$." + feature
        with self.transaction() as conn:
            authorize()
            updated = conn.execute(
                """UPDATE sync_profile_state SET dry_run_metadata =
                       json_set(CASE WHEN ? THEN json_remove(dry_run_metadata,'$.automatic_research')
                                     ELSE dry_run_metadata END, ?, json(?))
                   WHERE source_authority='server' AND server_profile_id=?
                     AND authenticated_principal_id=? AND workspace_scope=?
                     AND device_id=? AND dataset_id=? AND updated_at=?
                     AND profile_mode='local_first_sync'
                     AND json_extract(dry_run_metadata,'$.enrollment_only')=1
                     AND json_extract(dry_run_metadata,'$.encryption_policy')='server_trusted_v1'
                     AND json_type(dry_run_metadata,?) IS NULL""",
                (
                    feature.startswith("research_workspace_"),
                    path,
                    _json_dumps(selection),
                    _scope_value(server_profile_id),
                    _scope_value(authenticated_principal_id),
                    _scope_value(workspace_scope),
                    device_id,
                    dataset_id,
                    enrollment_revision,
                    path,
                ),
            ).rowcount
            authorize()
        return updated == 1

    select_collections_product = select_library_product

    def list_sync_v2_profile_states(self) -> list[dict[str, Any]]:
        """Return persisted server-profile scopes for durable owner routing."""

        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT server_profile_id, authenticated_principal_id, workspace_scope "
                "FROM sync_profile_state WHERE source_authority = 'server' "
                "ORDER BY server_profile_id, authenticated_principal_id, workspace_scope"
            ).fetchall()
        profiles: list[dict[str, Any]] = []
        for row in rows:
            profile = self.get_sync_v2_profile_state(
                server_profile_id=str(row["server_profile_id"]),
                authenticated_principal_id=_restore_scope_value(
                    row["authenticated_principal_id"]
                ),
                workspace_scope=_restore_scope_value(row["workspace_scope"]),
            )
            if profile is not None:
                profiles.append(profile)
        return profiles

    def set_personal_context_link_state(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        state: str,
        device_id: str,
        dataset_id: str,
        authority_id: str,
        profile_id: str,
        integrity_key_id: str,
        key_record_id: str,
        purge_generation: int,
        bootstrap_cursor: str,
        plan_id: str,
        rebaseline_version: int,
        attention_code: str | None,
        sync_transport_cursor: str | None = None,
        expected_states: tuple[str, ...] | None = None,
        confirmed_cursor: str | None = None,
        bootstrap_heads: Mapping[str, Mapping[str, str]] | None = None,
        expected_heads: Mapping[str, Mapping[str, str]] | None = None,
        reviewed_lineage: list[list[str]] | tuple[tuple[str, str, str], ...] | None = None,
    ) -> dict[str, Any]:
        """Persist one content-free first-link state with optional state CAS."""

        if state not in _PERSONAL_CONTEXT_LINK_STATES:
            raise ValueError("personal_context_link_state_invalid")
        values = {
            "server_profile_id": server_profile_id,
            "device_id": device_id,
            "dataset_id": dataset_id,
            "authority_id": authority_id,
            "profile_id": profile_id,
            "integrity_key_id": integrity_key_id,
            "key_record_id": key_record_id,
            "bootstrap_cursor": bootstrap_cursor,
            "plan_id": plan_id,
        }
        if sync_transport_cursor is not None and (
            not isinstance(sync_transport_cursor, str)
            or not sync_transport_cursor
            or len(sync_transport_cursor) > 32_768
        ):
            raise ValueError("personal_context_sync_transport_cursor_invalid")
        if any(not isinstance(value, str) or not value or len(value) > 512 for value in values.values()):
            raise ValueError("personal_context_link_binding_invalid")
        if type(purge_generation) is not int or purge_generation < 0:
            raise ValueError("personal_context_purge_generation_invalid")
        if type(rebaseline_version) is not int or rebaseline_version < 1:
            raise ValueError("personal_context_rebaseline_version_invalid")
        if attention_code is not None and (
            not attention_code or len(attention_code) > 128
        ):
            raise ValueError("personal_context_attention_code_invalid")
        if confirmed_cursor is not None and (
            not isinstance(confirmed_cursor, str)
            or not confirmed_cursor
            or len(confirmed_cursor) > 32_768
        ):
            raise ValueError("personal_context_confirmed_cursor_invalid")
        normalized_heads = _validate_personal_context_heads(expected_heads or {})
        normalized_bootstrap_heads = _validate_personal_context_heads(
            bootstrap_heads or {}
        )
        normalized_lineage = _validate_personal_context_lineage(
            reviewed_lineage or ()
        )
        principal = _scope_value(authenticated_principal_id)
        now = _utc_now()
        with self.transaction() as conn:
            current = conn.execute(
                "SELECT state, plan_id FROM personal_context_link_state "
                "WHERE server_profile_id = ? AND authenticated_principal_id = ?",
                (server_profile_id, principal),
            ).fetchone()
            if expected_states is not None:
                current_state = None if current is None else str(current["state"])
                if current_state not in expected_states:
                    raise ValueError("personal_context_link_state_stale")
            if current is not None and current["plan_id"] != plan_id:
                if state not in {"review_required", "attention_required"}:
                    raise ValueError("personal_context_link_plan_stale")
                if current["state"] not in {
                    "review_required",
                    "attention_required",
                    "complete",
                }:
                    raise ValueError("personal_context_link_state_stale")
            conn.execute(
                """
                INSERT INTO personal_context_link_state (
                    server_profile_id, authenticated_principal_id, state,
                    device_id, dataset_id, authority_id, profile_id,
                    integrity_key_id, key_record_id, purge_generation,
                    bootstrap_cursor, sync_transport_cursor, confirmed_cursor, bootstrap_heads,
                    expected_heads, reviewed_lineage, plan_id,
                    rebaseline_version, attention_code, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(server_profile_id, authenticated_principal_id)
                DO UPDATE SET
                    state = excluded.state,
                    device_id = excluded.device_id,
                    dataset_id = excluded.dataset_id,
                    authority_id = excluded.authority_id,
                    profile_id = excluded.profile_id,
                    integrity_key_id = excluded.integrity_key_id,
                    key_record_id = excluded.key_record_id,
                    purge_generation = excluded.purge_generation,
                    bootstrap_cursor = excluded.bootstrap_cursor,
                    sync_transport_cursor = excluded.sync_transport_cursor,
                    confirmed_cursor = excluded.confirmed_cursor,
                    bootstrap_heads = excluded.bootstrap_heads,
                    expected_heads = excluded.expected_heads,
                    reviewed_lineage = excluded.reviewed_lineage,
                    plan_id = excluded.plan_id,
                    rebaseline_version = excluded.rebaseline_version,
                    attention_code = excluded.attention_code,
                    updated_at = excluded.updated_at
                """,
                (
                    server_profile_id,
                    principal,
                    state,
                    device_id,
                    dataset_id,
                    authority_id,
                    profile_id,
                    integrity_key_id,
                    key_record_id,
                    purge_generation,
                    bootstrap_cursor,
                    sync_transport_cursor or "",
                    confirmed_cursor,
                    _json_dumps(normalized_bootstrap_heads),
                    _json_dumps(normalized_heads),
                    _json_dumps(normalized_lineage),
                    plan_id,
                    rebaseline_version,
                    attention_code,
                    now,
                ),
            )
            conn.commit()
        result = self.get_personal_context_link_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
        )
        if result is None:
            raise RuntimeError("personal_context_link_state_not_persisted")
        return result

    def get_personal_context_link_state(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
    ) -> dict[str, Any] | None:
        """Return one durable content-free Personal Context link receipt."""

        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM personal_context_link_state "
                "WHERE server_profile_id = ? AND authenticated_principal_id = ?",
                (server_profile_id, _scope_value(authenticated_principal_id)),
            ).fetchone()
        if row is None:
            return None
        return {
            "server_profile_id": row["server_profile_id"],
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "state": row["state"],
            "device_id": row["device_id"],
            "dataset_id": row["dataset_id"],
            "authority_id": row["authority_id"],
            "profile_id": row["profile_id"],
            "integrity_key_id": row["integrity_key_id"],
            "key_record_id": row["key_record_id"],
            "purge_generation": int(row["purge_generation"]),
            "bootstrap_cursor": row["bootstrap_cursor"],
            "sync_transport_cursor": row["sync_transport_cursor"],
            "confirmed_cursor": row["confirmed_cursor"],
            "bootstrap_heads": json.loads(row["bootstrap_heads"]),
            "expected_heads": json.loads(row["expected_heads"]),
            "reviewed_lineage": json.loads(row["reviewed_lineage"]),
            "plan_id": row["plan_id"],
            "rebaseline_version": int(row["rebaseline_version"]),
            "attention_code": row["attention_code"],
            "updated_at": row["updated_at"],
        }

    def cancel_personal_context_link_plan(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        plan_id: str,
    ) -> bool:
        """Cancel only a not-yet-approved review plan."""

        with self.transaction() as conn:
            row = conn.execute(
                "SELECT state, plan_id FROM personal_context_link_state "
                "WHERE server_profile_id = ? AND authenticated_principal_id = ?",
                (server_profile_id, _scope_value(authenticated_principal_id)),
            ).fetchone()
            if row is None or row["plan_id"] != plan_id:
                return False
            if row["state"] not in {"review_required", "attention_required"}:
                raise ValueError("personal_context_link_cannot_cancel")
            conn.execute(
                "DELETE FROM personal_context_link_state "
                "WHERE server_profile_id = ? AND authenticated_principal_id = ?",
                (server_profile_id, _scope_value(authenticated_principal_id)),
            )
            conn.commit()
        return True

    def personal_context_sync_enabled(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        dataset_id: str | None = None,
        device_id: str | None = None,
        profile_id: str | None = None,
        integrity_key_id: str | None = None,
        key_record_id: str | None = None,
        purge_generation: int | None = None,
        confirmed_cursor: str | None = None,
    ) -> bool:
        """Gate ordinary Personal Context dispatch on an exact complete receipt."""

        state = self.get_personal_context_link_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
        )
        if state is None or state["state"] != "complete":
            return False
        exact = {
            "dataset_id": dataset_id,
            "device_id": device_id,
            "profile_id": profile_id,
            "integrity_key_id": integrity_key_id,
            "key_record_id": key_record_id,
            "purge_generation": purge_generation,
            "confirmed_cursor": confirmed_cursor,
        }
        if any(value is None for value in exact.values()):
            return False
        if any(state[key] != value for key, value in exact.items()):
            return False
        profile_state = self.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=None,
        )
        if profile_state is None:
            return False
        if profile_state["dataset_id"] != dataset_id:
            return False
        if profile_state["device_id"] != device_id:
            return False
        if profile_state["dataset_cursors"].get("sync_v2") != confirmed_cursor:
            return False
        return True

    def get_sync_v2_profile_summary(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any]:
        """Return a user-facing Sync v2 status summary for one profile scope.

        Args:
            server_profile_id: Stable configured server profile identifier.
            authenticated_principal_id: Authenticated user or account identity for the
                profile scope. A value of None means the profile explicitly stored under
                the unscoped principal bucket, not a wildcard over all principals.
            workspace_scope: Optional workspace identifier. A value of None means the
                profile explicitly stored outside a workspace, not a wildcard over all
                workspaces.

        Returns:
            Summary dictionary containing profile metadata, cursor state, outbox counts,
            identity-map status counts, conflict counts, the last mirror report, and a
            presentation-oriented status. Missing profiles return a stable
            ``not_configured`` summary.

        Raises:
            ValueError: If required server profile scope data is invalid.
        """

        profile = self.get_sync_v2_profile_state(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        if profile is None:
            return _empty_sync_v2_profile_summary()

        dataset_id = profile.get("dataset_id")
        cursor = None
        outbox = _empty_outbox_summary()
        if dataset_id:
            cursor_record = self.get_remote_pull_cursor(
                source_authority="server",
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                domain="sync_v2",
                remote_collection=str(dataset_id),
            )
            cursor = {
                "remote_collection": str(dataset_id),
                "remote_cursor": cursor_record.cursor,
                "profile_cursor": dict(profile.get("dataset_cursors") or {}).get(
                    "sync_v2"
                ),
            }
            outbox = self._sync_v2_outbox_summary(
                server_profile_id=server_profile_id,
                authenticated_principal_id=authenticated_principal_id,
                workspace_scope=workspace_scope,
                dataset_id=str(dataset_id),
            )

        identity_map = self._sync_v2_identity_summary(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        conflicts = self._sync_v2_conflict_summary(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        last_mirror_report = self._get_mirror_report_by_id(
            profile.get("last_mirror_report_id")
        )

        return {
            "status": _sync_v2_profile_status(
                profile, outbox=outbox, conflicts=conflicts
            ),
            "profile": {
                "source_authority": profile["source_authority"],
                "server_profile_id": profile["server_profile_id"],
                "authenticated_principal_id": profile["authenticated_principal_id"],
                "workspace_scope": profile["workspace_scope"],
                "profile_mode": profile["profile_mode"],
                "device_id": profile["device_id"],
                "dataset_id": profile["dataset_id"],
                "capabilities": profile["capabilities"],
                "dry_run_metadata": profile["dry_run_metadata"],
                "last_error": profile["last_error"],
                "updated_at": profile["updated_at"],
            },
            "cursor": cursor,
            "outbox": outbox,
            "identity_map": identity_map,
            "conflicts": conflicts,
            "last_mirror_report": last_mirror_report,
        }

    def _sync_v2_outbox_summary(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
    ) -> dict[str, Any]:
        source_scope_key = _sync_v2_outbox_scope_key(
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
        )
        summary = _empty_outbox_summary()
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT status, domain, COUNT(*) AS count
                FROM sync_v2_local_outbox
                WHERE source_scope_key = ?
                  AND dataset_id = ?
                GROUP BY status, domain
                """,
                (source_scope_key, dataset_id),
            ).fetchall()
        for row in rows:
            status = row["status"]
            count = int(row["count"])
            if status in ("pending", "dispatched"):
                summary[status] += count
            domain = row["domain"]
            domain_summary = summary["by_domain"].setdefault(
                domain,
                {"pending": 0, "dispatched": 0},
            )
            if status in domain_summary:
                domain_summary[status] += count
        return summary

    def _sync_v2_identity_summary(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"total": 0, "by_domain": {}}
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT mapping_status, domain, COUNT(*) AS count
                FROM sync_identity_mappings
                WHERE source_authority = 'server'
                  AND server_profile_id = ?
                  AND (
                    authenticated_principal_id = ?
                    OR (authenticated_principal_id IS NULL AND ? IS NULL)
                  )
                  AND (
                    workspace_scope = ?
                    OR (workspace_scope IS NULL AND ? IS NULL)
                  )
                GROUP BY mapping_status, domain
                """,
                (
                    server_profile_id,
                    authenticated_principal_id,
                    authenticated_principal_id,
                    workspace_scope,
                    workspace_scope,
                ),
            ).fetchall()
        for row in rows:
            status = row["mapping_status"]
            domain = row["domain"]
            count = int(row["count"])
            summary["total"] += count
            summary[status] = summary.get(status, 0) + count
            domain_summary = summary["by_domain"].setdefault(domain, {})
            domain_summary[status] = domain_summary.get(status, 0) + count
        return summary

    def _sync_v2_conflict_summary(
        self,
        *,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
    ) -> dict[str, Any]:
        scope_prefix = ":".join(
            (
                "server",
                server_profile_id,
                _scope_component(authenticated_principal_id),
                _scope_component(workspace_scope),
                "",
            )
        )
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM sync_conflict_reports
                WHERE source_scope_key LIKE ?
                ORDER BY conflict_id DESC
                LIMIT 5
                """,
                (f"{scope_prefix}%",),
            ).fetchall()
            count_row = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM sync_conflict_reports
                WHERE source_scope_key LIKE ?
                """,
                (f"{scope_prefix}%",),
            ).fetchone()
            review_rows = conn.execute(
                """
                SELECT *
                FROM sync_v2_conflict_reviews
                WHERE source_scope_key = ?
                  AND resolution_status = 'open'
                ORDER BY conflict_review_id DESC
                LIMIT 5
                """,
                (
                    _sync_v2_outbox_scope_key(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                    ),
                ),
            ).fetchall()
            review_count_row = conn.execute(
                """
                SELECT COUNT(*) AS count
                FROM sync_v2_conflict_reviews
                WHERE source_scope_key = ?
                  AND resolution_status = 'open'
                """,
                (
                    _sync_v2_outbox_scope_key(
                        server_profile_id=server_profile_id,
                        authenticated_principal_id=authenticated_principal_id,
                        workspace_scope=workspace_scope,
                    ),
                ),
            ).fetchone()
        legacy_latest = [dict(row) for row in rows]
        for report in legacy_latest:
            report["details"] = json.loads(report["details"])
        v2_latest = [self._sync_v2_conflict_review_from_row(row) for row in review_rows]
        latest = sorted(
            legacy_latest + v2_latest,
            key=_sync_v2_conflict_summary_sort_key,
            reverse=True,
        )
        count = int(count_row["count"] if count_row else 0)
        count += int(review_count_row["count"] if review_count_row else 0)
        return {"count": count, "latest": latest[:5]}

    def _get_mirror_report_by_id(self, report_id: int | None) -> dict[str, Any] | None:
        if report_id is None:
            return None
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM mirror_reports
                WHERE report_id = ?
                """,
                (report_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "report_id": int(row["report_id"]),
            "source_scope_key": row["source_scope_key"],
            "domain": row["domain"],
            "dry_run": bool(row["dry_run"]),
            "write_enabled": bool(row["write_enabled"]),
            "report": json.loads(row["report"]),
            "created_at": row["created_at"],
        }

    def set_domain_eligibility(
        self,
        *,
        domain: str,
        sync_eligible: bool,
        write_enabled: bool,
        reason_codes: tuple[str, ...],
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO domain_sync_eligibility (
                    domain,
                    sync_eligible,
                    write_enabled,
                    reason_codes,
                    details,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain)
                DO UPDATE SET
                    sync_eligible = excluded.sync_eligible,
                    write_enabled = excluded.write_enabled,
                    reason_codes = excluded.reason_codes,
                    details = excluded.details,
                    updated_at = excluded.updated_at
                """,
                (
                    domain,
                    int(sync_eligible),
                    int(write_enabled),
                    _json_dumps(list(reason_codes)),
                    _json_dumps(details or {}),
                    now,
                ),
            )
            conn.commit()
        return self.get_domain_eligibility(domain)

    def get_domain_eligibility(self, domain: str) -> dict[str, Any]:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM domain_sync_eligibility
                WHERE domain = ?
                """,
                (domain,),
            ).fetchone()
        if row is None:
            return {
                "domain": domain,
                "sync_eligible": False,
                "write_enabled": False,
                "reason_codes": ("not_eligible",),
                "details": {},
            }
        return {
            "domain": row["domain"],
            "sync_eligible": bool(row["sync_eligible"]),
            "write_enabled": bool(row["write_enabled"]),
            "reason_codes": tuple(json.loads(row["reason_codes"])),
            "details": json.loads(row["details"]),
        }

    @staticmethod
    def _mapping_from_row(row: sqlite3.Row) -> SyncIdentityMappingRecord:
        return SyncIdentityMappingRecord(
            mapping_id=int(row["mapping_id"]),
            source_authority=row["source_authority"],
            server_profile_id=row["server_profile_id"],
            authenticated_principal_id=row["authenticated_principal_id"],
            workspace_scope=row["workspace_scope"],
            domain=row["domain"],
            entity_type=row["entity_type"],
            local_entity_id=row["local_entity_id"],
            remote_entity_id=row["remote_entity_id"],
            mapping_status=row["mapping_status"],
            source_scope_key=row["source_scope_key"],
            local_side_key=row["local_side_key"],
            remote_side_key=row["remote_side_key"],
            details=json.loads(row["details"]),
        )

    @staticmethod
    def _parse_outbox_envelope(
        envelope: SyncV2Envelope | Mapping[str, Any],
    ) -> SyncV2Envelope:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope

        return (
            envelope
            if isinstance(envelope, SyncV2Envelope)
            else SyncV2Envelope.model_validate(envelope)
        )

    def _enqueue_sync_v2_outbox_in_transaction(
        self,
        conn: sqlite3.Connection,
        *,
        source_scope_key: str,
        server_profile_id: str,
        authenticated_principal_id: str | None,
        workspace_scope: str | None,
        dataset_id: str,
        parsed: SyncV2Envelope,
    ) -> dict[str, Any]:
        now = _utc_now()
        encoded = parsed.model_dump_json()
        existing = conn.execute(
            """
            SELECT * FROM sync_v2_local_outbox
             WHERE source_scope_key = ? AND dataset_id = ?
               AND client_envelope_id = ?
            """,
            (source_scope_key, dataset_id, parsed.client_envelope_id),
        ).fetchone()
        if existing is not None:
            existing_envelope = self._parse_outbox_envelope(
                json.loads(str(existing["envelope"]))
            )
            exact_required = (
                parsed.encryption_policy == "server_trusted_v1"
                or existing_envelope.encryption_policy == "server_trusted_v1"
            )
            parsed_private_identity = parsed.model_dump(
                exclude={"payload_ciphertext", "encryption_metadata"}
            )
            existing_private_identity = existing_envelope.model_dump(
                exclude={"payload_ciphertext", "encryption_metadata"}
            )
            same_logical_private_envelope = (
                parsed.encryption_policy == "client_private_v1"
                and existing_envelope.encryption_policy == "client_private_v1"
                and parsed_private_identity == existing_private_identity
            )
            if (exact_required and str(existing["envelope"]) != encoded) or (
                not exact_required and not same_logical_private_envelope
            ):
                raise ValueError(
                    "client_envelope_id is already bound to a different envelope"
                )
            return self._outbox_from_row(existing)
        conn.execute(
            """
            INSERT INTO sync_v2_local_outbox (
                source_scope_key, server_profile_id,
                authenticated_principal_id, workspace_scope, dataset_id,
                domain, client_envelope_id, envelope, status, attempt_count,
                last_error, created_at, updated_at, dispatched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, NULL, ?, ?, NULL)
            """,
            (
                source_scope_key,
                _scope_value(server_profile_id),
                _scope_value(authenticated_principal_id),
                _scope_value(workspace_scope),
                dataset_id,
                parsed.domain,
                parsed.client_envelope_id,
                encoded,
                now,
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT * FROM sync_v2_local_outbox
            WHERE source_scope_key = ? AND dataset_id = ?
              AND client_envelope_id = ?
            """,
            (source_scope_key, dataset_id, parsed.client_envelope_id),
        ).fetchone()
        if row is None:
            raise RuntimeError("failed to persist Sync v2 outbox envelope")
        return self._outbox_from_row(row)

    @staticmethod
    def _outbox_from_row(row: sqlite3.Row) -> dict[str, Any]:
        last_error = row["last_error"]
        accepted_result = row["accepted_result"]
        return {
            "outbox_id": int(row["outbox_id"]),
            "source_scope_key": row["source_scope_key"],
            "server_profile_id": _restore_scope_value(row["server_profile_id"]),
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "workspace_scope": _restore_scope_value(row["workspace_scope"]),
            "dataset_id": row["dataset_id"],
            "domain": row["domain"],
            "client_envelope_id": row["client_envelope_id"],
            "envelope": json.loads(row["envelope"]),
            "status": row["status"],
            "attempt_count": int(row["attempt_count"]),
            "last_error": json.loads(last_error) if last_error else None,
            "accepted_result": (
                json.loads(accepted_result) if accepted_result else None
            ),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "dispatched_at": row["dispatched_at"],
        }

    @staticmethod
    def _source_projection_receipt_from_row(
        row: sqlite3.Row,
    ) -> dict[str, Any]:
        return {
            "source_scope_key": row["source_scope_key"],
            "server_profile_id": _restore_scope_value(row["server_profile_id"]),
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "workspace_scope": _restore_scope_value(row["workspace_scope"]),
            "dataset_id": row["dataset_id"],
            "domain": row["domain"],
            "source_entity_id": row["source_entity_id"],
            "source_version": int(row["source_version"]),
            "source_payload_hash": row["source_payload_hash"],
            "client_envelope_id": row["client_envelope_id"],
            "created_at": row["created_at"],
        }

    @staticmethod
    def _sync_v2_conflict_review_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "conflict_review_id": int(row["conflict_review_id"]),
            "source_scope_key": row["source_scope_key"],
            "server_profile_id": _restore_scope_value(row["server_profile_id"]),
            "authenticated_principal_id": _restore_scope_value(
                row["authenticated_principal_id"]
            ),
            "workspace_scope": _restore_scope_value(row["workspace_scope"]),
            "dataset_id": row["dataset_id"],
            "domain": row["domain"],
            "source_conflict_key": row["source_conflict_key"],
            "conflict_kind": row["conflict_kind"],
            "item_label": row["item_label"],
            "cause": row["cause"],
            "local_summary": row["local_summary"],
            "remote_summary": row["remote_summary"],
            "recovery_options": json.loads(row["recovery_options"]),
            "resolution_status": row["resolution_status"],
            "details": json.loads(row["details"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "resolved_at": row["resolved_at"],
        }

    @staticmethod
    def _ensure_sync_v2_profile_columns(conn: sqlite3.Connection) -> None:
        existing_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sync_profile_state)").fetchall()
        }
        column_defs = {
            "profile_mode": "TEXT NOT NULL DEFAULT 'local_only'",
            "device_id": "TEXT",
            "dataset_id": "TEXT",
            "dataset_cursors": "TEXT NOT NULL DEFAULT '{}'",
            "capabilities": "TEXT NOT NULL DEFAULT '{}'",
            "dry_run_metadata": "TEXT NOT NULL DEFAULT '{}'",
        }
        for column_name, definition in column_defs.items():
            if column_name not in existing_columns:
                if not validate_column_name(column_name, "sync_profile_state"):
                    raise ValueError(
                        f"Invalid sync_profile_state column name: {column_name}"
                    )
                conn.execute(
                    f"ALTER TABLE sync_profile_state ADD COLUMN {column_name} {definition}"
                )

    @staticmethod
    def _ensure_sync_v2_outbox_columns(conn: sqlite3.Connection) -> None:
        existing_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(sync_v2_local_outbox)"
            ).fetchall()
        }
        if "accepted_result" not in existing_columns:
            conn.execute(
                "ALTER TABLE sync_v2_local_outbox ADD COLUMN accepted_result TEXT"
            )

    @staticmethod
    def _ensure_personal_context_link_columns(conn: sqlite3.Connection) -> None:
        existing_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(personal_context_link_state)"
            ).fetchall()
        }
        column_defs = {
            "confirmed_cursor": "TEXT",
            "bootstrap_heads": "TEXT NOT NULL DEFAULT '{}'",
            "expected_heads": "TEXT NOT NULL DEFAULT '{}'",
            "reviewed_lineage": "TEXT NOT NULL DEFAULT '[]'",
            "sync_transport_cursor": "TEXT NOT NULL DEFAULT ''",
        }
        for column_name, definition in column_defs.items():
            if column_name not in existing_columns:
                if not validate_column_name(
                    column_name, "personal_context_link_state"
                ):
                    raise ValueError(
                        "Invalid personal_context_link_state column name: "
                        f"{column_name}"
                    )
                conn.execute(
                    "ALTER TABLE personal_context_link_state ADD COLUMN "
                    f"{column_name} {definition}"
                )

    @staticmethod
    def _record_schema_version(conn: sqlite3.Connection) -> None:
        current_version = conn.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone()[0]
        if current_version is None or int(current_version) < SYNC_STATE_SCHEMA_VERSION:
            conn.execute(
                "INSERT OR IGNORE INTO schema_version (version) VALUES (?)",
                (SYNC_STATE_SCHEMA_VERSION,),
            )
        conn.execute(
            "DELETE FROM schema_version WHERE version < ?",
            (SYNC_STATE_SCHEMA_VERSION,),
        )

    @staticmethod
    def _detect_identity_conflicts(
        conn: sqlite3.Connection,
        *,
        source_scope_key: str,
        local_side_key: str | None,
        remote_side_key: str | None,
        remote_entity_id: str | None,
        local_entity_id: str | None,
    ) -> list[str]:
        conflicts: list[str] = []
        if local_side_key is not None:
            row = conn.execute(
                """
                SELECT remote_entity_id
                FROM sync_identity_mappings
                WHERE source_scope_key = ?
                  AND local_side_key = ?
                  AND COALESCE(remote_entity_id, '') != COALESCE(?, '')
                LIMIT 1
                """,
                (source_scope_key, local_side_key, remote_entity_id),
            ).fetchone()
            if row is not None:
                conflicts.append("duplicate_local_side")
        if remote_side_key is not None:
            row = conn.execute(
                """
                SELECT local_entity_id
                FROM sync_identity_mappings
                WHERE source_scope_key = ?
                  AND remote_side_key = ?
                  AND COALESCE(local_entity_id, '') != COALESCE(?, '')
                LIMIT 1
                """,
                (source_scope_key, remote_side_key, local_entity_id),
            ).fetchone()
            if row is not None:
                conflicts.append("duplicate_remote_side")
        return conflicts


def _validate_mapping_status(
    *,
    mapping_status: str,
    local_entity_id: str | None,
    remote_entity_id: str | None,
) -> None:
    if mapping_status not in _MAPPING_STATUSES:
        allowed = ", ".join(sorted(_MAPPING_STATUSES))
        raise ValueError(f"mapping_status must be one of: {allowed}")
    if mapping_status in _BOTH_SIDE_STATUSES and (
        not local_entity_id or not remote_entity_id
    ):
        raise ValueError(
            f"{mapping_status} mapping requires local and remote entity IDs"
        )
    if local_entity_id is None and mapping_status not in _LOCAL_NULL_ALLOWED:
        raise ValueError(
            f"{mapping_status} mapping does not allow missing local entity ID"
        )
    if remote_entity_id is None and mapping_status not in _REMOTE_NULL_ALLOWED:
        raise ValueError(
            f"{mapping_status} mapping does not allow missing remote entity ID"
        )


def _source_scope_key(
    *,
    source_authority: SourceAuthority,
    server_profile_id: str | None,
    authenticated_principal_id: str | None,
    workspace_scope: str | None,
    domain: str,
    entity_type: str,
) -> str:
    if source_authority not in {"local", "server"}:
        raise ValueError("source_authority must be one of: local, server")
    if source_authority == "server" and not server_profile_id:
        raise ValueError("server_profile_id is required for server sync state")
    for field_name, value in (("domain", domain), ("entity_type", entity_type)):
        if not value:
            raise ValueError(f"{field_name} is required")
    return ":".join(
        [
            source_authority,
            server_profile_id or "none",
            authenticated_principal_id or "none",
            workspace_scope or "none",
            domain,
            entity_type,
        ]
    )


def _side_key(source_scope_key: str, side: str, entity_id: str | None) -> str | None:
    if entity_id is None:
        return None
    return f"{source_scope_key}:{side}:{entity_id}"


def _sync_v2_outbox_scope_key(
    *,
    server_profile_id: str,
    authenticated_principal_id: str | None,
    workspace_scope: str | None,
) -> str:
    return _source_scope_key(
        source_authority="server",
        server_profile_id=server_profile_id,
        authenticated_principal_id=authenticated_principal_id,
        workspace_scope=workspace_scope,
        domain="sync_v2",
        entity_type="outbox",
    )


def _source_scope_prefix(
    *,
    source_authority: SourceAuthority,
    server_profile_id: str | None,
    authenticated_principal_id: str | None,
    workspace_scope: str | None,
) -> str:
    if source_authority not in {"local", "server"}:
        raise ValueError("source_authority must be one of: local, server")
    if source_authority == "server" and not server_profile_id:
        raise ValueError("server_profile_id is required for server sync state")
    return ":".join(
        [
            source_authority,
            server_profile_id or "none",
            authenticated_principal_id or "none",
            workspace_scope or "none",
        ]
    )


def _empty_outbox_summary() -> dict[str, Any]:
    return {"pending": 0, "dispatched": 0, "by_domain": {}}


def _empty_sync_v2_profile_summary() -> dict[str, Any]:
    return {
        "status": "not_configured",
        "profile": None,
        "cursor": None,
        "outbox": _empty_outbox_summary(),
        "identity_map": {"total": 0, "by_domain": {}},
        "conflicts": {"count": 0, "latest": []},
        "last_mirror_report": None,
    }


def _sync_v2_profile_status(
    profile: Mapping[str, Any],
    *,
    outbox: Mapping[str, Any],
    conflicts: Mapping[str, Any],
) -> str:
    if profile.get("last_error"):
        return "attention_required"
    if int(conflicts.get("count") or 0) > 0:
        return "attention_required"
    if int(outbox.get("pending") or 0) > 0:
        return "pending"
    profile_mode = profile.get("profile_mode")
    if profile_mode == "server_frontend":
        return "server_frontend"
    if profile_mode == "local_only":
        return "local_only"
    return "ready"


def _scope_value(value: str | None) -> str:
    return value if value is not None else "none"


def _restore_scope_value(value: str) -> str | None:
    return None if value == "none" else value


def _optional_filters(
    *,
    source_authority: SourceAuthority | None,
    server_profile_id: str | None,
    authenticated_principal_id: str | None,
    workspace_scope: str | None,
    domain: str | None,
    entity_type: str | None,
) -> tuple[str, tuple[str, ...]]:
    clauses: list[str] = []
    params: list[str] = []
    for field_name, value in (
        ("source_authority", source_authority),
        ("server_profile_id", server_profile_id),
        ("authenticated_principal_id", authenticated_principal_id),
        ("workspace_scope", workspace_scope),
        ("domain", domain),
        ("entity_type", entity_type),
    ):
        if value is not None:
            clauses.append(f"{field_name} = ?")
            params.append(value)
    if not clauses:
        return "", ()
    return "WHERE " + " AND ".join(clauses), tuple(params)


def _scoped_column_filters(
    *,
    source_authority: SourceAuthority | None | object,
    server_profile_id: str | None | object,
    authenticated_principal_id: str | None | object,
    workspace_scope: str | None | object,
    domain: str | None,
) -> tuple[str, tuple[str, ...]]:
    clauses: list[str] = []
    params: list[str] = []
    for field_name, value in (
        ("source_authority", source_authority),
        ("server_profile_id", server_profile_id),
        ("authenticated_principal_id", authenticated_principal_id),
        ("workspace_scope", workspace_scope),
    ):
        if value is _FILTER_UNSET:
            continue
        if value is None:
            clauses.append(f"{field_name} IS NULL")
        else:
            clauses.append(f"{field_name} = ?")
            params.append(str(value))
    if domain is not None:
        clauses.append("domain = ?")
        params.append(domain)
    if not clauses:
        return "", ()
    return "WHERE " + " AND ".join(clauses), tuple(params)


def _conflict_report_filters(
    *,
    source_authority: SourceAuthority | None | object,
    server_profile_id: str | None | object,
    authenticated_principal_id: str | None | object,
    workspace_scope: str | None | object,
    domain: str | None,
) -> tuple[str, tuple[str, ...]]:
    clauses: list[str] = []
    params: list[str] = []
    if domain is not None:
        clauses.append("domain = ?")
        params.append(domain)

    if any(
        value is not _FILTER_UNSET
        for value in (
            source_authority,
            server_profile_id,
            authenticated_principal_id,
            workspace_scope,
        )
    ):
        if source_authority is _FILTER_UNSET:
            raise ValueError(
                "source_authority is required for scoped conflict report reads"
            )
        if domain is None:
            raise ValueError("domain is required for scoped conflict report reads")
        prefix = _source_scope_prefix(
            source_authority=source_authority,
            server_profile_id=server_profile_id,
            authenticated_principal_id=authenticated_principal_id,
            workspace_scope=workspace_scope,
            domain=domain,
        )
        clauses.append("source_scope_key LIKE ?")
        params.append(f"{prefix}%")

    if not clauses:
        return "", ()
    return "WHERE " + " AND ".join(clauses), tuple(params)


def _source_scope_prefix(
    *,
    source_authority: SourceAuthority | None | object,
    server_profile_id: str | None | object,
    authenticated_principal_id: str | None | object,
    workspace_scope: str | None | object,
    domain: str,
) -> str:
    if source_authority not in {"local", "server"}:
        raise ValueError("source_authority must be one of: local, server")
    if source_authority == "server" and (
        server_profile_id is _FILTER_UNSET or not server_profile_id
    ):
        raise ValueError("server_profile_id is required for server sync state")
    return ":".join(
        [
            str(source_authority),
            _scope_component(server_profile_id),
            _scope_component(authenticated_principal_id),
            _scope_component(workspace_scope),
            domain,
            "",
        ]
    )


def _scope_component(value: str | None | object) -> str:
    if value is _FILTER_UNSET or value is None:
        return "none"
    return str(value)


def _normalize_optional_limit(limit: int | None) -> int | None:
    if limit is None:
        return None
    try:
        normalized = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be a positive integer") from exc
    if normalized < 1:
        raise ValueError("limit must be a positive integer")
    return normalized


def _sync_v2_conflict_summary_sort_key(item: Mapping[str, Any]) -> tuple[str, int]:
    timestamp = str(item.get("updated_at") or item.get("created_at") or "")
    identifier = item.get("conflict_review_id") or item.get("conflict_id") or 0
    try:
        numeric_identifier = int(identifier)
    except (TypeError, ValueError):
        numeric_identifier = 0
    return timestamp, numeric_identifier


def _json_dumps(value: Mapping[str, Any] | list[Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _validate_personal_context_heads(
    value: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    """Validate bounded, content-free canonical head identifiers."""

    if not isinstance(value, Mapping) or len(value) > 8:
        raise ValueError("personal_context_expected_heads_invalid")
    normalized: dict[str, dict[str, str]] = {}
    for domain, heads in value.items():
        if (
            not isinstance(domain, str)
            or not domain.startswith("personal_context.")
            or len(domain) > 128
            or not isinstance(heads, Mapping)
            or len(heads) > 10_000
        ):
            raise ValueError("personal_context_expected_heads_invalid")
        normalized_domain: dict[str, str] = {}
        for object_id, version_id in heads.items():
            if any(
                not isinstance(item, str) or not item or len(item) > 512
                for item in (object_id, version_id)
            ):
                raise ValueError("personal_context_expected_heads_invalid")
            normalized_domain[object_id] = version_id
        normalized[domain] = normalized_domain
    return normalized


def _validate_personal_context_lineage(
    value: list[list[str]] | tuple[tuple[str, str, str], ...],
) -> list[list[str]]:
    """Validate a bounded content-free reviewed object/version allowlist."""

    if not isinstance(value, (list, tuple)) or len(value) > 50_000:
        raise ValueError("personal_context_reviewed_lineage_invalid")
    normalized: list[list[str]] = []
    for item in value:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 3
            or any(
                not isinstance(part, str) or not part or len(part) > 512
                for part in item
            )
            or not item[0].startswith("personal_context.")
        ):
            raise ValueError("personal_context_reviewed_lineage_invalid")
        normalized.append([str(part) for part in item])
    return [list(item) for item in sorted({tuple(item) for item in normalized})]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
