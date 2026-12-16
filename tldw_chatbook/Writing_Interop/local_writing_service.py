"""SQLite-backed local writing-suite service."""

from __future__ import annotations

import sqlite3
import threading
import uuid
import json
import hashlib
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from loguru import logger

from tldw_chatbook.DB import declare_store
from tldw_chatbook.Backup_Recovery.participants import (
    core_access,
    core_cached_connection,
    core_getter,
    core_transaction,
    register_core_connection,
)

from tldw_chatbook.Utils.private_paths import lexical_path
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

from .writing_normalizers import normalize_writing_record, normalize_writing_structure


_UNSET = object()

# How long close() waits for operations still running on other threads, and how
# long a new operation waits out an in-flight close. Bounded so a wedged
# operation degrades to a warning instead of hanging application shutdown.
_LIFECYCLE_SETTLE_TIMEOUT = 5.0

# Held connections are keyed by thread id and released by close(). There is no
# dead-thread reaper: the scope service dispatches every backend call onto ONE
# executor thread (see writing_scope_service._backend_executor), so the map
# holds one entry for all UI-driven work. A reaper was tried and removed in
# review -- "dead" via threading.enumerate() cannot see a
# _thread.start_new_thread worker, so it could close a LIVE connection, and
# recycled OS thread ids meant its own trigger never fired.

_ENTITY_TABLES = {
    "project": ("writing_projects", "project"),
    "manuscript": ("writing_manuscripts", "manuscript"),
    "chapter": ("writing_chapters", "chapter"),
    "scene": ("writing_scenes", "scene"),
}

_VERSION_TABLES = {
    "manuscript": ("writing_manuscripts", "manuscript"),
    "chapter": ("writing_chapters", "chapter"),
    "scene": ("writing_scenes", "scene"),
}

_REORDER_ENTITY_TYPES = {
    "parts": "manuscripts",
    "manuscripts": "manuscripts",
    "chapters": "chapters",
    "scenes": "scenes",
}

_JSON_FIELD_COLUMNS = {
    "custom_fields": "custom_fields_json",
    "properties": "properties_json",
    "tags": "tags_json",
}

_WRITING_SCHEMA_VERSION = 1

_HELPER_JOB_TERMINAL_STATUSES = frozenset({"saved", "discarded"})

_HELPER_JOB_SCALAR_FIELDS = frozenset(
    {
        "status",
        "title",
        "prompt",
        "origin_scene_id",
        "origin_scene_title",
        "provider_label",
        "result_markdown",
        "error_message",
        "completed_at",
    }
)

_HELPER_JOB_JSON_FIELDS: dict[str, tuple[str, Any]] = {
    "options": ("options_json", {}),
    "context_snapshot": ("context_snapshot_json", {}),
    "result_payload": ("result_payload_json", {}),
    "saved_target_ids": ("saved_target_ids_json", []),
}


def _thread_cache(store):
    """This thread's cached connection, which backup retirement may close."""
    with store._lifecycle:
        return store._connections.get(threading.get_ident())


@declare_store("writing.local", thread_cache=_thread_cache)
class LocalWritingService:
    """Local-first persistence for projects, manuscripts, chapters, and scenes."""

    def __init__(self, db_path: str | Path):
        self.is_memory_db = str(db_path) == ":memory:"
        self.db_path = Path(":memory:") if self.is_memory_db else lexical_path(db_path)
        self._is_memory = self.is_memory_db
        self._memory_conn: sqlite3.Connection | None = None
        # TASK-21105: file-backed schema creation is deferred to first use.
        # Construction resolves the path only -- no file create, WAL setup,
        # or DDL happens until the first operation calls _connect(). The path
        # itself is still captured eagerly (test harnesses patch
        # get_writing_db_path only around app construction). ``:memory:``
        # stays eager: it costs no disk I/O and its single cached connection
        # is created up front, exactly as before.
        self._schema_ready = False
        self._schema_lock = threading.Lock()
        # TASK-21125: one held connection per thread, keyed by thread id so
        # close() can reach connections it does not own. A ``threading.local``
        # cannot be cleared from another thread, which is what shutdown needs.
        self._connections: dict[int, sqlite3.Connection] = {}
        # Lifecycle gate: operations register here and close() waits for them
        # to settle before it touches any connection.
        self._lifecycle = threading.Condition()
        self._active_operations: dict[int, int] = {}
        self._closing = False
        # Re-entrancy: a nested _transaction() joins the transaction its caller
        # already opened instead of issuing a second BEGIN.
        self._tx_state = threading.local()
        # ``:memory:`` shares one connection across threads, so its
        # transactions must be serialised; file-backed threads each hold
        # their own connection and never contend here.
        self._memory_tx_lock = threading.RLock()
        if self._is_memory:
            self._init_schema()
            self._schema_ready = True

    def _ensure_schema(self) -> None:
        """Create the schema exactly once, on first connection (TASK-21105).

        Single-flight under a lock so concurrent first operations from
        worker threads cannot race the executescript. A failed attempt
        leaves ``_schema_ready`` False so the next operation retries
        instead of latching a half-built store as ready.
        """
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            self._init_schema()
            self._schema_ready = True

    @core_getter
    def _connect(self) -> sqlite3.Connection:
        """Return this thread's held connection, opening it on first use.

        TASK-21125: the service used to open (and GC-leak) a fresh connection
        per operation -- ~9 opens for a single outline click, each paying the
        private seam's artifact verifications. Callers now share one connection
        per thread for the life of the service.
        """
        core_access(self)
        self._ensure_schema()
        if self._is_memory:
            # close() drops the connection AND clears _schema_ready, so the
            # _ensure_schema() above has already rebuilt both. The fallback is
            # defensive only.
            conn = self._memory_conn
            if conn is None:
                conn = self._open_connection()
            return conn

        ident = threading.get_ident()
        with self._lifecycle:
            held = self._connections.get(ident)
            if held is not None and core_cached_connection(self, held) is None:
                self._connections.pop(ident, None)
                held = None
            if held is not None:
                return held

        opened = self._open_connection()
        superseded: sqlite3.Connection | None = None
        with self._lifecycle:
            existing = self._connections.get(ident)
            if existing is not None:
                superseded = opened
                opened = existing
            else:
                self._connections[ident] = opened
        if superseded is not None:
            self._close_quietly(superseded)
        return opened

    def _discard_connection(self, conn: sqlite3.Connection) -> None:
        """Detach a connection this thread can no longer use, and close it."""
        ident = threading.get_ident()
        with self._lifecycle:
            if self._connections.get(ident) is conn:
                self._connections.pop(ident, None)
        self._close_quietly(conn)

    def _open_connection(self) -> sqlite3.Connection:
        """Open a raw connection without the first-use schema ensure.

        ``_init_schema`` must use this directly: it runs inside
        ``_ensure_schema``'s lock, and going through ``_connect`` there
        would deadlock on the non-reentrant lock.

        ``check_same_thread=False`` because held connections are handed to
        whichever worker thread ``asyncio.to_thread`` picked, and
        ``isolation_level=None`` because ``_transaction`` issues explicit
        BEGIN/COMMIT rather than relying on sqlite3's implicit transactions
        (the sanctioned template; exemplar ``DB/Library_Ingest_Jobs_DB.py``).
        """
        if self._is_memory:
            if self._memory_conn is None:
                self._memory_conn = connect_private_sqlite(
                    "writing.local",
                    self.db_path,
                    check_same_thread=False,
                    isolation_level=None,
                )
                self._memory_conn.row_factory = sqlite3.Row
                # synchronous is harmless (and a no-op performance-wise) on an
                # in-memory database; set for uniformity with the file-backed
                # branch below (task-15465).
                self._memory_conn.execute("PRAGMA synchronous = NORMAL")
            return self._memory_conn
        core_access(self)
        conn = connect_private_sqlite(
            "writing.local",
            self.db_path,
            check_same_thread=False,
            isolation_level=None,
        )
        register_core_connection(self, conn)
        try:
            core_access(self)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL")
            # NORMAL is safe under WAL (app-crash-safe; only an OS/power crash can
            # lose the last commit, acceptable for this local writing-suite
            # store) and avoids an fsync per commit (task-15465).
            conn.execute("PRAGMA synchronous = NORMAL")
            core_access(self)
        except BaseException:
            conn.close()
            raise
        return conn

    @core_transaction
    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Run one explicit transaction on this thread's held connection.

        Replaces the old ``with self._connect() as conn:`` form. sqlite3's
        connection context manager is a *transaction* manager, not a closer, so
        that form both leaked the connection and depended on implicit
        transaction control; this issues BEGIN/COMMIT/ROLLBACK itself.

        A rollback that fails is swallowed (type name only) so it can never
        mask the exception that caused it.
        """
        state = self._tx_state
        if getattr(state, "depth", 0):
            # Nested use joins the open transaction: a second BEGIN on the same
            # connection is an error, and splitting the commit would break the
            # caller's atomicity.
            yield state.conn
            return

        self._begin_operation()
        try:
            serialise = self._memory_tx_lock if self._is_memory else None
            if serialise is not None:
                serialise.acquire()
            try:
                conn = self._begin()
                state.depth = 1
                state.conn = conn
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    self._rollback_quietly(conn)
                    raise
                finally:
                    state.depth = 0
                    state.conn = None
            finally:
                if serialise is not None:
                    serialise.release()
        finally:
            self._end_operation()

    def _begin(self) -> sqlite3.Connection:
        """Open a transaction on this thread's connection, healing it if needed.

        Two states can outlive an operation and would otherwise poison the held
        connection for the rest of the process:

        - the connection was closed by ``close()`` between operations -- the
          store re-arms, so the stale handle is dropped and a fresh one opened;
        - a transaction was left open because a COMMIT *and* its ROLLBACK both
          failed -- rolling back here clears it instead of failing every later
          operation on this thread with "within a transaction".

        Both heal once and then retry; a second failure propagates.
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN")
            return conn
        except sqlite3.ProgrammingError:
            self._discard_connection(conn)
            conn = self._connect()
        except sqlite3.OperationalError as exc:
            if "within a transaction" not in str(exc):
                raise
            logger.debug(
                "Local writing store found a transaction left open; clearing it"
            )
            self._rollback_quietly(conn)
        conn.execute("BEGIN")
        return conn

    def _begin_operation(self) -> None:
        """Admit one operation, waiting out an in-flight close()."""
        ident = threading.get_ident()
        with self._lifecycle:
            if self._closing and not self._lifecycle.wait_for(
                lambda: not self._closing, timeout=_LIFECYCLE_SETTLE_TIMEOUT
            ):
                logger.warning(
                    "Local writing store close() did not settle in "
                    f"{_LIFECYCLE_SETTLE_TIMEOUT}s; proceeding with the operation"
                )
            self._active_operations[ident] = self._active_operations.get(ident, 0) + 1

    def _end_operation(self) -> None:
        ident = threading.get_ident()
        with self._lifecycle:
            remaining = self._active_operations.get(ident, 0) - 1
            if remaining > 0:
                self._active_operations[ident] = remaining
            else:
                self._active_operations.pop(ident, None)
            self._lifecycle.notify_all()

    @staticmethod
    def _rollback_quietly(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except Exception as exc:
            # Type name only: rollback failures must never mask (or leak the
            # message of) the error that triggered them.
            logger.debug(f"Local writing store rollback failed: {type(exc).__name__}")

    @staticmethod
    def _close_quietly(conn: sqlite3.Connection) -> None:
        try:
            conn.close()
        except Exception as exc:
            logger.debug(
                f"Local writing store connection close failed: {type(exc).__name__}"
            )

    def close(self) -> None:
        """Close every held connection once in-flight operations have settled.

        TASK-21125: shutdown must not close a connection out from under an
        autosave running on a worker thread, so this waits for operations owned
        by other threads before it touches anything. The store re-arms: a later
        operation transparently reopens.

        If the wait expires, the still-busy threads KEEP their connections
        (review fix: closing them anyway produced ``ProgrammingError: Cannot
        operate on a closed database`` inside the wedged operation, surfacing as
        an unretrieved-task traceback). Those connections are released when the
        operation finishes and the process exits; committed data is already
        durable under WAL and an open transaction rolls back on exit.

        Blocking: this waits up to ``_LIFECYCLE_SETTLE_TIMEOUT``. Callers on the
        event loop must run it through ``asyncio.to_thread`` -- see
        ``TldwCli._close_local_writing_service``.
        """
        ident = threading.get_ident()
        with self._lifecycle:
            if self._closing:
                # Another thread is already closing; let it finish.
                self._lifecycle.wait_for(
                    lambda: not self._closing, timeout=_LIFECYCLE_SETTLE_TIMEOUT
                )
                return
            self._closing = True

        try:
            with self._lifecycle:
                settled = self._lifecycle.wait_for(
                    lambda: (
                        not any(owner != ident for owner in self._active_operations)
                    ),
                    timeout=_LIFECYCLE_SETTLE_TIMEOUT,
                )
                busy = {owner for owner in self._active_operations if owner != ident}
                connections = [
                    conn
                    for owner, conn in list(self._connections.items())
                    if owner not in busy
                ]
                for owner in list(self._connections):
                    if owner not in busy:
                        self._connections.pop(owner, None)
                # The shared in-memory connection can only be released when no
                # other thread is mid-transaction on it.
                memory_conn = None
                if not busy:
                    memory_conn = self._memory_conn
                    self._memory_conn = None
                    if self._is_memory:
                        # The in-memory database dies with its connection, so
                        # the re-armed store has to rebuild the schema.
                        self._schema_ready = False
            if not settled:
                logger.warning(
                    f"Local writing store left {len(busy)} connection(s) open: "
                    "operations were still in flight after "
                    f"{_LIFECYCLE_SETTLE_TIMEOUT}s"
                )
            for conn in connections:
                self._close_quietly(conn)
            if memory_conn is not None:
                self._close_quietly(memory_conn)
        finally:
            with self._lifecycle:
                self._closing = False
                self._lifecycle.notify_all()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    @staticmethod
    def _new_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def _word_count(text: str | None) -> int:
        return len(str(text or "").split())

    @staticmethod
    def _json_dumps(value: Any, default: Any) -> str:
        if value is None:
            value = default
        return json.dumps(value, sort_keys=True)

    @staticmethod
    def _json_loads(value: Any, default: Any) -> Any:
        if value in (None, ""):
            return default
        try:
            return json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return default

    @staticmethod
    def _bool_value(value: Any) -> bool:
        return bool(int(value)) if isinstance(value, int) else bool(value)

    def _prepare_aux_fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        prepared: dict[str, Any] = {}
        for key, value in fields.items():
            column = _JSON_FIELD_COLUMNS.get(key, key)
            if column == "custom_fields_json":
                value = self._json_dumps(value, {})
            elif column == "properties_json":
                value = self._json_dumps(value, {})
            elif column == "tags_json":
                value = self._json_dumps(value, [])
            elif key in {"bidirectional", "is_pov"}:
                value = 1 if value else 0
            prepared[column] = value
        return prepared

    def _normalize_aux_record(self, kind: str, row: dict[str, Any]) -> dict[str, Any]:
        payload = dict(row)
        if "custom_fields_json" in payload:
            payload["custom_fields"] = self._json_loads(
                payload.pop("custom_fields_json"), {}
            )
        if "properties_json" in payload:
            payload["properties"] = self._json_loads(payload.pop("properties_json"), {})
        if "tags_json" in payload:
            payload["tags"] = self._json_loads(payload.pop("tags_json"), [])
        if "findings_json" in payload:
            payload["findings"] = self._json_loads(payload.pop("findings_json"), [])
        if "metrics_json" in payload:
            payload["metrics"] = self._json_loads(payload.pop("metrics_json"), {})
        if "deleted" in payload:
            payload["deleted"] = self._bool_value(payload["deleted"])
        if "stale" in payload:
            payload["stale"] = self._bool_value(payload["stale"])
        if "bidirectional" in payload:
            payload["bidirectional"] = self._bool_value(payload["bidirectional"])
        if "is_pov" in payload:
            payload["is_pov"] = self._bool_value(payload["is_pov"])
        return normalize_writing_record("local", kind, payload)

    def _update_aux_row(
        self,
        *,
        table: str,
        item_id: str,
        label: str,
        kind: str,
        expected_version: int | None,
        fields: dict[str, Any],
    ) -> dict[str, Any]:
        row = self._update_row(
            table=table,
            item_id=item_id,
            label=label,
            expected_version=expected_version,
            fields=self._prepare_aux_fields(fields),
        )
        return self._normalize_aux_record(kind, row)

    def _init_schema(self) -> None:
        # Raw connection: runs under _ensure_schema's lock (TASK-21105), and is
        # closed here rather than left to the garbage collector (TASK-21125).
        # ``executescript`` disregards isolation_level and commits as it goes,
        # exactly as it did under the old ``with conn:`` form.
        conn = self._open_connection()
        try:
            current_version = int(
                conn.execute("PRAGMA user_version").fetchone()[0] or 0
            )
            if current_version > _WRITING_SCHEMA_VERSION:
                raise RuntimeError(
                    f"writing database schema version {current_version} is newer than "
                    f"this build supports ({_WRITING_SCHEMA_VERSION}); update the "
                    "application before opening this database"
                )
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS writing_projects (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    subtitle TEXT,
                    author TEXT,
                    genre TEXT,
                    status TEXT NOT NULL DEFAULT 'draft',
                    synopsis TEXT,
                    target_word_count INTEGER,
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    word_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS writing_manuscripts (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sort_order REAL NOT NULL DEFAULT 0,
                    synopsis TEXT,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                CREATE TABLE IF NOT EXISTS writing_chapters (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    manuscript_id TEXT,
                    title TEXT NOT NULL,
                    sort_order REAL NOT NULL DEFAULT 0,
                    synopsis TEXT,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(manuscript_id) REFERENCES writing_manuscripts(id)
                );
                CREATE TABLE IF NOT EXISTS writing_scenes (
                    id TEXT PRIMARY KEY,
                    chapter_id TEXT,
                    manuscript_id TEXT,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sort_order REAL NOT NULL DEFAULT 0,
                    content_markdown TEXT NOT NULL DEFAULT '',
                    synopsis TEXT,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(chapter_id) REFERENCES writing_chapters(id),
                    FOREIGN KEY(manuscript_id) REFERENCES writing_manuscripts(id),
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                CREATE TABLE IF NOT EXISTS writing_versions (
                    id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    version_number INTEGER NOT NULL,
                    label TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    UNIQUE(entity_type, entity_id, version_number)
                );
                CREATE TABLE IF NOT EXISTS writing_characters (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'supporting',
                    cast_group TEXT,
                    full_name TEXT,
                    age TEXT,
                    gender TEXT,
                    appearance TEXT,
                    personality TEXT,
                    backstory TEXT,
                    motivation TEXT,
                    arc_summary TEXT,
                    notes TEXT,
                    custom_fields_json TEXT NOT NULL DEFAULT '{}',
                    sort_order REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                CREATE TABLE IF NOT EXISTS writing_relationships (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    from_character_id TEXT NOT NULL,
                    to_character_id TEXT NOT NULL,
                    relationship_type TEXT NOT NULL,
                    description TEXT,
                    bidirectional INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(from_character_id) REFERENCES writing_characters(id),
                    FOREIGN KEY(to_character_id) REFERENCES writing_characters(id)
                );
                CREATE TABLE IF NOT EXISTS writing_world_info (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT,
                    parent_id TEXT,
                    properties_json TEXT NOT NULL DEFAULT '{}',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    sort_order REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(parent_id) REFERENCES writing_world_info(id)
                );
                CREATE TABLE IF NOT EXISTS writing_plot_lines (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    color TEXT,
                    sort_order REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                CREATE TABLE IF NOT EXISTS writing_plot_events (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    plot_line_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    scene_id TEXT,
                    chapter_id TEXT,
                    event_type TEXT NOT NULL DEFAULT 'plot',
                    sort_order REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(plot_line_id) REFERENCES writing_plot_lines(id),
                    FOREIGN KEY(scene_id) REFERENCES writing_scenes(id),
                    FOREIGN KEY(chapter_id) REFERENCES writing_chapters(id)
                );
                CREATE TABLE IF NOT EXISTS writing_plot_holes (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    severity TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'open',
                    resolution TEXT,
                    scene_id TEXT,
                    chapter_id TEXT,
                    plot_line_id TEXT,
                    detected_by TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(scene_id) REFERENCES writing_scenes(id),
                    FOREIGN KEY(chapter_id) REFERENCES writing_chapters(id),
                    FOREIGN KEY(plot_line_id) REFERENCES writing_plot_lines(id)
                );
                CREATE TABLE IF NOT EXISTS writing_citations (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    scene_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT,
                    source_title TEXT,
                    excerpt TEXT,
                    query_used TEXT,
                    anchor_offset INTEGER,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id),
                    FOREIGN KEY(scene_id) REFERENCES writing_scenes(id)
                );
                CREATE TABLE IF NOT EXISTS writing_scene_characters (
                    scene_id TEXT NOT NULL,
                    character_id TEXT NOT NULL,
                    is_pov INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    PRIMARY KEY(scene_id, character_id),
                    FOREIGN KEY(scene_id) REFERENCES writing_scenes(id),
                    FOREIGN KEY(character_id) REFERENCES writing_characters(id)
                );
                CREATE TABLE IF NOT EXISTS writing_scene_world_info (
                    scene_id TEXT NOT NULL,
                    world_info_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    PRIMARY KEY(scene_id, world_info_id),
                    FOREIGN KEY(scene_id) REFERENCES writing_scenes(id),
                    FOREIGN KEY(world_info_id) REFERENCES writing_world_info(id)
                );
                CREATE TABLE IF NOT EXISTS writing_analyses (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    scope_type TEXT NOT NULL,
                    scope_id TEXT NOT NULL,
                    analysis_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'completed',
                    summary TEXT NOT NULL,
                    findings_json TEXT NOT NULL DEFAULT '[]',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    provider TEXT,
                    model TEXT,
                    source_hash TEXT NOT NULL,
                    stale INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                CREATE TABLE IF NOT EXISTS writing_helper_jobs (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL DEFAULT 'local',
                    project_id TEXT NOT NULL,
                    origin_scene_id TEXT,
                    origin_scene_title TEXT,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    title TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    options_json TEXT NOT NULL DEFAULT '{}',
                    context_snapshot_json TEXT NOT NULL DEFAULT '{}',
                    provider_label TEXT,
                    result_markdown TEXT,
                    result_payload_json TEXT NOT NULL DEFAULT '{}',
                    saved_target_ids_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_writing_helper_jobs_scope
                    ON writing_helper_jobs (source, project_id, status, updated_at DESC);
                """
            )
            self._ensure_direct_scene_schema(conn)
            if current_version < _WRITING_SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {_WRITING_SCHEMA_VERSION}")
        finally:
            if conn is not self._memory_conn:
                self._close_quietly(conn)

    def _ensure_direct_scene_schema(self, conn: sqlite3.Connection) -> None:
        columns = {
            row["name"]: row
            for row in conn.execute("PRAGMA table_info(writing_scenes)").fetchall()
        }
        chapter_column = columns.get("chapter_id")
        if chapter_column is not None and int(chapter_column["notnull"] or 0):
            manuscript_expr = "manuscript_id" if "manuscript_id" in columns else "NULL"
            conn.executescript(
                f"""
                ALTER TABLE writing_scenes RENAME TO writing_scenes_legacy;
                CREATE TABLE writing_scenes (
                    id TEXT PRIMARY KEY,
                    chapter_id TEXT,
                    manuscript_id TEXT,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sort_order REAL NOT NULL DEFAULT 0,
                    content_markdown TEXT NOT NULL DEFAULT '',
                    synopsis TEXT,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    last_modified TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    client_id TEXT NOT NULL DEFAULT 'local',
                    version INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY(chapter_id) REFERENCES writing_chapters(id),
                    FOREIGN KEY(manuscript_id) REFERENCES writing_manuscripts(id),
                    FOREIGN KEY(project_id) REFERENCES writing_projects(id)
                );
                INSERT INTO writing_scenes (
                    id, chapter_id, manuscript_id, project_id, title, sort_order,
                    content_markdown, synopsis, word_count, status, created_at,
                    last_modified, deleted, client_id, version
                )
                SELECT
                    id, chapter_id, {manuscript_expr}, project_id, title, sort_order,
                    content_markdown, synopsis, word_count, status, created_at,
                    last_modified, deleted, client_id, version
                FROM writing_scenes_legacy;
                DROP TABLE writing_scenes_legacy;
                """
            )
            return
        if "manuscript_id" not in columns:
            conn.execute("ALTER TABLE writing_scenes ADD COLUMN manuscript_id TEXT")

    def _fetch_one(self, table: str, item_id: str) -> dict[str, Any] | None:
        with self._transaction() as conn:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE id = ? AND deleted = 0",
                (item_id,),
            ).fetchone()
        return dict(row) if row else None

    def _require_one(self, table: str, item_id: str, label: str) -> dict[str, Any]:
        row = self._fetch_one(table, item_id)
        if not row:
            raise ValueError(f"{label} not found")
        return row

    def _require_project_match(
        self,
        table: str,
        item_id: str,
        label: str,
        project_id: str,
    ) -> dict[str, Any]:
        row = self._require_one(table, item_id, label)
        if row.get("project_id") != project_id:
            raise ValueError(f"{label} does not belong to project")
        return row

    def _fetch_deleted_one(self, table: str, item_id: str) -> dict[str, Any] | None:
        with self._transaction() as conn:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE id = ? AND deleted = 1",
                (item_id,),
            ).fetchone()
        return dict(row) if row else None

    def _require_deleted_one(
        self, table: str, item_id: str, label: str
    ) -> dict[str, Any]:
        row = self._fetch_deleted_one(table, item_id)
        if not row:
            raise ValueError(f"{label} not found in trash")
        return row

    @staticmethod
    def _check_version(row: dict[str, Any], expected_version: int | None) -> None:
        if expected_version is not None and int(row["version"]) != int(
            expected_version
        ):
            raise ValueError("version conflict")

    def _update_row(
        self,
        *,
        table: str,
        item_id: str,
        label: str,
        expected_version: int | None,
        fields: dict[str, Any],
    ) -> dict[str, Any]:
        row = self._require_one(table, item_id, label)
        self._check_version(row, expected_version)
        updates = dict(fields)
        if not updates:
            return row
        updates["last_modified"] = self._now()
        updates["version"] = int(row["version"]) + 1
        assignments = ", ".join(f"{key} = ?" for key in updates)
        with self._transaction() as conn:
            conn.execute(
                f"UPDATE {table} SET {assignments} WHERE id = ?",
                (*updates.values(), item_id),
            )
        return self._require_one(table, item_id, label)

    def _soft_delete(
        self, table: str, item_id: str, label: str, expected_version: int | None
    ) -> bool:
        row = self._require_one(table, item_id, label)
        self._check_version(row, expected_version)
        with self._transaction() as conn:
            conn.execute(
                f"UPDATE {table} SET deleted = 1, last_modified = ?, version = ? WHERE id = ?",
                (self._now(), int(row["version"]) + 1, item_id),
            )
        return True

    @staticmethod
    def _normalize_version(row: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(row["payload_json"])
        record = {
            "id": row["id"],
            "entity_type": row["entity_type"],
            "entity_id": row["entity_id"],
            "version_number": row["version_number"],
            "label": row.get("label"),
            "payload": payload,
            "created_at": row["created_at"],
            "client_id": row.get("client_id") or "local",
        }
        return normalize_writing_record("local", "version", record)

    @staticmethod
    def _validate_version_entity_type(entity_type: str) -> tuple[str, str]:
        try:
            return _VERSION_TABLES[entity_type]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported writing version entity type: {entity_type}"
            ) from exc

    @staticmethod
    def _validate_entity_type(entity_type: str) -> tuple[str, str]:
        try:
            return _ENTITY_TABLES[entity_type]
        except KeyError as exc:
            raise ValueError(f"Unsupported writing entity type: {entity_type}") from exc

    def _version_payload_for(self, entity_type: str, entity_id: str) -> dict[str, Any]:
        table, label = self._validate_version_entity_type(entity_type)
        row = self._require_one(table, entity_id, label)
        if entity_type == "scene":
            return {
                "title": row["title"],
                "chapter_id": row["chapter_id"],
                "manuscript_id": row.get("manuscript_id"),
                "project_id": row["project_id"],
                "sort_order": row["sort_order"],
                "content_markdown": row["content_markdown"],
                "synopsis": row.get("synopsis"),
                "word_count": row["word_count"],
                "status": row["status"],
            }
        if entity_type == "chapter":
            scenes = self.list_scenes(entity_id)
            return {
                "title": row["title"],
                "project_id": row["project_id"],
                "manuscript_id": row.get("manuscript_id"),
                "sort_order": row["sort_order"],
                "synopsis": row.get("synopsis"),
                "word_count": row["word_count"],
                "status": row["status"],
                "scene_ids": [scene["id"] for scene in scenes],
                "rendered_markdown": "\n\n".join(
                    scene.get("content_markdown") or "" for scene in scenes
                ).strip(),
            }
        chapters = self.list_chapters(row["project_id"], manuscript_id=entity_id)
        direct_scenes = self.list_scenes(manuscript_id=entity_id)
        rendered_parts: list[str] = []
        for chapter in chapters:
            rendered_parts.extend(
                scene.get("content_markdown") or ""
                for scene in self.list_scenes(chapter["id"])
            )
        rendered_parts.extend(
            scene.get("content_markdown") or "" for scene in direct_scenes
        )
        return {
            "title": row["title"],
            "project_id": row["project_id"],
            "sort_order": row["sort_order"],
            "synopsis": row.get("synopsis"),
            "word_count": row["word_count"],
            "chapter_ids": [chapter["id"] for chapter in chapters],
            "scene_ids": [scene["id"] for scene in direct_scenes],
            "rendered_markdown": "\n\n".join(rendered_parts).strip(),
        }

    def _next_version_number(self, entity_type: str, entity_id: str) -> int:
        with self._transaction() as conn:
            current = conn.execute(
                """
                SELECT MAX(version_number) AS max_version
                FROM writing_versions
                WHERE entity_type = ? AND entity_id = ?
                """,
                (entity_type, entity_id),
            ).fetchone()
        return int(current["max_version"] or 0) + 1

    def create_version(
        self, entity_type: str, entity_id: str, *, label: str | None = None
    ) -> dict[str, Any]:
        self._validate_version_entity_type(entity_type)
        version_id = self._new_id()
        now = self._now()
        version_number = self._next_version_number(entity_type, entity_id)
        payload = self._version_payload_for(entity_type, entity_id)
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_versions (
                    id, entity_type, entity_id, version_number, label, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    entity_type,
                    entity_id,
                    version_number,
                    label,
                    json.dumps(payload, sort_keys=True),
                    now,
                ),
            )
        return self.get_version(entity_type, entity_id, version_number)

    def list_versions(self, entity_type: str, entity_id: str) -> list[dict[str, Any]]:
        self._validate_version_entity_type(entity_type)
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_versions
                WHERE entity_type = ? AND entity_id = ?
                ORDER BY version_number DESC
                """,
                (entity_type, entity_id),
            ).fetchall()
        return [self._normalize_version(dict(row)) for row in rows]

    def get_version(
        self, entity_type: str, entity_id: str, version_number: int
    ) -> dict[str, Any]:
        self._validate_version_entity_type(entity_type)
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM writing_versions
                WHERE entity_type = ? AND entity_id = ? AND version_number = ?
                """,
                (entity_type, entity_id, version_number),
            ).fetchone()
        if not row:
            raise ValueError("writing version not found")
        return self._normalize_version(dict(row))

    def restore_version(
        self,
        entity_type: str,
        entity_id: str,
        version_number: int,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        version = self.get_version(entity_type, entity_id, version_number)
        payload = version["payload"]
        if entity_type == "scene":
            current = self._require_one("writing_scenes", entity_id, "scene")
            if payload.get("chapter_id") != current["chapter_id"] or payload.get(
                "manuscript_id"
            ) != current.get("manuscript_id"):
                raise ValueError("cannot restore scene version across parents")
            return self.update_scene(
                entity_id,
                expected_version=expected_version,
                title=payload["title"],
                sort_order=payload["sort_order"],
                content_markdown=payload["content_markdown"],
                synopsis=payload.get("synopsis"),
                status=payload["status"],
            )
        if entity_type == "chapter":
            return self.update_chapter(
                entity_id,
                expected_version=expected_version,
                title=payload["title"],
                manuscript_id=payload.get("manuscript_id"),
                sort_order=payload["sort_order"],
                synopsis=payload.get("synopsis"),
                status=payload["status"],
            )
        return self.update_manuscript(
            entity_id,
            expected_version=expected_version,
            title=payload["title"],
            sort_order=payload["sort_order"],
            synopsis=payload.get("synopsis"),
        )

    def list_trash(self, *, entity_type: str | None = None) -> list[dict[str, Any]]:
        entity_items = (
            [(entity_type, *self._validate_entity_type(entity_type))]
            if entity_type is not None
            else [(kind, *table_info) for kind, table_info in _ENTITY_TABLES.items()]
        )
        records: list[dict[str, Any]] = []
        with self._transaction() as conn:
            for kind, table, _label in entity_items:
                rows = conn.execute(
                    f"SELECT * FROM {table} WHERE deleted = 1 ORDER BY last_modified DESC"
                ).fetchall()
                records.extend(
                    normalize_writing_record("local", kind, dict(row)) for row in rows
                )
        return records

    def restore_trash(
        self,
        entity_type: str,
        entity_id: str,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        table, label = self._validate_entity_type(entity_type)
        row = self._require_deleted_one(table, entity_id, label)
        self._check_version(row, expected_version)
        with self._transaction() as conn:
            conn.execute(
                f"UPDATE {table} SET deleted = 0, last_modified = ?, version = ? WHERE id = ?",
                (self._now(), int(row["version"]) + 1, entity_id),
            )
        return normalize_writing_record(
            "local",
            entity_type,
            self._require_one(table, entity_id, label),
        )

    def reorder_entities(
        self, project_id: str, entity_type: str, items: list[dict[str, Any]]
    ) -> bool:
        self._require_one("writing_projects", project_id, "project")
        normalized_type = _REORDER_ENTITY_TYPES.get(entity_type)
        if normalized_type is None:
            raise ValueError(f"Unsupported writing reorder entity type: {entity_type}")
        if not items:
            raise ValueError("reorder items cannot be empty")

        for item in items:
            item_id = item["id"]
            expected_version = item.get("version")
            sort_order = item["sort_order"]

            if normalized_type == "manuscripts":
                row = self._require_one("writing_manuscripts", item_id, "manuscript")
                if row["project_id"] != project_id:
                    raise ValueError("manuscript does not belong to project")
                self._update_row(
                    table="writing_manuscripts",
                    item_id=item_id,
                    label="manuscript",
                    expected_version=expected_version,
                    fields={"sort_order": sort_order},
                )
                continue

            if normalized_type == "chapters":
                row = self._require_one("writing_chapters", item_id, "chapter")
                if row["project_id"] != project_id:
                    raise ValueError("chapter does not belong to project")
                fields: dict[str, Any] = {"sort_order": sort_order}
                if "new_parent_id" in item:
                    new_parent_id = item.get("new_parent_id")
                    if new_parent_id is not None:
                        manuscript = self._require_one(
                            "writing_manuscripts", new_parent_id, "manuscript"
                        )
                        if manuscript["project_id"] != project_id:
                            raise ValueError(
                                "target manuscript does not belong to project"
                            )
                    fields["manuscript_id"] = new_parent_id
                self._update_row(
                    table="writing_chapters",
                    item_id=item_id,
                    label="chapter",
                    expected_version=expected_version,
                    fields=fields,
                )
                continue

            row = self._require_one("writing_scenes", item_id, "scene")
            if row["project_id"] != project_id:
                raise ValueError("scene does not belong to project")
            fields = {"sort_order": sort_order}
            if "new_parent_id" in item:
                chapter = self._require_one(
                    "writing_chapters", item["new_parent_id"], "chapter"
                )
                if chapter["project_id"] != project_id:
                    raise ValueError("target chapter does not belong to project")
                fields["chapter_id"] = item["new_parent_id"]
                fields["project_id"] = chapter["project_id"]
            self._update_row(
                table="writing_scenes",
                item_id=item_id,
                label="scene",
                expected_version=expected_version,
                fields=fields,
            )
        return True

    def create_project(self, *, title: str, **kwargs: Any) -> dict[str, Any]:
        project_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_projects (
                    id, title, subtitle, author, genre, status, synopsis,
                    target_word_count, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    title,
                    kwargs.get("subtitle"),
                    kwargs.get("author"),
                    kwargs.get("genre"),
                    kwargs.get("status") or "draft",
                    kwargs.get("synopsis"),
                    kwargs.get("target_word_count"),
                    now,
                    now,
                ),
            )
        return normalize_writing_record(
            "local",
            "project",
            self._require_one("writing_projects", project_id, "project"),
        )

    def list_projects(
        self, *, limit: int = 100, offset: int = 0, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM writing_projects WHERE deleted = 0"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY last_modified DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [normalize_writing_record("local", "project", dict(row)) for row in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_projects", project_id)
        return normalize_writing_record("local", "project", row) if row else None

    def update_project(
        self, project_id: str, *, expected_version: int | None = None, **fields: Any
    ) -> dict[str, Any]:
        row = self._update_row(
            table="writing_projects",
            item_id=project_id,
            label="project",
            expected_version=expected_version,
            fields=fields,
        )
        return normalize_writing_record("local", "project", row)

    def delete_project(
        self, project_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_projects", project_id, "project", expected_version
        )

    def create_manuscript(
        self, project_id: str, *, title: str, **kwargs: Any
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        manuscript_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_manuscripts (
                    id, project_id, title, sort_order, synopsis, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manuscript_id,
                    project_id,
                    title,
                    kwargs.get("sort_order") or 0.0,
                    kwargs.get("synopsis"),
                    now,
                    now,
                ),
            )
        return normalize_writing_record(
            "local",
            "manuscript",
            self._require_one("writing_manuscripts", manuscript_id, "manuscript"),
        )

    def list_manuscripts(self, project_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_manuscripts
                WHERE project_id = ? AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """,
                (project_id,),
            ).fetchall()
        return [
            normalize_writing_record("local", "manuscript", dict(row)) for row in rows
        ]

    def get_manuscript(self, manuscript_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_manuscripts", manuscript_id)
        return normalize_writing_record("local", "manuscript", row) if row else None

    def update_manuscript(
        self,
        manuscript_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        row = self._update_row(
            table="writing_manuscripts",
            item_id=manuscript_id,
            label="manuscript",
            expected_version=expected_version,
            fields=fields,
        )
        return normalize_writing_record("local", "manuscript", row)

    def delete_manuscript(
        self, manuscript_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_manuscripts", manuscript_id, "manuscript", expected_version
        )

    def create_chapter(
        self,
        project_id: str,
        *,
        title: str,
        manuscript_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        if manuscript_id is not None:
            self._require_one("writing_manuscripts", manuscript_id, "manuscript")
        chapter_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_chapters (
                    id, project_id, manuscript_id, title, sort_order, synopsis,
                    status, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chapter_id,
                    project_id,
                    manuscript_id,
                    title,
                    kwargs.get("sort_order") or 0.0,
                    kwargs.get("synopsis"),
                    kwargs.get("status") or "draft",
                    now,
                    now,
                ),
            )
        return normalize_writing_record(
            "local",
            "chapter",
            self._require_one("writing_chapters", chapter_id, "chapter"),
        )

    def list_chapters(
        self, project_id: str, manuscript_id: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM writing_chapters WHERE project_id = ? AND deleted = 0"
        params: list[Any] = [project_id]
        if manuscript_id is not None:
            sql += " AND manuscript_id = ?"
            params.append(manuscript_id)
        sql += " ORDER BY sort_order ASC, created_at ASC"
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [normalize_writing_record("local", "chapter", dict(row)) for row in rows]

    def get_chapter(self, chapter_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_chapters", chapter_id)
        return normalize_writing_record("local", "chapter", row) if row else None

    def update_chapter(
        self,
        chapter_id: str,
        *,
        expected_version: int | None = None,
        manuscript_id: Any = _UNSET,
        **fields: Any,
    ) -> dict[str, Any]:
        if manuscript_id is not _UNSET:
            if manuscript_id is not None:
                chapter = self._require_one("writing_chapters", chapter_id, "chapter")
                manuscript = self._require_one(
                    "writing_manuscripts", manuscript_id, "manuscript"
                )
                if chapter["project_id"] != manuscript["project_id"]:
                    raise ValueError(
                        "The target manuscript does not belong to this writing project."
                    )
            fields["manuscript_id"] = manuscript_id
        row = self._update_row(
            table="writing_chapters",
            item_id=chapter_id,
            label="chapter",
            expected_version=expected_version,
            fields=fields,
        )
        return normalize_writing_record("local", "chapter", row)

    def delete_chapter(
        self, chapter_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_chapters", chapter_id, "chapter", expected_version
        )

    def create_scene(
        self,
        chapter_id: str | None,
        *,
        title: str,
        content_markdown: str = "",
        manuscript_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if chapter_id is None and manuscript_id is None:
            raise ValueError("scene requires a chapter_id or manuscript_id")
        if chapter_id is not None and manuscript_id is not None:
            raise ValueError("scene cannot have both chapter_id and manuscript_id")
        if chapter_id is not None:
            chapter = self._require_one("writing_chapters", chapter_id, "chapter")
            project_id = chapter["project_id"]
        else:
            manuscript = self._require_one(
                "writing_manuscripts", manuscript_id, "manuscript"
            )
            project_id = manuscript["project_id"]
        scene_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_scenes (
                    id, chapter_id, manuscript_id, project_id, title, sort_order, content_markdown,
                    synopsis, word_count, status, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scene_id,
                    chapter_id,
                    manuscript_id,
                    project_id,
                    title,
                    kwargs.get("sort_order") or 0.0,
                    content_markdown,
                    kwargs.get("synopsis"),
                    self._word_count(content_markdown),
                    kwargs.get("status") or "draft",
                    now,
                    now,
                ),
            )
        return normalize_writing_record(
            "local", "scene", self._require_one("writing_scenes", scene_id, "scene")
        )

    def list_scenes(
        self,
        chapter_id: str | None = None,
        *,
        manuscript_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if chapter_id is None and manuscript_id is None:
            raise ValueError("scene listing requires a chapter_id or manuscript_id")
        if chapter_id is not None and manuscript_id is not None:
            raise ValueError(
                "scene listing cannot specify both chapter_id and manuscript_id"
            )
        if chapter_id is not None:
            sql = """
                SELECT * FROM writing_scenes
                WHERE chapter_id = ? AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """
            params = (chapter_id,)
        else:
            sql = """
                SELECT * FROM writing_scenes
                WHERE manuscript_id = ? AND chapter_id IS NULL AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """
            params = (manuscript_id,)
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [normalize_writing_record("local", "scene", dict(row)) for row in rows]

    def get_scene(self, scene_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_scenes", scene_id)
        return normalize_writing_record("local", "scene", row) if row else None

    def update_scene(
        self, scene_id: str, *, expected_version: int | None = None, **fields: Any
    ) -> dict[str, Any]:
        if "chapter_id" in fields or "manuscript_id" in fields:
            current = self._require_one("writing_scenes", scene_id, "scene")
            chapter = fields.get("chapter_id", current["chapter_id"])
            manuscript = fields.get("manuscript_id", current["manuscript_id"])
            if (chapter is None) == (manuscript is None):
                raise ValueError(
                    "A scene must have exactly one chapter or manuscript parent."
                )
            if chapter is not None:
                parent = self._require_one("writing_chapters", chapter, "chapter")
            else:
                parent = self._require_one(
                    "writing_manuscripts", manuscript, "manuscript"
                )
            if parent["project_id"] != current["project_id"]:
                raise ValueError(
                    "The target parent does not belong to this writing project."
                )
        if "content_markdown" in fields and fields["content_markdown"] is not None:
            fields["word_count"] = self._word_count(fields["content_markdown"])
        row = self._update_row(
            table="writing_scenes",
            item_id=scene_id,
            label="scene",
            expected_version=expected_version,
            fields=fields,
        )
        return normalize_writing_record("local", "scene", row)

    def delete_scene(
        self, scene_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete("writing_scenes", scene_id, "scene", expected_version)

    def get_structure(self, project_id: str) -> dict[str, Any]:
        manuscripts = []
        for manuscript in self.list_manuscripts(project_id):
            chapters = self.list_chapters(project_id, manuscript_id=manuscript["id"])
            for chapter in chapters:
                chapter["scenes"] = self.list_scenes(chapter["id"])
            manuscript["chapters"] = chapters
            manuscript["scenes"] = self.list_scenes(manuscript_id=manuscript["id"])
            manuscripts.append(manuscript)
        unassigned = [
            chapter
            for chapter in self.list_chapters(project_id)
            if chapter.get("manuscript_id") is None
        ]
        for chapter in unassigned:
            chapter["scenes"] = self.list_scenes(chapter["id"])
        return normalize_writing_structure(
            "local",
            {
                "project_id": project_id,
                "manuscripts": manuscripts,
                "unassigned_chapters": unassigned,
            },
        )

    def create_character(
        self, project_id: str, *, name: str, **kwargs: Any
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        character_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_characters (
                    id, project_id, name, role, cast_group, full_name, age, gender,
                    appearance, personality, backstory, motivation, arc_summary, notes,
                    custom_fields_json, sort_order, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    character_id,
                    project_id,
                    name,
                    kwargs.get("role") or "supporting",
                    kwargs.get("cast_group"),
                    kwargs.get("full_name"),
                    kwargs.get("age"),
                    kwargs.get("gender"),
                    kwargs.get("appearance"),
                    kwargs.get("personality"),
                    kwargs.get("backstory"),
                    kwargs.get("motivation"),
                    kwargs.get("arc_summary"),
                    kwargs.get("notes"),
                    self._json_dumps(kwargs.get("custom_fields"), {}),
                    kwargs.get("sort_order") or 0.0,
                    now,
                    now,
                ),
            )
        return self.get_character(character_id)

    def list_characters(
        self,
        project_id: str,
        *,
        role: str | None = None,
        cast_group: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM writing_characters WHERE project_id = ? AND deleted = 0"
        params: list[Any] = [project_id]
        if role is not None:
            sql += " AND role = ?"
            params.append(role)
        if cast_group is not None:
            sql += " AND cast_group = ?"
            params.append(cast_group)
        sql += " ORDER BY sort_order ASC, created_at ASC"
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._normalize_aux_record("character", dict(row)) for row in rows]

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_characters", character_id)
        return self._normalize_aux_record("character", row) if row else None

    def update_character(
        self,
        character_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        return self._update_aux_row(
            table="writing_characters",
            item_id=character_id,
            label="character",
            kind="character",
            expected_version=expected_version,
            fields=fields,
        )

    def delete_character(
        self, character_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_characters", character_id, "character", expected_version
        )

    def create_relationship(self, project_id: str, **fields: Any) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        from_character = self._require_project_match(
            "writing_characters",
            fields["from_character_id"],
            "from character",
            project_id,
        )
        to_character = self._require_project_match(
            "writing_characters",
            fields["to_character_id"],
            "to character",
            project_id,
        )
        relationship_id = fields.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_relationships (
                    id, project_id, from_character_id, to_character_id, relationship_type,
                    description, bidirectional, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    relationship_id,
                    project_id,
                    from_character["id"],
                    to_character["id"],
                    fields["relationship_type"],
                    fields.get("description"),
                    1 if fields.get("bidirectional", True) else 0,
                    now,
                    now,
                ),
            )
        return self._normalize_aux_record(
            "relationship",
            self._require_one("writing_relationships", relationship_id, "relationship"),
        )

    def list_relationships(self, project_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_relationships
                WHERE project_id = ? AND deleted = 0
                ORDER BY created_at ASC
                """,
                (project_id,),
            ).fetchall()
        return [self._normalize_aux_record("relationship", dict(row)) for row in rows]

    def delete_relationship(
        self, relationship_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_relationships", relationship_id, "relationship", expected_version
        )

    def create_world_info(
        self, project_id: str, *, kind: str, name: str, **kwargs: Any
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        parent_id = kwargs.get("parent_id")
        if parent_id is not None:
            self._require_project_match(
                "writing_world_info", parent_id, "world info parent", project_id
            )
        item_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_world_info (
                    id, project_id, kind, name, description, parent_id, properties_json,
                    tags_json, sort_order, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    project_id,
                    kind,
                    name,
                    kwargs.get("description"),
                    parent_id,
                    self._json_dumps(kwargs.get("properties"), {}),
                    self._json_dumps(kwargs.get("tags"), []),
                    kwargs.get("sort_order") or 0.0,
                    now,
                    now,
                ),
            )
        return self.get_world_info(item_id)

    def list_world_info(
        self, project_id: str, *, kind: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM writing_world_info WHERE project_id = ? AND deleted = 0"
        params: list[Any] = [project_id]
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        sql += " ORDER BY sort_order ASC, created_at ASC"
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._normalize_aux_record("world_info", dict(row)) for row in rows]

    def get_world_info(self, item_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_world_info", item_id)
        return self._normalize_aux_record("world_info", row) if row else None

    def update_world_info(
        self,
        item_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        row = self._require_one("writing_world_info", item_id, "world info")
        parent_id = fields.get("parent_id", _UNSET)
        if parent_id not in (_UNSET, None):
            self._require_project_match(
                "writing_world_info", parent_id, "world info parent", row["project_id"]
            )
        return self._update_aux_row(
            table="writing_world_info",
            item_id=item_id,
            label="world info",
            kind="world_info",
            expected_version=expected_version,
            fields=fields,
        )

    def delete_world_info(
        self, item_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_world_info", item_id, "world info", expected_version
        )

    def create_plot_line(
        self, project_id: str, *, title: str, **kwargs: Any
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        plot_line_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_plot_lines (
                    id, project_id, title, description, status, color, sort_order,
                    created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plot_line_id,
                    project_id,
                    title,
                    kwargs.get("description"),
                    kwargs.get("status") or "active",
                    kwargs.get("color"),
                    kwargs.get("sort_order") or 0.0,
                    now,
                    now,
                ),
            )
        return self.get_plot_line(plot_line_id)

    def list_plot_lines(self, project_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_plot_lines
                WHERE project_id = ? AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """,
                (project_id,),
            ).fetchall()
        return [self._normalize_aux_record("plot_line", dict(row)) for row in rows]

    def get_plot_line(self, plot_line_id: str) -> dict[str, Any] | None:
        row = self._fetch_one("writing_plot_lines", plot_line_id)
        return self._normalize_aux_record("plot_line", row) if row else None

    def update_plot_line(
        self,
        plot_line_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        return self._update_aux_row(
            table="writing_plot_lines",
            item_id=plot_line_id,
            label="plot line",
            kind="plot_line",
            expected_version=expected_version,
            fields=fields,
        )

    def delete_plot_line(
        self, plot_line_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_plot_lines", plot_line_id, "plot line", expected_version
        )

    def _validate_plot_event_refs(
        self, project_id: str, fields: dict[str, Any]
    ) -> None:
        scene_id = fields.get("scene_id", _UNSET)
        chapter_id = fields.get("chapter_id", _UNSET)
        if scene_id not in (_UNSET, None):
            self._require_project_match("writing_scenes", scene_id, "scene", project_id)
        if chapter_id not in (_UNSET, None):
            self._require_project_match(
                "writing_chapters", chapter_id, "chapter", project_id
            )

    def create_plot_event(
        self, plot_line_id: str, *, title: str, **kwargs: Any
    ) -> dict[str, Any]:
        plot_line = self._require_one("writing_plot_lines", plot_line_id, "plot line")
        project_id = plot_line["project_id"]
        self._validate_plot_event_refs(project_id, kwargs)
        plot_event_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_plot_events (
                    id, project_id, plot_line_id, title, description, scene_id,
                    chapter_id, event_type, sort_order, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plot_event_id,
                    project_id,
                    plot_line_id,
                    title,
                    kwargs.get("description"),
                    kwargs.get("scene_id"),
                    kwargs.get("chapter_id"),
                    kwargs.get("event_type") or "plot",
                    kwargs.get("sort_order") or 0.0,
                    now,
                    now,
                ),
            )
        return self._normalize_aux_record(
            "plot_event",
            self._require_one("writing_plot_events", plot_event_id, "plot event"),
        )

    def list_plot_events(self, plot_line_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_plot_events
                WHERE plot_line_id = ? AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """,
                (plot_line_id,),
            ).fetchall()
        return [self._normalize_aux_record("plot_event", dict(row)) for row in rows]

    def update_plot_event(
        self,
        plot_event_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        row = self._require_one("writing_plot_events", plot_event_id, "plot event")
        self._validate_plot_event_refs(row["project_id"], fields)
        return self._update_aux_row(
            table="writing_plot_events",
            item_id=plot_event_id,
            label="plot event",
            kind="plot_event",
            expected_version=expected_version,
            fields=fields,
        )

    def delete_plot_event(
        self, plot_event_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_plot_events", plot_event_id, "plot event", expected_version
        )

    def _validate_plot_hole_refs(self, project_id: str, fields: dict[str, Any]) -> None:
        scene_id = fields.get("scene_id", _UNSET)
        chapter_id = fields.get("chapter_id", _UNSET)
        plot_line_id = fields.get("plot_line_id", _UNSET)
        if scene_id not in (_UNSET, None):
            self._require_project_match("writing_scenes", scene_id, "scene", project_id)
        if chapter_id not in (_UNSET, None):
            self._require_project_match(
                "writing_chapters", chapter_id, "chapter", project_id
            )
        if plot_line_id not in (_UNSET, None):
            self._require_project_match(
                "writing_plot_lines", plot_line_id, "plot line", project_id
            )

    def create_plot_hole(
        self, project_id: str, *, title: str, **kwargs: Any
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        self._validate_plot_hole_refs(project_id, kwargs)
        plot_hole_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_plot_holes (
                    id, project_id, title, description, severity, status, resolution,
                    scene_id, chapter_id, plot_line_id, detected_by, created_at,
                    last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plot_hole_id,
                    project_id,
                    title,
                    kwargs.get("description"),
                    kwargs.get("severity") or "medium",
                    kwargs.get("status") or "open",
                    kwargs.get("resolution"),
                    kwargs.get("scene_id"),
                    kwargs.get("chapter_id"),
                    kwargs.get("plot_line_id"),
                    kwargs.get("detected_by") or "manual",
                    now,
                    now,
                ),
            )
        return self._normalize_aux_record(
            "plot_hole",
            self._require_one("writing_plot_holes", plot_hole_id, "plot hole"),
        )

    def list_plot_holes(
        self, project_id: str, *, status: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM writing_plot_holes WHERE project_id = ? AND deleted = 0"
        params: list[Any] = [project_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY created_at ASC"
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._normalize_aux_record("plot_hole", dict(row)) for row in rows]

    def update_plot_hole(
        self,
        plot_hole_id: str,
        *,
        expected_version: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        row = self._require_one("writing_plot_holes", plot_hole_id, "plot hole")
        self._validate_plot_hole_refs(row["project_id"], fields)
        return self._update_aux_row(
            table="writing_plot_holes",
            item_id=plot_hole_id,
            label="plot hole",
            kind="plot_hole",
            expected_version=expected_version,
            fields=fields,
        )

    def delete_plot_hole(
        self, plot_hole_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_plot_holes", plot_hole_id, "plot hole", expected_version
        )

    def link_scene_character(
        self,
        scene_id: str,
        *,
        character_id: str,
        is_pov: bool = False,
    ) -> list[dict[str, Any]]:
        scene = self._require_one("writing_scenes", scene_id, "scene")
        self._require_project_match(
            "writing_characters", character_id, "character", scene["project_id"]
        )
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_scene_characters (
                    scene_id, character_id, is_pov, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scene_id, character_id) DO UPDATE SET
                    is_pov = excluded.is_pov,
                    last_modified = excluded.last_modified
                """,
                (scene_id, character_id, 1 if is_pov else 0, now, now),
            )
        return self.list_scene_characters(scene_id)

    def list_scene_characters(self, scene_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT l.scene_id, l.character_id, l.is_pov, c.name, c.role
                FROM writing_scene_characters AS l
                JOIN writing_characters AS c ON c.id = l.character_id
                WHERE l.scene_id = ? AND c.deleted = 0
                ORDER BY c.sort_order ASC, c.created_at ASC
                """,
                (scene_id,),
            ).fetchall()
        return [
            self._normalize_aux_record("scene_character_link", dict(row))
            for row in rows
        ]

    def unlink_scene_character(self, scene_id: str, character_id: str) -> bool:
        with self._transaction() as conn:
            conn.execute(
                "DELETE FROM writing_scene_characters WHERE scene_id = ? AND character_id = ?",
                (scene_id, character_id),
            )
        return True

    def link_scene_world_info(
        self, scene_id: str, *, world_info_id: str
    ) -> list[dict[str, Any]]:
        scene = self._require_one("writing_scenes", scene_id, "scene")
        self._require_project_match(
            "writing_world_info", world_info_id, "world info", scene["project_id"]
        )
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_scene_world_info (
                    scene_id, world_info_id, created_at, last_modified
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(scene_id, world_info_id) DO UPDATE SET
                    last_modified = excluded.last_modified
                """,
                (scene_id, world_info_id, now, now),
            )
        return self.list_scene_world_info(scene_id)

    def list_scene_world_info(self, scene_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT l.scene_id, l.world_info_id, w.name, w.kind
                FROM writing_scene_world_info AS l
                JOIN writing_world_info AS w ON w.id = l.world_info_id
                WHERE l.scene_id = ? AND w.deleted = 0
                ORDER BY w.sort_order ASC, w.created_at ASC
                """,
                (scene_id,),
            ).fetchall()
        return [
            self._normalize_aux_record("scene_world_info_link", dict(row))
            for row in rows
        ]

    def unlink_scene_world_info(self, scene_id: str, world_info_id: str) -> bool:
        with self._transaction() as conn:
            conn.execute(
                "DELETE FROM writing_scene_world_info WHERE scene_id = ? AND world_info_id = ?",
                (scene_id, world_info_id),
            )
        return True

    def create_citation(
        self, scene_id: str, *, source_type: str, **kwargs: Any
    ) -> dict[str, Any]:
        scene = self._require_one("writing_scenes", scene_id, "scene")
        citation_id = kwargs.get("id") or self._new_id()
        now = self._now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_citations (
                    id, project_id, scene_id, source_type, source_id, source_title,
                    excerpt, query_used, anchor_offset, created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    citation_id,
                    scene["project_id"],
                    scene_id,
                    source_type,
                    kwargs.get("source_id"),
                    kwargs.get("source_title"),
                    kwargs.get("excerpt"),
                    kwargs.get("query_used"),
                    kwargs.get("anchor_offset"),
                    now,
                    now,
                ),
            )
        return self._normalize_aux_record(
            "citation",
            self._require_one("writing_citations", citation_id, "citation"),
        )

    def list_citations(self, scene_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM writing_citations
                WHERE scene_id = ? AND deleted = 0
                ORDER BY created_at ASC
                """,
                (scene_id,),
            ).fetchall()
        return [self._normalize_aux_record("citation", dict(row)) for row in rows]

    def delete_citation(
        self, citation_id: str, *, expected_version: int | None = None
    ) -> bool:
        return self._soft_delete(
            "writing_citations", citation_id, "citation", expected_version
        )

    @staticmethod
    def _search_terms(query: str) -> list[str]:
        seen: set[str] = set()
        terms: list[str] = []
        for term in re.findall(r"[a-z0-9]+", str(query or "").lower()):
            if len(term) < 3 or term in seen:
                continue
            seen.add(term)
            terms.append(term)
        return terms

    @staticmethod
    def _score_text(terms: list[str], *texts: Any) -> float:
        haystack = " ".join(str(text or "").lower() for text in texts)
        if not haystack:
            return 0.0
        return float(sum(haystack.count(term) for term in terms))

    @staticmethod
    def _excerpt_for_terms(text: str, terms: list[str], *, max_chars: int = 180) -> str:
        normalized_text = str(text or "").strip()
        if len(normalized_text) <= max_chars:
            return normalized_text
        lowered = normalized_text.lower()
        first_match = min(
            (idx for term in terms if (idx := lowered.find(term)) >= 0),
            default=0,
        )
        start = max(0, first_match - max_chars // 3)
        end = min(len(normalized_text), start + max_chars)
        excerpt = normalized_text[start:end].strip()
        if start > 0:
            excerpt = f"...{excerpt}"
        if end < len(normalized_text):
            excerpt = f"{excerpt}..."
        return excerpt

    def _project_corpus(self, project_id: str) -> list[dict[str, Any]]:
        self._require_one("writing_projects", project_id, "project")
        corpus: list[dict[str, Any]] = []
        with self._transaction() as conn:
            scene_rows = conn.execute(
                """
                SELECT id, title, synopsis, content_markdown
                FROM writing_scenes
                WHERE project_id = ? AND deleted = 0
                """,
                (project_id,),
            ).fetchall()
            character_rows = conn.execute(
                """
                SELECT id, name, role, full_name, appearance, personality,
                       backstory, motivation, arc_summary, notes
                FROM writing_characters
                WHERE project_id = ? AND deleted = 0
                """,
                (project_id,),
            ).fetchall()
            world_rows = conn.execute(
                """
                SELECT id, kind, name, description, properties_json, tags_json
                FROM writing_world_info
                WHERE project_id = ? AND deleted = 0
                """,
                (project_id,),
            ).fetchall()
            citation_rows = conn.execute(
                """
                SELECT id, source_type, source_id, source_title, excerpt, query_used
                FROM writing_citations
                WHERE project_id = ? AND deleted = 0
                """,
                (project_id,),
            ).fetchall()

        for row in scene_rows:
            data = dict(row)
            corpus.append(
                {
                    "source_type": "scene",
                    "source_id": data["id"],
                    "title": data["title"],
                    "text": "\n\n".join(
                        part
                        for part in [data.get("synopsis"), data.get("content_markdown")]
                        if part
                    ),
                }
            )
        for row in character_rows:
            data = dict(row)
            corpus.append(
                {
                    "source_type": "character",
                    "source_id": data["id"],
                    "title": data["name"],
                    "text": "\n\n".join(str(value) for value in data.values() if value),
                }
            )
        for row in world_rows:
            data = dict(row)
            corpus.append(
                {
                    "source_type": "world_info",
                    "source_id": data["id"],
                    "title": data["name"],
                    "text": "\n\n".join(
                        str(value)
                        for value in [
                            data.get("kind"),
                            data.get("description"),
                            data.get("properties_json"),
                            data.get("tags_json"),
                        ]
                        if value
                    ),
                }
            )
        for row in citation_rows:
            data = dict(row)
            corpus.append(
                {
                    "source_type": "citation",
                    "source_id": data["id"],
                    "title": data.get("source_title")
                    or data.get("source_id")
                    or data["id"],
                    "text": "\n\n".join(
                        part
                        for part in [data.get("excerpt"), data.get("query_used")]
                        if part
                    ),
                }
            )
        return corpus

    def research_scene(
        self, scene_id: str, *, query: str, top_k: int = 5
    ) -> dict[str, Any]:
        scene = self._require_one("writing_scenes", scene_id, "scene")
        terms = self._search_terms(query)
        ranked_results: list[dict[str, Any]] = []
        for item in self._project_corpus(scene["project_id"]):
            score = self._score_text(terms, item.get("title"), item.get("text"))
            if score <= 0:
                continue
            result = {
                "source_id": item["source_id"],
                "source_type": item["source_type"],
                "title": item["title"],
                "excerpt": self._excerpt_for_terms(item.get("text") or "", terms),
                "score": score,
            }
            ranked_results.append(
                normalize_writing_record("local", "research_result", result)
            )
        ranked_results.sort(
            key=lambda result: (
                -float(result.get("score") or 0),
                str(result.get("title") or ""),
            )
        )
        return {
            "source": "local",
            "scene_id": scene_id,
            "query": query,
            "results": ranked_results[: max(0, int(top_k))],
        }

    def _analysis_text_for_scene(self, scene_id: str) -> tuple[str, str, str]:
        scene = self._require_one("writing_scenes", scene_id, "scene")
        return scene["project_id"], "scene", str(scene.get("content_markdown") or "")

    def _analysis_text_for_chapter(self, chapter_id: str) -> tuple[str, str, str]:
        chapter = self._require_one("writing_chapters", chapter_id, "chapter")
        scenes = self.list_scenes(chapter_id)
        text = "\n\n".join(scene.get("content_markdown") or "" for scene in scenes)
        return chapter["project_id"], "chapter", text

    def _analysis_text_for_project(self, project_id: str) -> tuple[str, str, str]:
        self._require_one("writing_projects", project_id, "project")
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT content_markdown
                FROM writing_scenes
                WHERE project_id = ? AND deleted = 0
                ORDER BY sort_order ASC, created_at ASC
                """,
                (project_id,),
            ).fetchall()
        text = "\n\n".join(str(row["content_markdown"] or "") for row in rows)
        return project_id, "project", text

    @staticmethod
    def _analysis_metrics(text: str) -> dict[str, Any]:
        words = [word for word in re.findall(r"\b\w+\b", text or "") if word.strip()]
        sentence_count = len(
            [part for part in re.split(r"[.!?]+", text or "") if part.strip()]
        )
        paragraph_count = len(
            [part for part in str(text or "").split("\n\n") if part.strip()]
        )
        return {
            "word_count": len(words),
            "sentence_count": sentence_count,
            "paragraph_count": paragraph_count,
        }

    @staticmethod
    def _analysis_summary(
        scope_type: str, analysis_type: str, metrics: dict[str, Any]
    ) -> tuple[str, list[str]]:
        word_count = metrics["word_count"]
        sentence_count = metrics["sentence_count"]
        if word_count == 0:
            return (
                f"No prose available for {scope_type} {analysis_type} analysis.",
                ["Add scene prose before relying on local deterministic analysis."],
            )
        if analysis_type == "pacing":
            return (
                f"Local pacing pass measured {word_count} words across {sentence_count} sentences.",
                [
                    "Short deterministic pacing check only; use server/LLM analysis for narrative judgment.",
                    "Review unusually long paragraphs or abrupt scene transitions manually.",
                ],
            )
        if analysis_type == "continuity":
            return (
                f"Local continuity pass scanned {word_count} words for this {scope_type}.",
                [
                    "Cross-check linked characters, world info, and citations for source-of-truth consistency.",
                    "No LLM inference was used, so subtle continuity issues may be missed.",
                ],
            )
        if analysis_type == "plot_holes":
            return (
                f"Local plot-hole pass scanned {word_count} words across project prose.",
                [
                    "No deterministic structural break was detected automatically.",
                    "Use plot lines, plot holes, and citations for explicit follow-up tracking.",
                ],
            )
        if analysis_type == "consistency":
            return (
                f"Local consistency pass scanned {word_count} words across project prose.",
                [
                    "Use linked characters and world info to verify consistency manually.",
                    "Server analysis can provide deeper narrative consistency checks when connected.",
                ],
            )
        return (
            f"Local {analysis_type} pass measured {word_count} words across {sentence_count} sentences.",
            ["This is a deterministic local baseline, not a generative critique."],
        )

    def _create_analysis(
        self,
        *,
        project_id: str,
        scope_type: str,
        scope_id: str,
        analysis_type: str,
        text: str,
        provider: str | None,
        model: str | None,
    ) -> dict[str, Any]:
        analysis_id = self._new_id()
        now = self._now()
        metrics = self._analysis_metrics(text)
        summary, findings = self._analysis_summary(scope_type, analysis_type, metrics)
        source_hash = hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_analyses (
                    id, project_id, scope_type, scope_id, analysis_type, summary,
                    findings_json, metrics_json, provider, model, source_hash,
                    created_at, last_modified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    project_id,
                    scope_type,
                    scope_id,
                    analysis_type,
                    summary,
                    self._json_dumps(findings, []),
                    self._json_dumps(metrics, {}),
                    provider,
                    model,
                    source_hash,
                    now,
                    now,
                ),
            )
        return self._normalize_aux_record(
            "analysis",
            self._require_one("writing_analyses", analysis_id, "analysis"),
        )

    def _analyze_scope(
        self,
        *,
        project_id: str,
        scope_type: str,
        scope_id: str,
        text: str,
        analysis_types: list[str],
        provider: str | None,
        model: str | None,
    ) -> list[dict[str, Any]]:
        if not analysis_types:
            raise ValueError("analysis_types cannot be empty")
        return [
            self._create_analysis(
                project_id=project_id,
                scope_type=scope_type,
                scope_id=scope_id,
                analysis_type=analysis_type,
                text=text,
                provider=provider,
                model=model,
            )
            for analysis_type in analysis_types
        ]

    def analyze_scene(
        self,
        scene_id: str,
        *,
        analysis_types: list[str],
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        project_id, scope_type, text = self._analysis_text_for_scene(scene_id)
        return self._analyze_scope(
            project_id=project_id,
            scope_type=scope_type,
            scope_id=scene_id,
            text=text,
            analysis_types=analysis_types,
            provider=provider,
            model=model,
        )

    def analyze_chapter(
        self,
        chapter_id: str,
        *,
        analysis_types: list[str],
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        project_id, scope_type, text = self._analysis_text_for_chapter(chapter_id)
        return self._analyze_scope(
            project_id=project_id,
            scope_type=scope_type,
            scope_id=chapter_id,
            text=text,
            analysis_types=analysis_types,
            provider=provider,
            model=model,
        )

    def analyze_project_plot_holes(
        self,
        project_id: str,
        *,
        analysis_types: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        resolved_project_id, scope_type, text = self._analysis_text_for_project(
            project_id
        )
        return self._analyze_scope(
            project_id=resolved_project_id,
            scope_type=scope_type,
            scope_id=project_id,
            text=text,
            analysis_types=analysis_types or ["plot_holes"],
            provider=provider,
            model=model,
        )

    def analyze_project_consistency(
        self,
        project_id: str,
        *,
        analysis_types: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        resolved_project_id, scope_type, text = self._analysis_text_for_project(
            project_id
        )
        return self._analyze_scope(
            project_id=resolved_project_id,
            scope_type=scope_type,
            scope_id=project_id,
            text=text,
            analysis_types=analysis_types or ["consistency"],
            provider=provider,
            model=model,
        )

    def list_analyses(
        self,
        project_id: str,
        *,
        scope_type: str | None = None,
        analysis_type: str | None = None,
        include_stale: bool = False,
    ) -> dict[str, Any]:
        self._require_one("writing_projects", project_id, "project")
        sql = "SELECT * FROM writing_analyses WHERE project_id = ? AND deleted = 0"
        params: list[Any] = [project_id]
        if scope_type is not None:
            sql += " AND scope_type = ?"
            params.append(scope_type)
        if analysis_type is not None:
            sql += " AND analysis_type = ?"
            params.append(analysis_type)
        if not include_stale:
            sql += " AND stale = 0"
        sql += " ORDER BY created_at DESC"
        with self._transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
        analyses = [self._normalize_aux_record("analysis", dict(row)) for row in rows]
        return {"analyses": analyses, "total": len(analyses)}

    @staticmethod
    def _parse_iso_utc(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            text = str(value).strip()
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _normalize_helper_job(self, row: dict[str, Any]) -> dict[str, Any]:
        options = self._json_loads(row.get("options_json"), {})
        if not isinstance(options, dict):
            options = {}
        context_snapshot = self._json_loads(row.get("context_snapshot_json"), {})
        if not isinstance(context_snapshot, dict):
            context_snapshot = {}
        result_payload = self._json_loads(row.get("result_payload_json"), {})
        if not isinstance(result_payload, dict):
            result_payload = {}
        raw_saved_ids = self._json_loads(row.get("saved_target_ids_json"), [])
        saved_target_ids = (
            [str(item) for item in raw_saved_ids]
            if isinstance(raw_saved_ids, list)
            else []
        )
        return {
            "id": str(row["id"]),
            "source": str(row.get("source") or "local"),
            "project_id": str(row["project_id"]),
            "origin_scene_id": row.get("origin_scene_id"),
            "origin_scene_title": row.get("origin_scene_title"),
            "kind": str(row["kind"]),
            "status": str(row["status"]),
            "title": str(row["title"]),
            "prompt": str(row["prompt"]),
            "options": options,
            "context_snapshot": context_snapshot,
            "provider_label": row.get("provider_label"),
            "result_markdown": row.get("result_markdown"),
            "result_payload": result_payload,
            "saved_target_ids": saved_target_ids,
            "error_message": row.get("error_message"),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "completed_at": row.get("completed_at"),
        }

    def create_helper_job(
        self,
        *,
        source: str,
        project_id: str,
        kind: str,
        title: str,
        prompt: str,
        origin_scene_id: str | None = None,
        origin_scene_title: str | None = None,
        options: Mapping[str, Any] | None = None,
        context_snapshot: Mapping[str, Any] | None = None,
        provider_label: str | None = None,
        status: str = "queued",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_id = str(job_id).strip() if job_id else self._new_id()
        resolved_source = str(source or "local").strip() or "local"
        resolved_status = str(status or "queued").strip() or "queued"
        now = self._now()
        options_json = self._json_dumps(
            dict(options) if options is not None else {}, {}
        )
        snapshot_value = (
            {}
            if resolved_status in _HELPER_JOB_TERMINAL_STATUSES
            else (dict(context_snapshot) if context_snapshot is not None else {})
        )
        context_snapshot_json = self._json_dumps(snapshot_value, {})
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO writing_helper_jobs (
                    id, source, project_id, origin_scene_id, origin_scene_title,
                    kind, status, title, prompt, options_json,
                    context_snapshot_json, provider_label, result_markdown,
                    result_payload_json, saved_target_ids_json, error_message,
                    created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_id,
                    resolved_source,
                    str(project_id),
                    origin_scene_id,
                    origin_scene_title,
                    str(kind),
                    resolved_status,
                    str(title),
                    str(prompt),
                    options_json,
                    context_snapshot_json,
                    provider_label,
                    None,
                    "{}",
                    "[]",
                    None,
                    now,
                    now,
                    None,
                ),
            )
            row = conn.execute(
                "SELECT * FROM writing_helper_jobs WHERE id = ?",
                (resolved_id,),
            ).fetchone()
        return self._normalize_helper_job(dict(row))

    def get_helper_job(self, job_id: str) -> dict[str, Any] | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM writing_helper_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._normalize_helper_job(dict(row)) if row else None

    def list_helper_jobs(
        self,
        *,
        source: str,
        project_id: str,
        include_discarded: bool = False,
    ) -> list[dict[str, Any]]:
        resolved_source = str(source or "local").strip() or "local"
        sql = (
            "SELECT * FROM writing_helper_jobs WHERE source = ? AND project_id = ?"
        )
        if not include_discarded:
            sql += " AND status != 'discarded'"
        sql += " ORDER BY updated_at DESC, created_at DESC"
        with self._transaction() as conn:
            rows = conn.execute(sql, (resolved_source, str(project_id))).fetchall()
        return [self._normalize_helper_job(dict(row)) for row in rows]

    def update_helper_job(
        self, job_id: str, **fields: Any
    ) -> dict[str, Any] | None:
        unknown = sorted(
            key
            for key in fields
            if key not in _HELPER_JOB_SCALAR_FIELDS
            and key not in _HELPER_JOB_JSON_FIELDS
        )
        if unknown:
            raise ValueError(
                f"Unsupported helper job field(s): {', '.join(unknown)}"
            )
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM writing_helper_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if existing is None:
                return None
            if not fields:
                return self._normalize_helper_job(dict(existing))
            updates: dict[str, Any] = {}
            for key, value in fields.items():
                if key in _HELPER_JOB_SCALAR_FIELDS:
                    updates[key] = value
                else:
                    column, default = _HELPER_JOB_JSON_FIELDS[key]
                    if key == "saved_target_ids":
                        serialized = (
                            [str(item) for item in value]
                            if value is not None
                            else []
                        )
                        updates[column] = self._json_dumps(serialized, default)
                    else:
                        serialized_map = dict(value) if value is not None else {}
                        updates[column] = self._json_dumps(
                            serialized_map, default
                        )
            next_status = updates.get("status", existing["status"])
            if next_status in _HELPER_JOB_TERMINAL_STATUSES:
                updates["context_snapshot_json"] = "{}"
            updates["updated_at"] = self._now()
            assignments = ", ".join(f"{column} = ?" for column in updates)
            conn.execute(
                f"UPDATE writing_helper_jobs SET {assignments} WHERE id = ?",
                (*updates.values(), job_id),
            )
            updated = conn.execute(
                "SELECT * FROM writing_helper_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._normalize_helper_job(dict(updated)) if updated else None

    def delete_helper_job(self, job_id: str) -> bool:
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM writing_helper_jobs WHERE id = ?",
                (job_id,),
            )
        return int(cursor.rowcount or 0) > 0

    def recover_interrupted_helper_jobs(
        self,
        *,
        reason: str = "Interrupted when app closed — click Retry to run again",
    ) -> int:
        now = self._now()
        with self._transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE writing_helper_jobs
                SET status = 'interrupted',
                    error_message = ?,
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (reason, now),
            )
        return int(cursor.rowcount or 0)

    def prune_discarded_helper_jobs(self, *, older_than_days: int = 30) -> int:
        if older_than_days < 0:
            raise ValueError("older_than_days must be non-negative")
        cutoff = datetime.now(timezone.utc) - timedelta(days=int(older_than_days))
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT id, updated_at FROM writing_helper_jobs WHERE status = 'discarded'"
            ).fetchall()
            expired_ids = [
                str(row["id"])
                for row in rows
                if (parsed := self._parse_iso_utc(row["updated_at"])) is not None
                and parsed < cutoff
            ]
            if not expired_ids:
                return 0
            deleted = 0
            for start in range(0, len(expired_ids), 500):
                batch = expired_ids[start : start + 500]
                placeholders = ", ".join("?" for _ in batch)
                cursor = conn.execute(
                    f"DELETE FROM writing_helper_jobs WHERE id IN ({placeholders})",
                    batch,
                )
                deleted += int(cursor.rowcount or 0)
        return deleted

    def purge_helper_jobs_for_project(
        self, *, source: str, project_id: str
    ) -> int:
        resolved_source = str(source or "local").strip() or "local"
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM writing_helper_jobs WHERE source = ? AND project_id = ?",
                (resolved_source, str(project_id)),
            )
        return int(cursor.rowcount or 0)
