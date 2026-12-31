# Evals_DB.py
# Description: DB Library for LLM Evaluation Management
#
"""
Evals_DB.py
-----------

A comprehensive SQLite-based library for managing LLM evaluation data including:
- Evaluation tasks and configurations
- Model performance results
- Benchmark datasets
- Comparative analysis

This library provides:
- Schema management with versioning
- Thread-safe database connections using `threading.local`
- CRUD operations for evaluation entities
- Support for multiple evaluation formats (Eleuther, custom)
- Full-Text Search (FTS5) capabilities
- Results analysis and aggregation
"""

from contextlib import contextmanager
import sqlite3
import json
import uuid
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Iterator,
    TYPE_CHECKING,
    List,
    Dict,
    Optional,
    Any,
    Union,
    Tuple,
    Sequence,
)
from loguru import logger

if TYPE_CHECKING:
    from tldw_chatbook.Evals.ab_testing import ABTestResult

from tldw_chatbook.DB import declare_store
from tldw_chatbook.Metrics.metrics_logger import log_counter, log_histogram
from tldw_chatbook.DB.base_db import switch_to_wal
from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
from tldw_chatbook.Backup_Recovery.participants import (
    core_access,
    core_cached_connection,
    core_closing,
    core_getter,
    core_transaction,
    register_core_connection,
)
from tldw_chatbook.Backup_Recovery.profile_paths import lexical_path

from tldw_chatbook.DB.sql_validation import validate_identifier
from tldw_chatbook.Utils.fts5_match_forms import build_phrase_match_query
from tldw_chatbook.DB.store_errors import StoreConflictError, StoreInputError, StoreSchemaError

# Database Schema Version
#
# v6 (TASK-19566 F8) dropped the inert ``version`` columns from the five
# tables that carried them (see ``_VERSION_COLUMN_TABLES``); v5-and-older
# databases are migrated with ``ALTER TABLE ... DROP COLUMN`` on open.
#
# v7 (task-34399) added the ``idx_eval_results_run_created`` composite
# index on ``eval_results (run_id, created_at)`` so ``get_run_results``
# stops re-sorting a run's rows on every page; v6-and-older databases are
# migrated with ``CREATE INDEX IF NOT EXISTS`` on open.
SCHEMA_VERSION = 7

#: SQLite's own host-parameter limit varies by build -- as low as 999 on
#: older versions, tens of thousands on newer ones -- so a single
#: ``DELETE ... WHERE x IN (?, ?, ...)`` with one parameter per id can
#: overflow it once a bench has enough run groups (TASK-1691 phase 3a
#: finding 1). 500 stays comfortably under the lowest of those while still
#: batching in large, efficient chunks.
_PROBE_ANNOTATION_CASCADE_BATCH_SIZE = 500

#: The two tables ``delete_probe_annotations_for_run_groups`` cascades a
#: hard delete into. A bare table name can never be a bind parameter, so
#: this literal, module-level tuple -- never caller-reachable -- is the
#: identifier source; each name is still run through
#: ``sql_validation.validate_identifier`` before being interpolated
#: (TASK-1691 phase 3a finding 2), matching this project's "SQL identifiers
#: through sql_validation.py" rule even though the source here is already a
#: trusted literal. ``sql_validation.validate_table_name`` was not used
#: instead: it whitelists against ``VALID_TABLES``, which is keyed by
#: ``chachanotes``/``media``/``prompts`` and has no entry (or maintained
#: test coverage, see that module's TASK-864 comment) for EvalsDB's own
#: tables -- adding one is a larger, separate change than this fix.
_PROBE_ANNOTATION_CASCADE_TABLES: Tuple[str, str] = (
    "eval_probe_turn_annotations",
    "eval_probe_review_state",
)

#: The five tables that carried an ``version INTEGER NOT NULL DEFAULT 1``
#: column from their creation through schema v5, dropped at v6
#: (TASK-19566 F8). The column was inert optimistic-locking residue:
#: ``expected_version`` appeared in zero callers, no UPDATE carried
#: ``AND version = ?``, and four of the six update surfaces never even
#: bumped it -- it had the shape of concurrency control and provided none.
#: It was removed rather than made real because no caller of the six
#: update methods can supply an expected version: the two that bumped it
#: (``update_task``/``update_dataset``) are single-UI-thread edit paths,
#: and the run/A-B status writers are lifecycle state transitions where a
#: version guard would reject legitimate terminal writes (see the v6
#: migration step below and the task's Implementation Notes for the
#: caller map). Same literal-tuple identifier pattern as
#: ``_PROBE_ANNOTATION_CASCADE_TABLES`` above: bare table names can never
#: be bind parameters, so these trusted module-level literals are still
#: run through ``sql_validation.validate_identifier`` before
#: interpolation.
_VERSION_COLUMN_TABLES: Tuple[str, str, str, str, str] = (
    "eval_tasks",
    "eval_datasets",
    "eval_models",
    "eval_runs",
    "ab_tests",
)




class EvalsDBError(Exception):
    """Base exception for EvalsDB related errors."""

    pass


class SchemaError(EvalsDBError, StoreSchemaError):
    """Exception for schema version mismatches or migration failures."""

    pass


class InputError(StoreInputError, ValueError):
    """Custom exception for input validation errors."""

    pass


class ConflictError(EvalsDBError, StoreConflictError):
    """Indicates a conflict due to concurrent modification or unique constraint violation."""

    def __init__(
        self,
        message="Conflict detected.",
        entity: Optional[str] = None,
        entity_id: Any = None,
    ):
        super().__init__(message)
        self.entity = entity
        self.entity_id = entity_id


def _clean_task_name(name: str) -> str:
    """Strip control characters and surrounding whitespace from a task name.

    Shared by ``create_task`` and ``update_task`` so the two paths can never
    drift apart again: before this helper, ``update_task`` only ``.strip()``
    ed its ``name`` argument -- silently admitting control characters
    ``create_task`` filters out, and applying no blank-name rejection at all
    (task-1482 hygiene parity; ``eval_tasks.name`` is ``NOT NULL UNIQUE`` and
    a bare-whitespace value would previously round-trip through ``update_task``
    only to break every other caller expecting a real name).

    Raises:
        InputError: If the cleaned name is empty.
    """
    cleaned = "".join(c for c in name if c.isprintable() and ord(c) != 0).strip()
    if not cleaned:
        raise InputError("Task name cannot be empty")
    return cleaned


def _clean_task_description(description: Optional[str]) -> Optional[str]:
    """Strip control characters from a task description.

    Shared by ``create_task`` and ``update_task`` (task-1614 hygiene
    parity, mirroring ``_clean_task_name``'s own task-1482 history) --
    before this helper, ``update_task``'s ``description`` parameter
    passed straight through completely unfiltered while ``create_task``
    already stripped control characters from it.

    Unlike ``_clean_task_name``, a falsy (``None``/``""``) description is
    returned unchanged rather than rejected -- ``eval_tasks.description``
    carries no ``NOT NULL`` constraint, an empty description is a normal,
    valid value (including an explicit "clear the description" update),
    and no surrounding-whitespace strip is applied either, matching
    ``create_task``'s own pre-existing behavior exactly (control-character
    filter only).

    Args:
        description: The raw description as supplied by a caller, or
            ``None``/``""`` when the task carries no description.

    Returns:
        Optional[str]: The description with non-printable characters and
        NULs removed; a falsy input is returned unchanged.
    """
    if not description:
        return description
    return "".join(c for c in description if c.isprintable() and ord(c) != 0)


@declare_store("db.evals", closer="close")
class EvalsDB:
    """Database manager for LLM evaluation data and results."""

    def __init__(
        self, db_path: Union[str, Path] = "evals.db", client_id: str = "default_client"
    ):
        """
        Initialize the EvalsDB with a database path and client ID.

        Args:
            db_path: Path to the SQLite database file
            client_id: Identifier for the client making changes (for audit trail)
        """
        # Handle special case for in-memory database
        self.is_memory_db = str(db_path) == ":memory:"
        if self.is_memory_db:
            self.db_path = db_path
        else:
            self.db_path = lexical_path(db_path)

        self.client_id = client_id
        self._local = threading.local()
        # Protect memo publication from readers that overlap a committed
        # result or run-group change. Never hold this lock during SQLite IO.
        self._rg_failure_lock = threading.Lock()
        self._rg_failure_generation = 0
        self._rg_failure_counts: Dict[str, Tuple[int, int]] | None = None

        # Initialize database schema
        try:
            self._init_schema()
        except BaseException:
            self.close()
            raise

        logger.info(f"EvalsDB initialized with path: {self.db_path}")

    @core_getter
    def _get_connection(self) -> sqlite3.Connection:
        """Get thread-local database connection.

        task-22224 EXCEPTION -- this held connection deliberately keeps the
        legacy default isolation level instead of ``isolation_level = None``
        (the held-connection rule in ``Library_Ingest_Jobs_DB.py``'s module
        docstring, the store template). Every write path in this file relies
        on Python's implicit transactions via ``with conn:`` bodies, several
        of them multi-statement (e.g. ``store_result``'s result INSERT plus
        its completed-samples UPDATE, and ``delete_task``, whose cascade into
        ``delete_probe_annotations_for_run_groups`` deliberately NESTS
        ``with conn:`` blocks to share one implicit transaction -- explicit
        BEGIN cannot nest); there is no explicit-BEGIN transaction
        manager here, so flipping to autocommit would silently strip their
        atomicity. The degradation this store risks instead is bounded: only
        ``_init_schema`` issues an explicit BEGIN, on the connection it has
        just opened, so the borrow/"cannot start a transaction" failure modes
        cannot fire.
        Converting this store to the template idiom means giving it an
        explicit-BEGIN manager and auditing all ~20 ``with conn:`` writes
        (including un-nesting the nested pair) -- do that as its own task,
        and do NOT copy this store's pattern into new code.
        """
        core_access(self)
        conn = core_cached_connection(self, getattr(self._local, "connection", None))
        if conn is None:
            conn = connect_private_sqlite(
                "db.evals", self.db_path, check_same_thread=False
            )
            try:
                register_core_connection(self, conn)
                core_access(self)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON")
                switch_to_wal(conn)
                conn.execute("PRAGMA synchronous = NORMAL")
                core_access(self)
            except BaseException:
                conn.close()
                raise
            self._local.connection = conn
            # A retired connection may be reopening a recovered database.
            self.invalidate_run_group_failure_cache()
        return conn

    @core_transaction
    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Count this lexical use without changing native transaction ownership."""
        yield self._get_connection()

    def get_connection(self) -> sqlite3.Connection:
        """Public method to get thread-local database connection."""
        return self._get_connection()

    def _init_schema(self):
        """Initialize database schema."""
        with self.connection() as conn:
            try:
                with conn:
                    # Check current schema version
                    version_sql = "PRAGMA user_version"
                    current_version = conn.execute(version_sql).fetchone()[0]
                    if current_version < SCHEMA_VERSION:
                        # Another copy of the app may be building the same file:
                        # look again under the write lock (TASK-69545).
                        conn.execute("BEGIN IMMEDIATE")
                        current_version = conn.execute(version_sql).fetchone()[0]

                    if current_version == 0:
                        self._create_schema(conn)
                    elif current_version < SCHEMA_VERSION:
                        self._migrate_schema(conn, current_version)
                    elif current_version > SCHEMA_VERSION:
                        raise SchemaError(
                            f"Database version {current_version} is newer than supported version {SCHEMA_VERSION}"
                        )

            except Exception as e:
                logger.error(f"Schema initialization failed: {e}")
                raise SchemaError(f"Failed to initialize schema: {e}")

    def _create_schema(self, conn: sqlite3.Connection):
        """Create the initial database schema."""

        # Task definitions table
        conn.execute("""
            CREATE TABLE eval_tasks (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                task_type TEXT NOT NULL CHECK (task_type IN ('question_answer', 'logprob', 'generation', 'classification')),
                config_format TEXT NOT NULL CHECK (config_format IN ('eleuther', 'custom')),
                config_data TEXT NOT NULL, -- JSON configuration
                dataset_id TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                deleted_at TEXT,
                FOREIGN KEY (dataset_id) REFERENCES eval_datasets (id)
            )
        """)

        # Dataset management table
        conn.execute("""
            CREATE TABLE eval_datasets (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                format TEXT NOT NULL CHECK (format IN ('huggingface', 'json', 'csv', 'custom')),
                source_path TEXT NOT NULL,
                metadata TEXT, -- JSON metadata
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                deleted_at TEXT
            )
        """)

        # Model configurations table
        conn.execute("""
            CREATE TABLE eval_models (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                name TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                config TEXT, -- JSON configuration for model parameters
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                deleted_at TEXT,
                UNIQUE(name, provider, model_id)
            )
        """)

        # Evaluation runs table
        conn.execute("""
            CREATE TABLE eval_runs (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                name TEXT NOT NULL,
                task_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')) DEFAULT 'pending',
                start_time TEXT,
                end_time TEXT,
                total_samples INTEGER,
                completed_samples INTEGER DEFAULT 0,
                config_overrides TEXT, -- JSON overrides for task config
                run_group_id TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                deleted_at TEXT,
                FOREIGN KEY (task_id) REFERENCES eval_tasks (id),
                FOREIGN KEY (model_id) REFERENCES eval_models (id)
            )
        """)

        # Individual sample results table
        conn.execute("""
            CREATE TABLE eval_results (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                run_id TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                input_data TEXT NOT NULL, -- JSON input data
                expected_output TEXT,
                actual_output TEXT,
                logprobs TEXT, -- JSON log probabilities if available
                metrics TEXT, -- JSON metrics for this sample
                metadata TEXT, -- JSON additional metadata
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES eval_runs (id),
                UNIQUE(run_id, sample_id)
            )
        """)

        # Aggregated run metrics table
        conn.execute("""
            CREATE TABLE eval_run_metrics (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                run_id TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                metric_type TEXT NOT NULL CHECK (metric_type IN ('accuracy', 'f1', 'rouge', 'bleu', 'perplexity', 'custom')),
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES eval_runs (id),
                UNIQUE(run_id, metric_name)
            )
        """)

        # Character probe review tables (task-1691 phase 1): per-turn
        # annotations and per-conversation review state are two separate
        # homes -- see EvalsDB.upsert_probe_turn_annotation/
        # upsert_probe_review_state for why they must not be merged.
        conn.execute("""
            CREATE TABLE eval_probe_turn_annotations (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                run_group_id TEXT NOT NULL,
                card_id INTEGER NOT NULL,
                probe_index INTEGER NOT NULL,
                sample_index INTEGER NOT NULL,
                target_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                tags TEXT NOT NULL,          -- JSON list of tag slugs
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                UNIQUE(run_group_id, card_id, probe_index, sample_index, target_id, turn_index)
            )
        """)
        conn.execute("""
            CREATE TABLE eval_probe_review_state (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                run_group_id TEXT NOT NULL,
                card_id INTEGER NOT NULL,
                probe_index INTEGER NOT NULL,
                sample_index INTEGER NOT NULL,
                target_id TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                UNIQUE(run_group_id, card_id, probe_index, sample_index, target_id)
            )
        """)

        # Create indexes for performance
        conn.execute("CREATE INDEX idx_eval_tasks_type ON eval_tasks (task_type)")
        conn.execute("CREATE INDEX idx_eval_tasks_deleted ON eval_tasks (deleted_at)")
        conn.execute("CREATE INDEX idx_eval_runs_status ON eval_runs (status)")
        conn.execute("CREATE INDEX idx_eval_runs_task ON eval_runs (task_id)")
        conn.execute("CREATE INDEX idx_eval_runs_model ON eval_runs (model_id)")
        conn.execute("CREATE INDEX idx_eval_runs_group ON eval_runs (run_group_id)")
        conn.execute("CREATE INDEX idx_eval_results_run ON eval_results (run_id)")
        # task-34399: get_run_results pages `WHERE run_id = ? ORDER BY
        # created_at ASC`; without the composite index every page re-sorted
        # the run's rows.
        conn.execute(
            "CREATE INDEX idx_eval_results_run_created "
            "ON eval_results (run_id, created_at)"
        )
        conn.execute(
            "CREATE INDEX idx_eval_run_metrics_run ON eval_run_metrics (run_id)"
        )
        conn.execute(
            "CREATE INDEX idx_probe_annotations_group "
            "ON eval_probe_turn_annotations (run_group_id)"
        )
        conn.execute(
            "CREATE INDEX idx_probe_review_group "
            "ON eval_probe_review_state (run_group_id)"
        )

        # Create FTS5 tables for search
        conn.execute("""
            CREATE VIRTUAL TABLE eval_tasks_fts USING fts5(
                id UNINDEXED,
                name,
                description,
                content='eval_tasks',
                content_rowid='rowid'
            )
        """)

        conn.execute("""
            CREATE VIRTUAL TABLE eval_datasets_fts USING fts5(
                id UNINDEXED,
                name,
                description,
                content='eval_datasets',
                content_rowid='rowid'
            )
        """)

        # Create triggers to maintain FTS5 tables
        conn.execute("""
            CREATE TRIGGER eval_tasks_fts_insert AFTER INSERT ON eval_tasks BEGIN
                INSERT INTO eval_tasks_fts (rowid, id, name, description)
                VALUES (new.rowid, new.id, new.name, new.description);
            END
        """)

        conn.execute("""
            CREATE TRIGGER eval_tasks_fts_update AFTER UPDATE ON eval_tasks BEGIN
                INSERT INTO eval_tasks_fts (eval_tasks_fts, rowid, id, name, description)
                VALUES ('delete', old.rowid, old.id, old.name, old.description);
                INSERT INTO eval_tasks_fts (rowid, id, name, description)
                VALUES (new.rowid, new.id, new.name, new.description);
            END
        """)

        conn.execute("""
            CREATE TRIGGER eval_tasks_fts_delete AFTER DELETE ON eval_tasks BEGIN
                INSERT INTO eval_tasks_fts (eval_tasks_fts, rowid, id, name, description)
                VALUES ('delete', old.rowid, old.id, old.name, old.description);
            END
        """)

        conn.execute("""
            CREATE TRIGGER eval_datasets_fts_insert AFTER INSERT ON eval_datasets BEGIN
                INSERT INTO eval_datasets_fts (rowid, id, name, description)
                VALUES (new.rowid, new.id, new.name, new.description);
            END
        """)

        conn.execute("""
            CREATE TRIGGER eval_datasets_fts_update AFTER UPDATE ON eval_datasets BEGIN
                INSERT INTO eval_datasets_fts (eval_datasets_fts, rowid, id, name, description)
                VALUES ('delete', old.rowid, old.id, old.name, old.description);
                INSERT INTO eval_datasets_fts (rowid, id, name, description)
                VALUES (new.rowid, new.id, new.name, new.description);
            END
        """)

        conn.execute("""
            CREATE TRIGGER eval_datasets_fts_delete AFTER DELETE ON eval_datasets BEGIN
                INSERT INTO eval_datasets_fts (eval_datasets_fts, rowid, id, name, description)
                VALUES ('delete', old.rowid, old.id, old.name, old.description);
            END
        """)

        # A/B Testing tables
        conn.execute("""
            CREATE TABLE ab_tests (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                test_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                description TEXT,
                task_id TEXT NOT NULL,
                model_a_id TEXT NOT NULL,
                model_b_id TEXT NOT NULL,
                config TEXT NOT NULL, -- JSON configuration
                status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')) DEFAULT 'pending',
                winner TEXT CHECK (winner IN ('model_a', 'model_b', 'tie', NULL)),
                result_data TEXT, -- JSON result data
                started_at TEXT,
                completed_at TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                deleted_at TEXT,
                FOREIGN KEY (task_id) REFERENCES eval_tasks (id),
                FOREIGN KEY (model_a_id) REFERENCES eval_models (id),
                FOREIGN KEY (model_b_id) REFERENCES eval_models (id)
            )
        """)

        conn.execute("""
            CREATE TABLE ab_test_runs (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                ab_test_id TEXT NOT NULL,
                run_a_id TEXT NOT NULL,
                run_b_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                client_id TEXT NOT NULL,
                FOREIGN KEY (ab_test_id) REFERENCES ab_tests (id),
                FOREIGN KEY (run_a_id) REFERENCES eval_runs (id),
                FOREIGN KEY (run_b_id) REFERENCES eval_runs (id)
            )
        """)

        # Create indexes for A/B tests
        conn.execute("CREATE INDEX idx_ab_tests_status ON ab_tests (status)")
        conn.execute("CREATE INDEX idx_ab_tests_task ON ab_tests (task_id)")
        conn.execute(
            "CREATE INDEX idx_ab_tests_models ON ab_tests (model_a_id, model_b_id)"
        )
        conn.execute("CREATE INDEX idx_ab_test_runs_test ON ab_test_runs (ab_test_id)")

        # Set schema version
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

        logger.info(f"Created EvalsDB schema version {SCHEMA_VERSION}")

    def _migrate_schema(self, conn: sqlite3.Connection, current_version: int):
        """Migrate schema from current_version to SCHEMA_VERSION."""
        logger.info(
            f"Migrating EvalsDB schema from version {current_version} to {SCHEMA_VERSION}"
        )

        # Migrate from version 1 to 2
        if current_version == 1 and SCHEMA_VERSION >= 2:
            logger.info("Migrating to version 2: Adding A/B testing tables")

            # A/B Testing tables
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ab_tests (
                    id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                    test_id TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    description TEXT,
                    task_id TEXT NOT NULL,
                    model_a_id TEXT NOT NULL,
                    model_b_id TEXT NOT NULL,
                    config TEXT NOT NULL, -- JSON configuration
                    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')) DEFAULT 'pending',
                    winner TEXT CHECK (winner IN ('model_a', 'model_b', 'tie', NULL)),
                    result_data TEXT, -- JSON result data
                    started_at TEXT,
                    completed_at TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    version INTEGER NOT NULL DEFAULT 1,
                    client_id TEXT NOT NULL,
                    deleted_at TEXT,
                    FOREIGN KEY (task_id) REFERENCES eval_tasks (id),
                    FOREIGN KEY (model_a_id) REFERENCES eval_models (id),
                    FOREIGN KEY (model_b_id) REFERENCES eval_models (id)
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS ab_test_runs (
                    id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                    ab_test_id TEXT NOT NULL,
                    run_a_id TEXT NOT NULL,
                    run_b_id TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    client_id TEXT NOT NULL,
                    FOREIGN KEY (ab_test_id) REFERENCES ab_tests (id),
                    FOREIGN KEY (run_a_id) REFERENCES eval_runs (id),
                    FOREIGN KEY (run_b_id) REFERENCES eval_runs (id)
                )
            """)

            # Create indexes for A/B tests
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ab_tests_status ON ab_tests (status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ab_tests_task ON ab_tests (task_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ab_tests_models ON ab_tests (model_a_id, model_b_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ab_test_runs_test ON ab_test_runs (ab_test_id)"
            )

        if current_version < 3 and SCHEMA_VERSION >= 3:
            logger.info("Migrating to version 3: Rebuilding eval FTS triggers")

            for trigger_name in (
                "eval_tasks_fts_insert",
                "eval_tasks_fts_update",
                "eval_tasks_fts_delete",
                "eval_datasets_fts_insert",
                "eval_datasets_fts_update",
                "eval_datasets_fts_delete",
            ):
                conn.execute(f"DROP TRIGGER IF EXISTS {trigger_name}")

            conn.execute("DELETE FROM eval_tasks_fts")
            conn.execute("""
                INSERT INTO eval_tasks_fts (rowid, id, name, description)
                SELECT rowid, id, name, description FROM eval_tasks
            """)
            conn.execute("DELETE FROM eval_datasets_fts")
            conn.execute("""
                INSERT INTO eval_datasets_fts (rowid, id, name, description)
                SELECT rowid, id, name, description FROM eval_datasets
            """)

            conn.execute("""
                CREATE TRIGGER eval_tasks_fts_insert AFTER INSERT ON eval_tasks BEGIN
                    INSERT INTO eval_tasks_fts (rowid, id, name, description)
                    VALUES (new.rowid, new.id, new.name, new.description);
                END
            """)
            conn.execute("""
                CREATE TRIGGER eval_tasks_fts_update AFTER UPDATE ON eval_tasks BEGIN
                    INSERT INTO eval_tasks_fts (eval_tasks_fts, rowid, id, name, description)
                    VALUES ('delete', old.rowid, old.id, old.name, old.description);
                    INSERT INTO eval_tasks_fts (rowid, id, name, description)
                    VALUES (new.rowid, new.id, new.name, new.description);
                END
            """)
            conn.execute("""
                CREATE TRIGGER eval_tasks_fts_delete AFTER DELETE ON eval_tasks BEGIN
                    INSERT INTO eval_tasks_fts (eval_tasks_fts, rowid, id, name, description)
                    VALUES ('delete', old.rowid, old.id, old.name, old.description);
                END
            """)
            conn.execute("""
                CREATE TRIGGER eval_datasets_fts_insert AFTER INSERT ON eval_datasets BEGIN
                    INSERT INTO eval_datasets_fts (rowid, id, name, description)
                    VALUES (new.rowid, new.id, new.name, new.description);
                END
            """)
            conn.execute("""
                CREATE TRIGGER eval_datasets_fts_update AFTER UPDATE ON eval_datasets BEGIN
                    INSERT INTO eval_datasets_fts (eval_datasets_fts, rowid, id, name, description)
                    VALUES ('delete', old.rowid, old.id, old.name, old.description);
                    INSERT INTO eval_datasets_fts (rowid, id, name, description)
                    VALUES (new.rowid, new.id, new.name, new.description);
                END
            """)
            conn.execute("""
                CREATE TRIGGER eval_datasets_fts_delete AFTER DELETE ON eval_datasets BEGIN
                    INSERT INTO eval_datasets_fts (eval_datasets_fts, rowid, id, name, description)
                    VALUES ('delete', old.rowid, old.id, old.name, old.description);
                END
            """)

        if current_version < 4 and SCHEMA_VERSION >= 4:
            logger.info("Migrating to version 4: Adding eval_runs.run_group_id")

            existing = {row[1] for row in conn.execute("PRAGMA table_info(eval_runs)")}
            if "run_group_id" not in existing:
                conn.execute("ALTER TABLE eval_runs ADD COLUMN run_group_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eval_runs_group "
                "ON eval_runs (run_group_id)"
            )

        if current_version < 5 and SCHEMA_VERSION >= 5:
            logger.info(
                "Migrating to version 5: Adding character probe annotation "
                "and review-state tables"
            )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS eval_probe_turn_annotations (
                    id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                    run_group_id TEXT NOT NULL,
                    card_id INTEGER NOT NULL,
                    probe_index INTEGER NOT NULL,
                    sample_index INTEGER NOT NULL,
                    target_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    tags TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    client_id TEXT NOT NULL,
                    UNIQUE(run_group_id, card_id, probe_index, sample_index, target_id, turn_index)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS eval_probe_review_state (
                    id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(16)))),
                    run_group_id TEXT NOT NULL,
                    card_id INTEGER NOT NULL,
                    probe_index INTEGER NOT NULL,
                    sample_index INTEGER NOT NULL,
                    target_id TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT NOT NULL DEFAULT (datetime('now', 'utc')),
                    client_id TEXT NOT NULL,
                    UNIQUE(run_group_id, card_id, probe_index, sample_index, target_id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_probe_annotations_group "
                "ON eval_probe_turn_annotations (run_group_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_probe_review_group "
                "ON eval_probe_review_state (run_group_id)"
            )

        if current_version < 6 and SCHEMA_VERSION >= 6:
            logger.info(
                "Migrating to version 6: dropping the inert Evals version "
                "columns (TASK-19566 F8)"
            )

            # v5-and-older databases carry an inert `version` column on the
            # five tables below. It was never an optimistic-lock token --
            # `expected_version` existed in zero callers and no UPDATE ever
            # carried `AND version = ?` -- so it is dropped outright rather
            # than repurposed. `ALTER TABLE ... DROP COLUMN` requires SQLite
            # >= 3.35; the app floor of Python 3.12 bundles a newer SQLite
            # than that on every supported platform. The PRAGMA table_info
            # guard keeps the step idempotent (a database at v5 whose tables
            # already lack the column -- e.g. restored from a v6 snapshot
            # with a stale user_version -- still migrates cleanly).
            for table in _VERSION_COLUMN_TABLES:
                if not validate_identifier(table, "table name"):
                    raise SchemaError(
                        f"Refusing to drop the inert version column: {table!r} "
                        f"failed SQL identifier validation."
                    )
                existing = {
                    row[1] for row in conn.execute(f"PRAGMA table_info({table})")
                }
                if "version" in existing:
                    conn.execute(f"ALTER TABLE {table} DROP COLUMN version")

        if current_version < 7 and SCHEMA_VERSION >= 7:
            logger.info(
                "Migrating to version 7: Adding eval_results (run_id, created_at) index"
            )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eval_results_run_created "
                "ON eval_results (run_id, created_at)"
            )

        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # --- Task Management ---

    def create_task(
        self,
        name: str,
        task_type: str,
        config_format: str,
        config_data: Dict[str, Any],
        description: str = None,
        dataset_id: str = None,
    ) -> str:
        """Create a new evaluation task."""
        start_time = time.time()

        # Clean control characters from name and description
        name = _clean_task_name(name)
        description = _clean_task_description(description)

        if task_type not in [
            "question_answer",
            "logprob",
            "generation",
            "classification",
        ]:
            raise InputError(f"Invalid task_type: {task_type}")

        if config_format not in ["eleuther", "custom"]:
            raise InputError(f"Invalid config_format: {config_format}")

        task_id = str(uuid.uuid4())
        config_json = json.dumps(config_data)

        # Log DB operation start
        log_counter(
            "eval_db_operation_started",
            labels={"operation": "create_task", "table": "eval_tasks"},
        )

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO eval_tasks (id, name, description, task_type, config_format, 
                                          config_data, dataset_id, client_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                        (
                            task_id,
                            name,
                            description,
                            task_type,
                            config_format,
                            config_json,
                            dataset_id,
                            self.client_id,
                        ),
                    )

                    # Log successful operation
                    duration = time.time() - start_time
                    log_histogram(
                        "eval_db_operation_duration",
                        duration,
                        labels={
                            "operation": "create_task",
                            "table": "eval_tasks",
                            "status": "success",
                        },
                    )
                    log_counter(
                        "eval_db_operation_success",
                        labels={"operation": "create_task", "table": "eval_tasks"},
                    )
                    log_histogram(
                        "eval_db_record_size",
                        len(config_json),
                        labels={"table": "eval_tasks", "field": "config_data"},
                    )

                    logger.info(f"Created eval task: {name} ({task_id})")
                    return task_id

            except sqlite3.IntegrityError as e:
                duration = time.time() - start_time
                log_histogram(
                    "eval_db_operation_duration",
                    duration,
                    labels={
                        "operation": "create_task",
                        "table": "eval_tasks",
                        "status": "error",
                    },
                )
                log_counter(
                    "eval_db_operation_error",
                    labels={
                        "operation": "create_task",
                        "table": "eval_tasks",
                        "error_type": "integrity_error",
                    },
                )
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        f"Task with name '{name}' already exists", "eval_tasks", name
                    )
                raise EvalsDBError(f"Failed to create task: {e}")

    def update_task(
        self,
        task_id: str,
        name: str = None,
        description: str = None,
        config_data: Dict[str, Any] = None,
    ) -> bool:
        """Update an existing task.

        ``name`` is cleaned through the same ``_clean_task_name`` helper
        ``create_task`` uses (control-char filter + strip + blank rejection)
        so the two paths cannot drift again -- this used to only ``.strip()``
        and never rejected a blank name (task-1482 hygiene parity).
        ``description`` is likewise cleaned through the same
        ``_clean_task_description`` helper ``create_task`` uses
        (control-char filter, no strip, no blank rejection) -- this used
        to pass ``description`` straight through with no cleaning at all
        (task-1614 hygiene parity).

        Raises:
            InputError: If ``name`` is given and, once cleaned, is empty.
            ConflictError: If the cleaned ``name`` collides with another
                task's name -- ``eval_tasks.name`` is ``UNIQUE`` with no
                ``deleted_at`` exemption, so this includes a soft-deleted
                task's name, not only a live one.
        """
        updates = []
        params = []

        if name is not None:
            updates.append("name = ?")
            params.append(_clean_task_name(name))

        if description is not None:
            updates.append("description = ?")
            params.append(_clean_task_description(description))

        if config_data is not None:
            updates.append("config_data = ?")
            params.append(json.dumps(config_data))

        if not updates:
            return True  # Nothing to update

        # No `version` bump: the column was inert optimistic-locking residue
        # and was removed at schema v6 (TASK-19566 F8) -- nothing ever
        # checked it, so bumping it only maintained the appearance of
        # concurrency protection that did not exist.
        updates.append("updated_at = datetime('now', 'utc')")

        query = f"UPDATE eval_tasks SET {', '.join(updates)} WHERE id = ? AND deleted_at IS NULL"
        params.append(task_id)

        with self.connection() as conn:
            try:
                with conn:
                    cursor = conn.execute(query, params)
                    if cursor.rowcount > 0:
                        logger.info(f"Updated eval task: {task_id}")
                        return True
                    return False

            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        "Task name already exists", "eval_tasks", task_id
                    )
                raise EvalsDBError(f"Failed to update task: {e}")

    def delete_task(self, task_id: str) -> bool:
        """Soft delete a task and hard-delete its character-probe annotations.

        The task row itself is soft-deleted (``deleted_at`` set), matching
        every other delete in this table. Any character-probe turn
        annotations and review state belonging to the task's run groups are
        hard-deleted in the same transaction: those two tables carry no
        ``deleted_at`` column and nothing reads them for an "undeleted"
        view, so a soft delete would just leave them permanently orphaned.
        This asymmetry is intentional -- do not "fix" it into a soft delete
        to match ``eval_tasks``.

        Args:
            task_id: The task (bench) to delete.

        Returns:
            bool: True if a live task matched and was deleted, False if no
            such live task existed (already deleted, or never existed).

        Raises:
            EvalsDBError: If the delete failed for a reason other than "no
                matching row".
        """
        with self.connection() as conn:
            try:
                with conn:
                    # Resolve the task's run groups BEFORE the soft-delete below.
                    # This is not read-after-write squeamishness: eval_runs.
                    # task_id points at eval_tasks.id directly and does not care
                    # about eval_tasks.deleted_at, so the lookup would still work
                    # after the soft-delete too. It runs first anyway so "gather
                    # everything this task owns, then remove the task and what it
                    # owns" is one clear, ordered operation rather than something
                    # that happens to work because of an unrelated table's lack
                    # of a filter. It is inside this `try` (not before it) so a
                    # failure here -- e.g. the `eval_runs` table being
                    # unavailable -- raises `EvalsDBError` like every other
                    # failure in this method, rather than leaking sqlite3's own
                    # driver exception past this method's documented contract.
                    #
                    # It is also inside this `with conn:` (not just the `try`),
                    # sharing one transaction with the UPDATE and the cascade
                    # below: a run group whose `eval_runs` row this SELECT
                    # already read is guaranteed to still be resolvable to the
                    # same task by the time the UPDATE runs, and a failure
                    # anywhere in this method -- including in the cascade --
                    # rolls back the soft-delete too, rather than leaving a task
                    # marked deleted with a run group this SELECT never saw.
                    run_group_ids = [
                        row["run_group_id"]
                        for row in conn.execute(
                            "SELECT DISTINCT run_group_id FROM eval_runs "
                            "WHERE task_id = ? AND run_group_id IS NOT NULL",
                            (task_id,),
                        ).fetchall()
                    ]

                    cursor = conn.execute(
                        """
                    UPDATE eval_tasks
                    SET deleted_at = datetime('now', 'utc'),
                        updated_at = datetime('now', 'utc')
                    WHERE id = ? AND deleted_at IS NULL
                """,
                        (task_id,),
                    )

                    if cursor.rowcount > 0:
                        logger.info(f"Deleted eval task: {task_id}")
                        # Cascades the task's character-probe annotations in
                        # the same transaction (nested `with conn:` blocks on
                        # one sqlite3 connection share the current transaction
                        # rather than opening a separate one, so a failure here
                        # rolls back the soft-delete above too).
                        self.delete_probe_annotations_for_run_groups(run_group_ids)
                        return True
                    return False

            except Exception as e:
                raise EvalsDBError(f"Failed to delete task: {e}")

    def delete_probe_annotations_for_run_groups(
        self, run_group_ids: Sequence[str]
    ) -> int:
        """Hard-delete every character-probe annotation for these run groups.

        Annotations and review state describe one run's answers and mean
        nothing without them, so they are removed with the run rather than
        left orphaned -- see ``delete_task``, the only caller today.

        The id list is deleted in batches of
        ``_PROBE_ANNOTATION_CASCADE_BATCH_SIZE`` rather than one
        ``IN (?, ?, ...)`` per id: a bench with more run groups than
        SQLite's host-parameter limit would otherwise make this call raise
        and leave the bench undeletable (TASK-1691 phase 3a finding 1).

        Args:
            run_group_ids: The run groups whose annotations and review
                state should be removed. Falsy entries (``None``, ``""``)
                are ignored; an empty sequence is a no-op.

        Returns:
            int: Rows removed across both tables. Zero is a normal result
            -- a run group nobody reviewed has no annotations.

        Raises:
            EvalsDBError: If a cascade table name fails
                ``sql_validation.validate_identifier``. Both names are
                literals defined in this module and this should never
                happen in practice; the check is defense-in-depth against
                that assumption changing later.
        """
        ids = [str(rg) for rg in run_group_ids if rg]
        if not ids:
            return 0

        for table in _PROBE_ANNOTATION_CASCADE_TABLES:
            if not validate_identifier(table, "table name"):
                raise EvalsDBError(
                    f"Refusing to cascade-delete probe annotations: "
                    f"{table!r} failed SQL identifier validation."
                )

        removed = 0
        with self.connection() as conn:
            with conn:
                # Table names come from the literal tuple above, never from a
                # caller; only the run_group_id values are bind parameters.
                for table in _PROBE_ANNOTATION_CASCADE_TABLES:
                    for start in range(
                        0, len(ids), _PROBE_ANNOTATION_CASCADE_BATCH_SIZE
                    ):
                        batch = ids[
                            start : start + _PROBE_ANNOTATION_CASCADE_BATCH_SIZE
                        ]
                        placeholders = ",".join("?" for _ in batch)
                        cursor = conn.execute(
                            f"DELETE FROM {table} WHERE run_group_id IN ({placeholders})",
                            batch,
                        )
                        removed += cursor.rowcount
            return removed

    def get_task(
        self, task_id: str, include_deleted: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Get task by ID."""
        start_time = time.time()

        # Log DB operation start
        log_counter(
            "eval_db_operation_started",
            labels={"operation": "get_task", "table": "eval_tasks"},
        )

        with self.connection() as conn:
            query = "SELECT * FROM eval_tasks WHERE id = ?"
            if not include_deleted:
                query += " AND deleted_at IS NULL"

            cursor = conn.execute(query, (task_id,))

            row = cursor.fetchone()

            # Log operation metrics
            duration = time.time() - start_time
            status = "found" if row else "not_found"
            log_histogram(
                "eval_db_operation_duration",
                duration,
                labels={
                    "operation": "get_task",
                    "table": "eval_tasks",
                    "status": status,
                },
            )
            log_counter(
                "eval_db_operation_success",
                labels={
                    "operation": "get_task",
                    "table": "eval_tasks",
                    "status": status,
                },
            )

            if row:
                task = dict(row)
                task["config_data"] = json.loads(task["config_data"])
                return task
            return None

    def list_tasks(
        self, task_type: str = None, limit: int = 100, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """List evaluation tasks with optional filtering."""
        with self.connection() as conn:
            query = "SELECT * FROM eval_tasks WHERE deleted_at IS NULL"
            params = []

            if task_type:
                query += " AND task_type = ?"
                params.append(task_type)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor = conn.execute(query, params)
            tasks = []
            for row in cursor.fetchall():
                task = dict(row)
                task["config_data"] = json.loads(task["config_data"])
                tasks.append(task)

            return tasks

    def search_tasks(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Search tasks using FTS5.

        Args:
            query: Plain user text, matched as ONE quoted literal FTS5
                PHRASE (``build_phrase_match_query``) -- the words must be
                adjacent and in order, which is what this seam did before
                TASK-19558 too. Short or punctuation-bearing queries take
                the LIKE branch below instead. FTS5 operators are inert.
            limit: Maximum number of rows to return.

        Returns:
            The matching task dicts; empty when ``query`` is not searchable.
        """
        if not isinstance(query, str):
            # task-19558 (E2 sweep): `None` from an unset filter reached the
            # generator below and raised a bare `TypeError`. Pre-dates the
            # task -- fixed here because it is the same failure mode, at the
            # last seam in this family that still had it.
            return []
        with self.connection() as conn:
            # Remove null bytes and other control characters
            query = "".join(c for c in query if c.isprintable() and ord(c) != 0)

            # FTS5 tokenization drops punctuation-only terms, so use literal LIKE
            # for short or non-token-like queries.
            if len(query) <= 2 or any(not (c.isalnum() or c.isspace()) for c in query):
                # Escape LIKE metacharacters so a literal '%'/'_' matches itself.
                # This branch is chosen *because* the query has punctuation, so an
                # unescaped '_' or '%' otherwise matches every row. Precedent:
                # Prompts_DB._escape_library_prompt_like.
                like_term = (
                    query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                )
                cursor = conn.execute(
                    """
                SELECT * FROM eval_tasks
                WHERE (name LIKE ? ESCAPE '\\' OR description LIKE ? ESCAPE '\\') AND deleted_at IS NULL
                ORDER BY created_at DESC LIMIT ?
            """,
                    (f"%{like_term}%", f"%{like_term}%", limit),
                )
            else:
                # For normal queries, use FTS5 with proper escaping (the ONE
                # escape lives in `Utils/fts5_match_forms`; TASK-19558). Phrase,
                # not AND-of-tokens: this seam bound a quoted PHRASE before the
                # task too, so widening it would be an unmeasured behaviour
                # change riding along with a security fix.
                safe_query = build_phrase_match_query(query)
                if not safe_query:
                    return []
                cursor = conn.execute(
                    """
                SELECT t.* FROM eval_tasks t
                JOIN eval_tasks_fts fts ON t.id = fts.id
                WHERE eval_tasks_fts MATCH ? AND t.deleted_at IS NULL
                ORDER BY rank LIMIT ?
            """,
                    (safe_query, limit),
                )

            tasks = []
            for row in cursor.fetchall():
                task = dict(row)
                task["config_data"] = json.loads(task["config_data"])
                tasks.append(task)

            return tasks

    # --- Dataset Management ---

    def create_dataset(
        self,
        name: str,
        format: str,
        source_path: str,
        description: str = None,
        metadata: Dict[str, Any] = None,
    ) -> str:
        """Create a new evaluation dataset."""
        if not name or not name.strip():
            raise InputError("Dataset name cannot be empty")

        if format not in ["huggingface", "json", "csv", "custom"]:
            raise InputError(f"Invalid format: {format}")

        if not source_path or not source_path.strip():
            raise InputError("Source path cannot be empty")

        dataset_id = str(uuid.uuid4())
        metadata_json = json.dumps(metadata or {})

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO eval_datasets (id, name, description, format, source_path, 
                                             metadata, client_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                        (
                            dataset_id,
                            name.strip(),
                            description,
                            format,
                            source_path.strip(),
                            metadata_json,
                            self.client_id,
                        ),
                    )

                    logger.info(f"Created eval dataset: {name} ({dataset_id})")
                    return dataset_id

            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        f"Dataset with name '{name}' already exists",
                        "eval_datasets",
                        name,
                    )
                raise EvalsDBError(f"Failed to create dataset: {e}")

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Get dataset by ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT * FROM eval_datasets 
            WHERE id = ? AND deleted_at IS NULL
        """,
                (dataset_id,),
            )

            row = cursor.fetchone()
            if row:
                dataset = dict(row)
                dataset["metadata"] = json.loads(dataset["metadata"])
                return dataset
            return None

    def list_datasets(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """List evaluation datasets.

        ``id DESC`` is a deterministic tiebreak on top of ``created_at
        DESC``: ``created_at`` is written by SQLite's ``datetime('now')``
        at one-second granularity, so two datasets created in the same
        second (e.g. two probe-set imports back to back) tie, and SQLite's
        order for tied rows is unspecified -- which made "the newest
        dataset" (``list_datasets``'s first row) a coin flip between them.
        ``id`` is a ``uuid4`` string, so the tiebreak order is arbitrary
        but STABLE, which is the property callers actually need (see
        ``EvalsScreen._on_new_character_bench_requested``'s "the first
        entry IS the newest probe set" note, task-1913 AC4).
        """
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT * FROM eval_datasets
            WHERE deleted_at IS NULL
            ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?
        """,
                (limit, offset),
            )

            datasets = []
            for row in cursor.fetchall():
                dataset = dict(row)
                dataset["metadata"] = json.loads(dataset["metadata"])
                datasets.append(dataset)

            return datasets

    def update_dataset(
        self,
        dataset_id: str,
        name: str = None,
        description: str = None,
        format: str = None,
        source_path: str = None,
        metadata: Dict[str, Any] = None,
    ) -> bool:
        """Update an evaluation dataset."""
        if name is not None and not name.strip():
            raise InputError("Dataset name cannot be empty")

        if format is not None and format not in [
            "huggingface",
            "json",
            "csv",
            "custom",
        ]:
            raise InputError(f"Invalid format: {format}")

        if source_path is not None and not source_path.strip():
            raise InputError("Source path cannot be empty")

        updates = []
        params = []
        if name is not None:
            updates.append("name = ?")
            params.append(name.strip())
        if description is not None:
            updates.append("description = ?")
            params.append(description)
        if format is not None:
            updates.append("format = ?")
            params.append(format)
        if source_path is not None:
            updates.append("source_path = ?")
            params.append(source_path.strip())
        if metadata is not None:
            updates.append("metadata = ?")
            params.append(json.dumps(metadata or {}))

        if not updates:
            return self.get_dataset(dataset_id) is not None

        # No `version` bump -- same v6 rationale as `update_task` above
        # (TASK-19566 F8): the column was never read by anyone.
        updates.append("updated_at = datetime('now', 'utc')")
        params.append(dataset_id)

        with self.connection() as conn:
            try:
                with conn:
                    cursor = conn.execute(
                        f"""
                    UPDATE eval_datasets
                    SET {", ".join(updates)}
                    WHERE id = ? AND deleted_at IS NULL
                """,
                        params,
                    )
                    return cursor.rowcount > 0
            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        f"Dataset with name '{name}' already exists",
                        "eval_datasets",
                        name,
                    )
                raise EvalsDBError(f"Failed to update dataset: {e}")

    def delete_dataset(self, dataset_id: str) -> bool:
        """Soft delete a dataset."""
        with self.connection() as conn:
            with conn:
                cursor = conn.execute(
                    """
                UPDATE eval_datasets
                SET deleted_at = datetime('now', 'utc'),
                    updated_at = datetime('now', 'utc')
                WHERE id = ? AND deleted_at IS NULL
            """,
                    (dataset_id,),
                )
                return cursor.rowcount > 0

    def search_datasets(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Search datasets using FTS5.

        Args:
            query: Plain user text, matched as ONE quoted literal FTS5
                PHRASE (``build_phrase_match_query``) -- the words must be
                adjacent and in order, as this seam did before TASK-19558.
                FTS5 operators in it are inert.
            limit: Maximum number of rows to return.

        Returns:
            The matching dataset dicts; empty when ``query`` is not
            searchable (None, empty, NUL-bearing or punctuation-only).
        """
        # Escape special characters in FTS5 query by wrapping in quotes.
        # TASK-19558: this wrapping never doubled an embedded `"`, so a
        # dataset search containing one raised OperationalError and one
        # shaped `x" OR name:"y` escaped the literal into a live column
        # filter. `build_phrase_match_query` is the ONE escape; phrase
        # rather than AND-of-tokens because this seam bound a phrase before
        # the task too (see `search_tasks`).
        safe_query = build_phrase_match_query(query)
        if not safe_query:
            return []

        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT d.* FROM eval_datasets d
            JOIN eval_datasets_fts fts ON d.id = fts.id
            WHERE eval_datasets_fts MATCH ? AND d.deleted_at IS NULL
            ORDER BY rank LIMIT ?
        """,
                (safe_query, limit),
            )

            datasets = []
            for row in cursor.fetchall():
                dataset = dict(row)
                dataset["metadata"] = json.loads(dataset["metadata"])
                datasets.append(dataset)

            return datasets

    # --- Model Management ---

    def create_model(
        self, name: str, provider: str, model_id: str, config: Dict[str, Any] = None
    ) -> str:
        """Create a new model configuration."""
        if not all([name.strip(), provider.strip(), model_id.strip()]):
            raise InputError("Name, provider, and model_id cannot be empty")

        model_uuid = str(uuid.uuid4())
        config_json = json.dumps(config or {})

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO eval_models (id, name, provider, model_id, config, client_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                """,
                        (
                            model_uuid,
                            name.strip(),
                            provider.strip(),
                            model_id.strip(),
                            config_json,
                            self.client_id,
                        ),
                    )

                    logger.info(f"Created eval model: {name} ({model_uuid})")
                    return model_uuid

            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        f"Model with name '{name}', provider '{provider}', and model_id '{model_id}' already exists",
                        "eval_models",
                        f"{name}:{provider}:{model_id}",
                    )
                raise EvalsDBError(f"Failed to create model: {e}")

    @staticmethod
    def _loads_json_or_default(value: Any, default: Any, *, column: str) -> Any:
        """Parse a JSON column, tolerating NULL (TASK-21519).

        Rows created without their config columns carry NULL, and
        ``json.loads(None)`` raises TypeError out of lookup APIs whose
        consumers include the Evals screen; NULL parses to ``default``.
        Malformed stored JSON is NOT tolerated (PR #2634 review): silently
        substituting the default let corrupt rows fabricate empty config
        into downstream consumers (e.g. grid reconstruction) undiagnosed;
        it raises ``EvalsDBError`` naming the column instead.
        """
        if value is None:
            return default
        try:
            return json.loads(value)
        except (TypeError, ValueError) as exc:
            raise EvalsDBError(f"Corrupt JSON in {column}: {exc!r}") from exc

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get model by ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT * FROM eval_models 
            WHERE id = ? AND deleted_at IS NULL
        """,
                (model_id,),
            )

            row = cursor.fetchone()
            if row:
                model = dict(row)
                model["config"] = self._loads_json_or_default(
                    model["config"], {}, column="eval_models.config"
                )
                return model
            return None

    def list_models(
        self, provider: str = None, limit: int = 100, offset: int = 0,
        *, providers: Sequence[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """List evaluation models with optional provider filtering."""
        with self.connection() as conn:
            query = "SELECT * FROM eval_models WHERE deleted_at IS NULL"
            params = []

            if provider:
                query += " AND provider = ?"
                params.append(provider)

            if providers is not None:
                normalized = tuple(key.lower() for key in providers)
                if not normalized:
                    return []
                placeholders = ", ".join("?" for _ in normalized)
                query += f" AND lower(provider) IN ({placeholders})"
                params.extend(normalized)

            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor = conn.execute(query, params)
            models = []
            for row in cursor.fetchall():
                model = dict(row)
                model["config"] = self._loads_json_or_default(
                    model["config"], {}, column="eval_models.config"
                )
                models.append(model)

            return models

    # --- Evaluation Run Management ---

    def create_run(
        self,
        name: str,
        task_id: str,
        model_id: str,
        config_overrides: Dict[str, Any] = None,
    ) -> str:
        """Create a new evaluation run."""
        start_time = time.time()

        if not all([name.strip(), task_id.strip(), model_id.strip()]):
            raise InputError("Name, task_id, and model_id cannot be empty")

        # Verify task and model exist
        if not self.get_task(task_id):
            raise InputError(f"Task {task_id} not found")
        if not self.get_model(model_id):
            raise InputError(f"Model {model_id} not found")

        run_id = str(uuid.uuid4())
        config_json = json.dumps(config_overrides or {})

        # Log DB operation start
        log_counter(
            "eval_db_operation_started",
            labels={"operation": "create_run", "table": "eval_runs"},
        )

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO eval_runs (id, name, task_id, model_id, config_overrides, client_id)
                    VALUES (?, ?, ?, ?, ?, ?)
                """,
                        (
                            run_id,
                            name.strip(),
                            task_id,
                            model_id,
                            config_json,
                            self.client_id,
                        ),
                    )

                    # Log successful operation
                    duration = time.time() - start_time
                    log_histogram(
                        "eval_db_operation_duration",
                        duration,
                        labels={
                            "operation": "create_run",
                            "table": "eval_runs",
                            "status": "success",
                        },
                    )
                    log_counter(
                        "eval_db_operation_success",
                        labels={"operation": "create_run", "table": "eval_runs"},
                    )

                    logger.info(f"Created eval run: {name} ({run_id})")
                    return run_id

            except Exception as e:
                duration = time.time() - start_time
                log_histogram(
                    "eval_db_operation_duration",
                    duration,
                    labels={
                        "operation": "create_run",
                        "table": "eval_runs",
                        "status": "error",
                    },
                )
                log_counter(
                    "eval_db_operation_error",
                    labels={
                        "operation": "create_run",
                        "table": "eval_runs",
                        "error_type": type(e).__name__,
                    },
                )
                raise

    def update_run_status(self, run_id: str, status: str, error_message: str = None):
        """Update run status."""
        if status not in ["pending", "running", "completed", "failed", "cancelled"]:
            raise InputError(f"Invalid status: {status}")

        with self.connection() as conn:
            now = datetime.now(timezone.utc).isoformat()

            with conn:
                if status == "running" and not error_message:
                    conn.execute(
                        """
                    UPDATE eval_runs 
                    SET status = ?, start_time = ?, updated_at = ?
                    WHERE id = ?
                """,
                        (status, now, now, run_id),
                    )
                elif status in ["completed", "failed", "cancelled"]:
                    conn.execute(
                        """
                    UPDATE eval_runs 
                    SET status = ?, end_time = ?, error_message = ?, updated_at = ?
                    WHERE id = ?
                """,
                        (status, now, error_message, now, run_id),
                    )
                else:
                    conn.execute(
                        """
                    UPDATE eval_runs 
                    SET status = ?, error_message = ?, updated_at = ?
                    WHERE id = ?
                """,
                        (status, error_message, now, run_id),
                    )

    def update_run(self, run_id: str, updates: Dict[str, Any]):
        """
        Update evaluation run with arbitrary fields.

        Args:
            run_id: ID of the run to update
            updates: Dictionary of fields to update
        """
        if "status" in updates:
            # Use the existing status update method for status changes
            self.update_run_status(
                run_id, updates["status"], updates.get("error_message")
            )
        else:
            # Handle other field updates
            with self.connection() as conn:
                now = datetime.now(timezone.utc).isoformat()

                # Build update query dynamically
                allowed_fields = [
                    "error_message",
                    "end_time",
                    "metrics_summary",
                    "config_overrides",
                    "run_group_id",
                    "total_samples",
                ]
                fields_to_update = []
                values = []

                for field, value in updates.items():
                    if field in allowed_fields:
                        fields_to_update.append(f"{field} = ?")
                        if field in [
                            "metrics_summary",
                            "config_overrides",
                        ] and isinstance(value, dict):
                            values.append(json.dumps(value))
                        else:
                            values.append(value)

                if fields_to_update:
                    fields_to_update.append("updated_at = ?")
                    values.extend([now, run_id])

                    query = f"""
                    UPDATE eval_runs 
                    SET {", ".join(fields_to_update)}
                    WHERE id = ?
                """

                    with conn:
                        conn.execute(query, values)
                    if "run_group_id" in updates:
                        self.invalidate_run_group_failure_cache()

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get evaluation run by ID."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT r.*, t.name as task_name, m.name as model_name
            FROM eval_runs r
            JOIN eval_tasks t ON r.task_id = t.id
            JOIN eval_models m ON r.model_id = m.id
            WHERE r.id = ? AND r.deleted_at IS NULL
        """,
                (run_id,),
            )

            row = cursor.fetchone()
            if row:
                run = dict(row)
                run["config_overrides"] = self._loads_json_or_default(
                    run["config_overrides"], {}, column="eval_runs.config_overrides"
                )
                return run
            return None

    def list_runs(
        self,
        status: str = None,
        task_id: str = None,
        model_id: str = None,
        run_group_id: str = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List evaluation runs with optional filtering.

        Args:
            status: Restrict to runs with this status.
            task_id: Restrict to runs belonging to this task.
            model_id: Restrict to runs belonging to this model.
            run_group_id: Restrict to runs sharing this run_group_id (see
                idx_eval_runs_group). Filtering here in SQL -- rather than
                fetching a page and filtering in Python -- is what lets a
                caller find a run group regardless of how many newer runs
                exist ahead of it.
            limit: Maximum rows to return.
            offset: Rows to skip, for paging.

        Returns:
            Matching eval_runs rows (newest first), each with config_overrides
            parsed from JSON.
        """
        with self.connection() as conn:
            query = """
            SELECT r.*, t.name as task_name, m.name as model_name
            FROM eval_runs r
            JOIN eval_tasks t ON r.task_id = t.id
            JOIN eval_models m ON r.model_id = m.id
            WHERE r.deleted_at IS NULL
        """
            params = []

            if status:
                query += " AND r.status = ?"
                params.append(status)
            if task_id:
                query += " AND r.task_id = ?"
                params.append(task_id)
            if model_id:
                query += " AND r.model_id = ?"
                params.append(model_id)
            if run_group_id:
                query += " AND r.run_group_id = ?"
                params.append(run_group_id)

            query += " ORDER BY r.created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor = conn.execute(query, params)
            runs = []
            for row in cursor.fetchall():
                run = dict(row)
                run["config_overrides"] = self._loads_json_or_default(
                    run["config_overrides"], {}, column="eval_runs.config_overrides"
                )
                runs.append(run)

            return runs

    def previous_skill_eval_report(self, task_id: str, group_id: str) -> Optional[dict]:
        """Return the nearest older group's saved report, ordering timestamp ties by group ID."""
        with self.connection() as conn:
            row = conn.execute(
                """
                WITH groups AS (
                    SELECT run_group_id AS id, MAX(created_at) AS latest
                    FROM eval_runs
                    WHERE task_id = ? AND deleted_at IS NULL AND run_group_id <> ''
                    GROUP BY run_group_id
                )
                SELECT json_extract(r.config_overrides, '$.skill_eval_report')
                FROM groups AS candidate
                JOIN groups AS current ON current.id = ?
                JOIN eval_runs AS r ON r.run_group_id = candidate.id AND r.task_id = ?
                WHERE (candidate.latest, candidate.id) < (current.latest, current.id)
                  AND r.deleted_at IS NULL
                  AND json_type(CASE WHEN json_valid(r.config_overrides) THEN r.config_overrides END,
                                '$.skill_eval_report') = 'object'
                ORDER BY candidate.latest DESC, candidate.id DESC, r.created_at DESC, r.rowid ASC
                LIMIT 1
                """,
                (task_id, group_id, task_id),
            ).fetchone()
        return json.loads(row[0]) if row is not None else None

    def run_group_artifact_counts(self, group_id: str) -> list[tuple[str, int]]:
        """Count artifacts by run in the detail view's newest-run-first display order."""
        with self.connection() as conn:
            return [
                (row[0], row[1]) for row in conn.execute(
                    """
                    SELECT r.id, (SELECT COUNT(*) FROM eval_results e WHERE e.run_id = r.id)
                    FROM eval_runs r
                    WHERE r.run_group_id = ? AND r.deleted_at IS NULL
                    ORDER BY r.created_at DESC, r.rowid ASC
                    """,
                    (group_id,),
                )
            ]

    # --- Results Management ---

    def store_result(
        self,
        run_id: str,
        sample_id: str,
        input_data: Dict[str, Any],
        actual_output: str,
        expected_output: str = None,
        logprobs: Dict[str, Any] = None,
        metrics: Dict[str, Any] = None,
        metadata: Dict[str, Any] = None,
    ) -> str:
        """Store individual evaluation result."""
        start_time = time.time()
        result_id = str(uuid.uuid4())

        # Log DB operation start
        log_counter(
            "eval_db_operation_started",
            labels={"operation": "store_result", "table": "eval_results"},
        )

        # Calculate data sizes
        input_size = len(json.dumps(input_data))
        output_size = len(actual_output) if actual_output else 0
        metrics_size = len(json.dumps(metrics or {}))

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO eval_results 
                    (id, run_id, sample_id, input_data, expected_output, actual_output, 
                     logprobs, metrics, metadata, client_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                        (
                            result_id,
                            run_id,
                            sample_id,
                            json.dumps(input_data),
                            expected_output,
                            actual_output,
                            json.dumps(logprobs or {}),
                            json.dumps(metrics or {}),
                            json.dumps(metadata or {}),
                            self.client_id,
                        ),
                    )

                    # Update completed samples count
                    conn.execute(
                        """
                    UPDATE eval_runs 
                    SET completed_samples = completed_samples + 1, updated_at = ?
                    WHERE id = ?
                """,
                        (datetime.now(timezone.utc).isoformat(), run_id),
                    )

                    # Log successful operation
                    duration = time.time() - start_time
                    log_histogram(
                        "eval_db_operation_duration",
                        duration,
                        labels={
                            "operation": "store_result",
                            "table": "eval_results",
                            "status": "success",
                        },
                    )
                    log_counter(
                        "eval_db_operation_success",
                        labels={"operation": "store_result", "table": "eval_results"},
                    )

                    # Log data sizes
                    log_histogram(
                        "eval_db_result_input_size",
                        input_size,
                        labels={"table": "eval_results"},
                    )
                    log_histogram(
                        "eval_db_result_output_size",
                        output_size,
                        labels={"table": "eval_results"},
                    )
                    log_histogram(
                        "eval_db_result_metrics_size",
                        metrics_size,
                        labels={"table": "eval_results"},
                    )

                # Invalidate after the result and completed-samples update
                # commit together, including any rail read during the write.
                self.invalidate_run_group_failure_cache()
                return result_id

            except Exception as e:
                duration = time.time() - start_time
                log_histogram(
                    "eval_db_operation_duration",
                    duration,
                    labels={
                        "operation": "store_result",
                        "table": "eval_results",
                        "status": "error",
                    },
                )
                log_counter(
                    "eval_db_operation_error",
                    labels={
                        "operation": "store_result",
                        "table": "eval_results",
                        "error_type": type(e).__name__,
                    },
                )
                raise

    def store_run_metrics(self, run_id: str, metrics: Dict[str, Tuple[float, str]]):
        """Store aggregated metrics for a run.

        Args:
            run_id: ID of the evaluation run
            metrics: Dict mapping metric_name to (value, type) tuples
        """
        with self.connection() as conn:
            with conn:
                for metric_name, (value, metric_type) in metrics.items():
                    conn.execute(
                        """
                    INSERT OR REPLACE INTO eval_run_metrics 
                    (run_id, metric_name, metric_value, metric_type, client_id)
                    VALUES (?, ?, ?, ?, ?)
                """,
                        (run_id, metric_name, value, metric_type, self.client_id),
                    )

    def run_group_cell_failure_counts(self) -> Dict[str, Tuple[int, int]]:
        """Per-run-group cell totals, for the library rail's "all cells in
        this completed run failed" glyph (TASK-1480 amendment).

        Neither ``eval_runs.total_samples`` nor ``completed_samples`` can
        answer "did every cell fail": ``total_samples`` is the snippet
        count a target was ASKED to run (``word_bench.storage.
        create_run_group`` sets it once, up front), and
        ``completed_samples`` is incremented on every ``store_result``
        call regardless of outcome -- a failed cell is still a stored
        result (``word_bench.storage.save_cell`` writes a ``CellError`` as
        a real ``eval_results`` row precisely so "failed" and "not yet
        run" stay distinguishable, per that function's own docstring).
        Whether a given row IS that failure is encoded only inside its
        ``logprobs`` JSON -- ``"error"`` is the discriminator key
        ``word_bench.storage._cell_from_payload`` already uses to tell a
        ``CellError`` payload (``{"schema": ..., "error": {...}}``) apart
        from a ``CellCapture`` one. This mirrors that exact check via
        SQLite's ``json_extract`` rather than introducing a second
        definition of "is this cell an error" alongside the Python one.

        One query for every run group in the database, not one query per
        group: the rail composes on every selection change, and
        ``EvalsViewModel.run_groups()`` calls this once per compose,
        regardless of how many groups it pivots -- a per-group query loop
        would turn an O(1) DB round trip into O(groups).

        Returns:
            ``{run_group_id: (total_cells, errored_cells)}``. A run group
            with zero stored cells (nothing captured yet) has no entry
        here at all -- callers should treat a missing key as
        ``(0, 0)``, never as "all failed".

        The instance memo is invalidated after result and run-group
        mutations commit. A reader overlapping a commit can return its
        snapshot, but cannot publish it as the memo for subsequent calls.
        """
        with self.connection() as conn:
            # Even a cache hit retains the repository's admission fence.
            with self._rg_failure_lock:
                if self._rg_failure_counts is not None:
                    return self._rg_failure_counts
                generation = self._rg_failure_generation
            cursor = conn.execute(
                """
            SELECT
                r.run_group_id AS group_id,
                COUNT(*) AS total_cells,
                SUM(
                    CASE WHEN json_extract(res.logprobs, '$.error') IS NOT NULL
                         THEN 1 ELSE 0 END
                ) AS errored_cells
            FROM eval_results res
            JOIN eval_runs r ON res.run_id = r.id
            WHERE r.run_group_id IS NOT NULL AND r.deleted_at IS NULL
            GROUP BY r.run_group_id
            """
            )
            counts = {
                row["group_id"]: (row["total_cells"], row["errored_cells"])
                for row in cursor.fetchall()
            }
            with self._rg_failure_lock:
                if generation == self._rg_failure_generation:
                    self._rg_failure_counts = counts
            return counts

    def invalidate_run_group_failure_cache(self) -> None:
        """Drop the memoized ``run_group_cell_failure_counts`` result.

        Call after committing changes to ``eval_results`` or its joined
        ``eval_runs.run_group_id`` / ``deleted_at`` fields. The generation
        also prevents an older reader from restoring the invalidated memo.
        """
        with self._rg_failure_lock:
            self._rg_failure_generation += 1
            self._rg_failure_counts = None

    def get_run_results(
        self, run_id: str, limit: int = 1000, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get results for a specific run."""
        start_time = time.time()

        # Log DB operation start
        log_counter(
            "eval_db_operation_started",
            labels={"operation": "get_run_results", "table": "eval_results"},
        )

        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT * FROM eval_results 
            WHERE run_id = ?
            ORDER BY created_at ASC LIMIT ? OFFSET ?
        """,
                (run_id, limit, offset),
            )

            results = []
            for row in cursor.fetchall():
                result = dict(row)
                result["input_data"] = json.loads(result["input_data"])
                result["logprobs"] = json.loads(result["logprobs"])
                result["metrics"] = json.loads(result["metrics"])
                result["metadata"] = json.loads(result["metadata"])
                results.append(result)

            # Log operation metrics
            duration = time.time() - start_time
            log_histogram(
                "eval_db_operation_duration",
                duration,
                labels={
                    "operation": "get_run_results",
                    "table": "eval_results",
                    "status": "success",
                },
            )
            log_counter(
                "eval_db_operation_success",
                labels={"operation": "get_run_results", "table": "eval_results"},
            )
            log_histogram(
                "eval_db_result_count",
                len(results),
                labels={"operation": "get_run_results", "table": "eval_results"},
            )

            return results

    def get_results_for_run(
        self, run_id: str, limit: int = 1000, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Alias for get_run_results for backward compatibility."""
        return self.get_run_results(run_id, limit, offset)

    def get_run_metrics(self, run_id: str) -> Dict[str, Any]:
        """Get aggregated metrics for a run."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT metric_name, metric_value, metric_type 
            FROM eval_run_metrics 
            WHERE run_id = ?
        """,
                (run_id,),
            )

            metrics = {}
            for row in cursor.fetchall():
                metrics[row["metric_name"]] = {
                    "value": row["metric_value"],
                    "type": row["metric_type"],
                }

            return metrics

    # --- Character Probe Review Management (task-1691 phase 1) ---
    #
    # Two separate homes, deliberately not merged:
    #   eval_probe_turn_annotations -- keyed down to turn_index, holds tags
    #     + a note about ONE turn ("it broke character on the third turn").
    #   eval_probe_review_state -- keyed one level up (no turn_index), holds
    #     reviewed_at + an optional note about a WHOLE conversation. This is
    #     the only home for "I read this and nothing was notable", which
    #     must be recordable with zero turn annotations.
    # Both use INSERT OR REPLACE against their UNIQUE key, the same
    # replace-on-conflict convention store_run_metrics already uses above:
    # re-annotating a turn, or re-marking a conversation reviewed, replaces
    # the prior row (a fresh id, created_at, and updated_at/reviewed_at)
    # rather than erroring or accumulating duplicates.

    def upsert_probe_turn_annotation(
        self,
        run_group_id: str,
        card_id: int,
        probe_index: int,
        sample_index: int,
        target_id: str,
        turn_index: int,
        tags: List[str],
        note: str = "",
    ) -> None:
        """Create or replace one conversation turn's annotation.

        Args:
            run_group_id: The run group the conversation belongs to.
            card_id: The character card's ``character_cards.id``.
            probe_index: The probe's zero-based index within its probe set.
            sample_index: The zero-based sample number for this cell.
            target_id: The target's ``eval_models.id``.
            turn_index: The zero-based turn within the conversation.
            tags: Tag slugs describing this turn. Stored as a JSON list.
            note: Free-text reviewer note for this turn.
        """
        with self.connection() as conn:
            with conn:
                conn.execute(
                    """
                INSERT OR REPLACE INTO eval_probe_turn_annotations
                (run_group_id, card_id, probe_index, sample_index, target_id,
                 turn_index, tags, note, client_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        run_group_id,
                        card_id,
                        probe_index,
                        sample_index,
                        target_id,
                        turn_index,
                        json.dumps(list(tags)),
                        note,
                        self.client_id,
                    ),
                )

    def list_probe_turn_annotations(self, run_group_id: str) -> List[Dict[str, Any]]:
        """Every turn annotation recorded for one run group.

        Args:
            run_group_id: The run group to read.

        Returns:
            Matching ``eval_probe_turn_annotations`` rows, each with ``tags``
            parsed from JSON into a list.
        """
        with self.connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM eval_probe_turn_annotations WHERE run_group_id = ?",
                (run_group_id,),
            )
            rows = []
            for row in cursor.fetchall():
                data = dict(row)
                data["tags"] = json.loads(data["tags"])
                rows.append(data)
            return rows

    def upsert_probe_review_state(
        self,
        run_group_id: str,
        card_id: int,
        probe_index: int,
        sample_index: int,
        target_id: str,
        note: str = "",
    ) -> None:
        """Mark one conversation reviewed, creating or replacing its state.

        Args:
            run_group_id: The run group the conversation belongs to.
            card_id: The character card's ``character_cards.id``.
            probe_index: The probe's zero-based index within its probe set.
            sample_index: The zero-based sample number for this cell.
            target_id: The target's ``eval_models.id``.
            note: Free-text reviewer note for the whole conversation. Empty
                is a normal value -- "reviewed, nothing notable" carries no
                note at all.
        """
        with self.connection() as conn:
            with conn:
                conn.execute(
                    """
                INSERT OR REPLACE INTO eval_probe_review_state
                (run_group_id, card_id, probe_index, sample_index, target_id,
                 note, client_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        run_group_id,
                        card_id,
                        probe_index,
                        sample_index,
                        target_id,
                        note,
                        self.client_id,
                    ),
                )

    def list_probe_review_state(self, run_group_id: str) -> List[Dict[str, Any]]:
        """Every conversation's review state for one run group.

        Args:
            run_group_id: The run group to read.

        Returns:
            Matching ``eval_probe_review_state`` rows.
        """
        with self.connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM eval_probe_review_state WHERE run_group_id = ?",
                (run_group_id,),
            )
            return [dict(row) for row in cursor.fetchall()]

    # --- Analysis Methods ---

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Compare metrics across multiple runs."""
        if not run_ids:
            return {}

        with self.connection() as conn:
            placeholders = ",".join(["?"] * len(run_ids))

            cursor = conn.execute(
                f"""
            SELECT r.id, r.name, m.metric_name, m.metric_value, m.metric_type
            FROM eval_runs r
            JOIN eval_run_metrics m ON r.id = m.run_id
            WHERE r.id IN ({placeholders})
            ORDER BY r.name, m.metric_name
        """,
                run_ids,
            )

            comparison = {}
            for row in cursor.fetchall():
                run_name = row["name"]
                if run_name not in comparison:
                    comparison[run_name] = {"run_id": row["id"], "metrics": {}}

                comparison[run_name]["metrics"][row["metric_name"]] = {
                    "value": row["metric_value"],
                    "type": row["metric_type"],
                }

            return comparison

    # --- A/B Testing Methods ---

    def create_ab_test(
        self,
        test_id: str,
        name: str,
        description: str,
        task_id: str,
        model_a_id: str,
        model_b_id: str,
        config: Dict[str, Any],
    ) -> str:
        """Create a new A/B test."""
        if not all(
            [
                test_id.strip(),
                name.strip(),
                task_id.strip(),
                model_a_id.strip(),
                model_b_id.strip(),
            ]
        ):
            raise InputError("Required fields cannot be empty")

        # Verify task and models exist
        if not self.get_task(task_id):
            raise InputError(f"Task {task_id} not found")
        if not self.get_model(model_a_id):
            raise InputError(f"Model {model_a_id} not found")
        if not self.get_model(model_b_id):
            raise InputError(f"Model {model_b_id} not found")

        ab_id = str(uuid.uuid4())
        config_json = json.dumps(config)

        with self.connection() as conn:
            try:
                with conn:
                    conn.execute(
                        """
                    INSERT INTO ab_tests 
                    (id, test_id, name, description, task_id, model_a_id, model_b_id, 
                     config, client_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                        (
                            ab_id,
                            test_id,
                            name.strip(),
                            description,
                            task_id,
                            model_a_id,
                            model_b_id,
                            config_json,
                            self.client_id,
                        ),
                    )

                    logger.info(f"Created A/B test: {name} ({ab_id})")
                    return ab_id

            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint failed" in str(e):
                    raise ConflictError(
                        f"A/B test with ID '{test_id}' already exists",
                        "ab_tests",
                        test_id,
                    )
                raise EvalsDBError(f"Failed to create A/B test: {e}")

    def update_ab_test_status(
        self, test_id: str, status: str, error_message: str = None
    ):
        """Update A/B test status."""
        if status not in ["pending", "running", "completed", "failed", "cancelled"]:
            raise InputError(f"Invalid status: {status}")

        with self.connection() as conn:
            now = datetime.now(timezone.utc).isoformat()

            with conn:
                if status == "running":
                    conn.execute(
                        """
                    UPDATE ab_tests 
                    SET status = ?, started_at = ?, updated_at = ?
                    WHERE test_id = ?
                """,
                        (status, now, now, test_id),
                    )
                elif status in ["completed", "failed", "cancelled"]:
                    conn.execute(
                        """
                    UPDATE ab_tests 
                    SET status = ?, completed_at = ?, updated_at = ?
                    WHERE test_id = ?
                """,
                        (status, now, now, test_id),
                    )

    def update_ab_test_results(self, test_id: str, result: "ABTestResult"):
        """Update A/B test with results."""

        with self.connection() as conn:
            result_data = {
                "model_a_metrics": result.model_a_metrics,
                "model_b_metrics": result.model_b_metrics,
                "statistical_tests": result.statistical_tests,
                "winner": result.winner,
                "confidence_intervals": result.confidence_intervals,
                "model_a_latency": result.model_a_latency,
                "model_b_latency": result.model_b_latency,
                "model_a_cost": result.model_a_cost,
                "model_b_cost": result.model_b_cost,
                "sample_size": result.sample_size,
            }

            winner = result.winner if result.winner else "tie"

            with conn:
                conn.execute(
                    """
                UPDATE ab_tests 
                SET result_data = ?, winner = ?, status = 'completed', 
                    completed_at = ?, updated_at = ?
                WHERE test_id = ?
            """,
                    (
                        json.dumps(result_data),
                        winner,
                        result.completed_at.isoformat()
                        if result.completed_at
                        else datetime.now(timezone.utc).isoformat(),
                        datetime.now(timezone.utc).isoformat(),
                        test_id,
                    ),
                )

                logger.info(f"Updated A/B test results: {test_id}, winner: {winner}")

    def get_ab_test(self, test_id: str) -> Optional[Dict[str, Any]]:
        """Get A/B test by test_id."""
        with self.connection() as conn:
            cursor = conn.execute(
                """
            SELECT a.*, 
                   t.name as task_name,
                   ma.name as model_a_name,
                   mb.name as model_b_name
            FROM ab_tests a
            JOIN eval_tasks t ON a.task_id = t.id
            JOIN eval_models ma ON a.model_a_id = ma.id
            JOIN eval_models mb ON a.model_b_id = mb.id
            WHERE a.test_id = ? AND a.deleted_at IS NULL
        """,
                (test_id,),
            )

            row = cursor.fetchone()
            if row:
                test = dict(row)
                test["config"] = json.loads(test["config"])
                if test["result_data"]:
                    test["result_data"] = json.loads(test["result_data"])
                return test
            return None

    def get_ab_test_status(self, test_id: str) -> Dict[str, Any]:
        """Get the status of an A/B test."""
        test = self.get_ab_test(test_id)
        if test:
            return {
                "status": test["status"],
                "started_at": test["started_at"],
                "completed_at": test["completed_at"],
                "winner": test["winner"],
                "result_data": test.get("result_data"),
            }
        return {"status": "not_found"}

    def list_ab_tests(
        self, status: str = None, task_id: str = None, limit: int = 100, offset: int = 0
    ) -> List[Dict[str, Any]]:
        """List A/B tests with optional filtering."""
        with self.connection() as conn:
            query = """
            SELECT a.*, 
                   t.name as task_name,
                   ma.name as model_a_name,
                   mb.name as model_b_name
            FROM ab_tests a
            JOIN eval_tasks t ON a.task_id = t.id
            JOIN eval_models ma ON a.model_a_id = ma.id
            JOIN eval_models mb ON a.model_b_id = mb.id
            WHERE a.deleted_at IS NULL
        """
            params = []

            if status:
                query += " AND a.status = ?"
                params.append(status)
            if task_id:
                query += " AND a.task_id = ?"
                params.append(task_id)

            query += " ORDER BY a.created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            cursor = conn.execute(query, params)
            tests = []
            for row in cursor.fetchall():
                test = dict(row)
                test["config"] = json.loads(test["config"])
                if test["result_data"]:
                    test["result_data"] = json.loads(test["result_data"])
                tests.append(test)

            return tests

    def create_ab_test_runs(self, ab_test_id: str, run_a_id: str, run_b_id: str) -> str:
        """Link evaluation runs to an A/B test."""
        run_link_id = str(uuid.uuid4())

        with self.connection() as conn:
            with conn:
                conn.execute(
                    """
                INSERT INTO ab_test_runs (id, ab_test_id, run_a_id, run_b_id, client_id)
                VALUES (?, ?, ?, ?, ?)
            """,
                    (run_link_id, ab_test_id, run_a_id, run_b_id, self.client_id),
                )

            return run_link_id

    def close(self):
        """Close database connection."""
        if hasattr(self._local, "connection"):
            conn = self._local.connection
            with core_closing(self, conn) as allowed:
                if allowed:
                    conn.close()
                    delattr(self._local, "connection")
