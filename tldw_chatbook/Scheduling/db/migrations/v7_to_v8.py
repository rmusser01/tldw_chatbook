"""Migration from schema version 7 to version 8.

TASK-38576 / ADR-368: per-automation run intelligence is LOCAL execution
state and never syncs, which forces the storage shape -- a dedicated
``automation_run_state`` KV table (a JSON blob on ``automation_definitions``
would ride the ADR-018 sync stream) plus the retry-ladder columns
(``attempt_count``/``next_retry_at``/``retry_exhausted``) on
``automation_runs``. The ladder state is columns, not KV, because it is
per-run-row bookkeeping the dispatch loop scans for (see
``list_due_automation_retries``).
"""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING, Any, Protocol

from loguru import logger

if TYPE_CHECKING:  # pragma: no cover - typing only

    class _MigrationCapableDB(Protocol):
        def _get_connection(self) -> Any: ...

        def transaction(self) -> Any: ...


_CREATE_RUN_STATE = """CREATE TABLE IF NOT EXISTS automation_run_state (
    definition_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (definition_id, key)
)"""

_LADDER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("attempt_count", "INTEGER NOT NULL DEFAULT 0"),
    ("next_retry_at", "TEXT"),
    ("retry_exhausted", "INTEGER NOT NULL DEFAULT 0"),
)


def migrate(db: _MigrationCapableDB) -> None:
    """Apply the v7 -> v8 schema migration. Idempotent.

    Creates the run-state table (``IF NOT EXISTS``) and adds each ladder
    column only when ``PRAGMA table_info`` proves it absent, so a second
    application is a no-op and a ``:memory:`` database (one fresh
    connection per migration, see ``_initialize_schema``) lands on a
    consistent v8 schema either way.

    Args:
        db: A DB exposing ``_get_connection()``; a database with no
            ``automation_runs`` table is left untouched (pre-v4, not this
            step's to migrate).

    Returns:
        None.
    """
    with closing(db._get_connection()) as conn:
        existing = conn.execute("PRAGMA table_info(automation_runs)").fetchall()
        if not existing:
            return
        conn.execute(_CREATE_RUN_STATE)
        cols = {row[1] for row in existing}
        for name, decl in _LADDER_COLUMNS:
            if name not in cols:
                conn.execute(
                    f"ALTER TABLE automation_runs ADD COLUMN {name} {decl}"
                )
        row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        current_version = int(row[0]) if row and row[0] is not None else 0
        if current_version < 8:
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (8,))
        conn.commit()
    logger.debug(
        "Scheduling schema migrated to version 8 "
        "(automation_run_state + retry-ladder columns)"
    )


def rollback(db: _MigrationCapableDB) -> None:
    """Drop the v8 structures, returning ``db`` to schema version 7.

    Column removal uses ``ALTER TABLE ... DROP COLUMN`` -- the same house
    style ``v3_to_v4.rollback`` established ("ten columns across two
    tables make recreate disproportionate"): a table-recreate rebuild
    would copy every row AND silently lose the two v4
    ``idx_automation_runs_*`` indexes a bare captured-DDL rebuild never
    re-creates, drifting the result from the pinned v7 recovery layout.

    Run-state rows are dropped with the table -- they are local execution
    state (ADR-368), never synced, so nothing else holds a copy.

    Args:
        db: A DB exposing ``_get_connection()`` and ``transaction()``.

    Returns:
        None.
    """
    # The shared `transaction()` context manager owns the commit and the
    # rollback; the explicit BEGIN is what makes DDL + stamp ONE
    # transaction (Python's sqlite3 never opens an implicit one for DDL,
    # so a bare DROP commits on its own -- see v4_to_v5.rollback).
    with db.transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info(automation_runs)")
        }
        for name, _decl in _LADDER_COLUMNS:
            if name in cols:
                conn.execute(f"ALTER TABLE automation_runs DROP COLUMN {name}")
        if _has_table(conn, "automation_run_state"):
            conn.execute("DROP TABLE automation_run_state")
        row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        current_version = int(row[0]) if row and row[0] is not None else 0
        if current_version >= 8:
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (7,))
    logger.debug("Scheduling schema rolled back to version 7")


def _has_table(conn: Any, name: str) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchall()
    )
