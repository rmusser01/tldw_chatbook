"""Installed file paths for the two histories that diverged after ChaChaNotes v90."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB

CHACHANOTES_MERGED_VERSION = 98
CHACHANOTES_CURRENT_VERSION = 101
MOBILE_CONSOLIDATION_SCRIPT = (
    Path(__file__).parent / "migrations" / "chachanotes_v100_to_v101_mobile_consolidation.sql"
)
CHAT_DETAILS_SCRIPT = Path(__file__).parent / "migrations" / "chachanotes_v99_to_v100_research_chat_details.sql"
RESEARCH_CHAT_SCRIPT = Path(__file__).parent / "migrations" / "chachanotes_v98_to_v99_research_chat.sql"

DEV_SCRIPTS = (
    Path(__file__).parent
    / "migrations"
    / "chachanotes_v90_to_v91_replacement_lineage_by_sequence.sql",
    Path(__file__).parent / "migrations" / "chachanotes_v91_to_v92_tool_overrides.sql",
)
CHECKPOINT_SCRIPTS = (
    Path(__file__).parent / "migrations" / "chachanotes_v90_to_v91_notes_replica.sql",
    Path(__file__).parent
    / "migrations"
    / "chachanotes_v91_to_v92_notes_publication.sql",
    Path(__file__).parent
    / "migrations"
    / "chachanotes_v92_to_v93_notes_collision_review.sql",
    Path(__file__).parent
    / "migrations"
    / "chachanotes_v93_to_v94_notes_first_link.sql",
    Path(__file__).parent / "migrations" / "chachanotes_v94_to_v95_notes_purge.sql",
    Path(__file__).parent / "migrations" / "chachanotes_v95_to_v96_chat_replica.sql",
    Path(__file__).parent
    / "migrations"
    / "chachanotes_v96_to_v97_chat_attachments.sql",
)


def chachanotes_merge_scripts(version: int, history: str) -> tuple[Path, ...]:
    """Return only the missing scripts for an exact historical catalog."""
    if history == "common" and version == 90:
        return DEV_SCRIPTS + CHECKPOINT_SCRIPTS
    if history == "dev" and version in (91, 92):
        return DEV_SCRIPTS[version - 90 :] + CHECKPOINT_SCRIPTS
    if history == "checkpoint" and 91 <= version <= 97:
        return CHECKPOINT_SCRIPTS[version - 90 :] + DEV_SCRIPTS
    raise ValueError("Unsupported ChaChaNotes migration history")


# Steps that made fewer tables in the builds of some days: the version of the
# step, the table to look for, the step's SQL, and the first version that
# cannot lack it (v43 -> v44 changes sync_conflicts; v98 on is compared whole).
_INCOMPLETE_STEPS = (
    (5, "sync_conflicts", "_MIGRATE_V4_TO_V5_SQL", 44),  # 2025-06-19 to 2025-07-16
    (16, "flashcard_templates", "_MIGRATE_V15_TO_V16_SQL", 98),  # 2026-04-26
    (43, "research_quick_note_owner_proofs", "_MIGRATE_V42_TO_V43_CREATE_SQL", 98),  # 2026-08-21 to 2026-08-23
)


# The rows that today's triggers keep in each search index an old trigger could
# miscount. Most old triggers took a deleted row out once more at every later
# change. That lowers the row total that FTS5 stores, and below zero SQLite
# reports "malformed". Other builds left such totals behind too. Messages, keyword
# collections and world books are not here: step 46 fills their indexes again.
_SEARCHED_ROWS = {
    "conversations_fts": "deleted = 0 AND title IS NOT NULL",
    "character_cards_fts": "deleted = 0",
    "notes_fts": "deleted = 0",
    "world_book_entries_fts": "true",
    "chat_dictionaries_fts": "deleted = 0",
}


def _search_total_is_wrong(conn: sqlite3.Connection, index: str) -> bool:
    """Compare the row total stored in an FTS5 index with the rows it holds."""
    averages = conn.execute(f"SELECT block FROM {index}_data WHERE id = 1").fetchone()  # nosec B608
    total = 0
    for byte in averages[0] if averages else b"":  # The first varint is the total.
        total = total << 7 | byte & 0x7F
        if byte < 0x80:
            break
    return total != conn.execute(f"SELECT count(*) FROM {index}_docsize").fetchone()[0]  # nosec B608


def repair_early_objects(db: CharactersRAGDB, conn: sqlite3.Connection, version: int) -> None:
    """Bring triggers and tables of early files to what today's steps would have made.

    Only an exact, known old trigger is replaced or dropped, and only a table that
    a known build left out is added, still empty. A search index that an old trigger
    miscounted is filled again. Everything else is left for
    ``installed_history`` to judge. Runs before the first migration step,
    because the old triggers and totals make some of those steps fail.

    Args:
        db: The database being opened; it owns the SQL of the migration steps.
        conn: Its connection, inside the transaction that opens the schema.
        version: The schema version found in the file.
    """
    from .ChaChaNotes_DB import SchemaError
    from .recovery_core_schema import CHACHANOTES_OLD_TRIGGERS
    from .sql_identifier_core import split_migration_statements, strip_leading_sql_noise

    objects = {row[0]: row[1] for row in conn.execute("SELECT name, sql FROM sqlite_schema")}
    miscounted = set()
    for old, current in CHACHANOTES_OLD_TRIGGERS.items():
        name = old.split(maxsplit=3)[2]
        # The message trigger stops only step 7, and step 46 replaces it.
        if objects.get(name) == old and (name != "messages_au" or version < 7):
            conn.execute(f"DROP TRIGGER {name}")
            if current:
                conn.execute(current)
            miscounted.add(old.split(" ON ", 1)[1].split()[0])
    for index, rows in _SEARCHED_ROWS.items():
        table = index.removesuffix("_fts")
        if index in objects and (table in miscounted or _search_total_is_wrong(conn, index)):
            columns = ",".join(row[1] for row in conn.execute(f"PRAGMA table_info({index})"))
            conn.execute(f"INSERT INTO {index}({index}) VALUES('delete-all')")  # nosec B608
            conn.execute(
                f"INSERT INTO {index}(rowid,{columns}) SELECT rowid,{columns} FROM {table} WHERE {rows}"  # nosec B608
            )
    for first, table, script, end in _INCOMPLETE_STEPS:
        if first <= version < end and table not in objects:
            for statement in split_migration_statements(getattr(db, script), error_type=SchemaError):
                sql = strip_leading_sql_noise(statement)
                if sql.startswith(("CREATE TABLE", "CREATE INDEX", "CREATE UNIQUE INDEX")):
                    conn.execute(sql)


def installed_history(conn: sqlite3.Connection, version: int) -> str:
    """Require the full installed primary or shared catalog for this stamp."""
    from .ChaChaNotes_DB import SchemaError
    from .recovery_core_schema import chachanotes_history
    from .recovery_sqlite import _split_statistics

    rows = tuple(
        tuple(row)
        for row in conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_schema "
            "WHERE sql IS NOT NULL ORDER BY type, name"
        )
    )
    try:
        rows, _stats = _split_statistics(rows)
    except ValueError as exc:
        raise SchemaError(
            f"ChaChaNotes v{version} has an unsupported installed catalog"
        ) from exc
    # SiteConfigManager keeps its one table next to this schema on any file it gets.
    site_configs = {"site_configs", "idx_site_configs_domain"}
    history = chachanotes_history(
        version, tuple(row[3] for row in rows if row[1] not in site_configs)
    )
    if history is None:
        from .recovery_operations import (
            subscriptions_chachanotes_history,
            subscriptions_history_versions,
        )

        # The stored shared layouts contain that table, so these get every row.
        catalog = tuple(row[3] for row in rows)
        history = subscriptions_chachanotes_history(version, catalog)
        if history is not None and conn.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone()[0] not in subscriptions_history_versions(catalog):
            history = None
    if history is None:
        raise SchemaError(
            f"ChaChaNotes v{version} has an unsupported installed catalog"
        )
    return history


def migrate_installed_history(
    db: CharactersRAGDB, conn: sqlite3.Connection, version: int, target: int
) -> None:
    """Advance an exact historical catalog inside the constructor's transaction."""
    from .ChaChaNotes_DB import SchemaError

    history = installed_history(conn, version)
    if version == 100:
        db._run_sql_step(conn, version, MOBILE_CONSOLIDATION_SCRIPT)
        return
    if version == 99:
        db._run_sql_step(conn, version, CHAT_DETAILS_SCRIPT)
        return
    if version == 98:
        db._run_sql_step(conn, version, RESEARCH_CHAT_SCRIPT)
        return
    if version == 90:
        # Both histories start at 90. The released dev step remains the
        # default. Targets 93..97 explicitly select the checkpoint line.
        scripts = CHECKPOINT_SCRIPTS if 93 <= target <= 97 else DEV_SCRIPTS
        db._run_sql_step(conn, version, scripts[0])
        return
    if target < CHACHANOTES_MERGED_VERSION:
        if history == "dev" and target > 92:
            raise SchemaError(
                "Requested historical target belongs to the other history"
            )
        scripts = DEV_SCRIPTS if history == "dev" else CHECKPOINT_SCRIPTS
        db._run_sql_step(conn, version, scripts[version - 90])
        return

    with db.transaction() as cursor:
        for path in chachanotes_merge_scripts(version, history):
            db._execute_migration_statements(
                cursor, path.read_text(encoding="utf-8"), path.name
            )
        installed_history(conn, CHACHANOTES_MERGED_VERSION)
        changed = cursor.execute(
            "UPDATE db_schema_version SET version=? WHERE schema_name=? AND version=?",
            (CHACHANOTES_MERGED_VERSION, db._SCHEMA_NAME, version),
        )
        if changed.rowcount != 1:
            raise SchemaError("ChaChaNotes history changed during migration")
