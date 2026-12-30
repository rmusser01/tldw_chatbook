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
