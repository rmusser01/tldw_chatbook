"""Recent native schema steps; owners retain their existing transaction methods."""

from __future__ import annotations

from pathlib import Path


def _migrate_from_v84_to_v85(self, conn, migration_path: Path) -> None:
    """Add local archive chronology while retaining shared sync events."""
    from tldw_chatbook.DB import ChaChaNotes_DB as host

    self._require_migration_entry_version(conn, 84, "V84→V85")
    try:
        with self.transaction(immediate=True) as cursor:
            self._execute_migration_statements(
                cursor, migration_path.read_text(encoding="utf-8"), "V84→V85"
            )
            updated = cursor.execute(
                "UPDATE db_schema_version SET version = 85 WHERE schema_name = ? AND version = 84",
                (self._SCHEMA_NAME,),
            )
            if updated.rowcount != 1:
                raise host.SchemaError(
                    "Archive chronology migration version update failed"
                )
        if self._get_db_version(conn) != 85:
            raise host.SchemaError("Archive chronology migration version check failed")
    except (
        OSError,
        host.sqlite3.Error,
        host.CharactersRAGDBError,
        host.SchemaError,
    ) as exc:
        raise host.SchemaError(
            f"Migration from V84 to V85 failed for '{self._SCHEMA_NAME}': {type(exc).__name__}"
        ) from exc


def _migrate_from_v81_to_v82(self, conn, path: Path) -> None:
    """Permit immutable sibling ties while preserving one root per Canvas."""
    from tldw_chatbook.DB import ChaChaNotes_DB as host

    self._require_migration_entry_version(conn, 81, "V81→V82")
    try:
        with self.transaction() as cursor:
            predecessor = cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_canvas_revisions_canvas_sequence'"
            ).fetchone()
            if (
                predecessor is None
                or predecessor[0]
                != "CREATE UNIQUE INDEX idx_canvas_revisions_canvas_sequence\n  ON canvas_revisions(canvas_id, sequence)"
            ):
                raise host.SchemaError(
                    "incompatible Canvas sequence predecessor schema"
                )
            self._execute_migration_statements(
                cursor, path.read_text(encoding="utf-8"), "V81→V82"
            )
            updated = cursor.execute(
                "UPDATE db_schema_version SET version = 82 WHERE schema_name = ? AND version = 81",
                (self._SCHEMA_NAME,),
            )
            if updated.rowcount != 1:
                raise host.SchemaError("V81→V82 version update failed")
        if self._get_db_version(conn) != 82:
            raise host.SchemaError("V81→V82 version check failed")
    except (
        OSError,
        host.sqlite3.Error,
        host.CharactersRAGDBError,
        host.SchemaError,
    ) as exc:
        raise host.SchemaError(
            f"Migration V81→V82 failed: {type(exc).__name__}"
        ) from exc
