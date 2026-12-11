"""Canonical note-language metadata and its guarded schema integration."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB


def reject_legacy_schema(connection: sqlite3.Connection) -> None:
    """Refuse the divergent unreleased feature lineage before logical writes."""
    from .ChaChaNotes_DB import SchemaError

    if (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='db_schema_version'"
        ).fetchone()
        is None
    ):
        return
    version = connection.execute(
        "SELECT version FROM db_schema_version WHERE schema_name=?",
        ("rag_char_chat_schema",),
    ).fetchone()
    if (
        version is not None
        and version[0] == 81
        and any(
            row[1] == "content_language"
            for row in connection.execute("PRAGMA table_info(notes)")
        )
    ):
        raise SchemaError(
            "This database uses an unreleased structured Notes schema. "
            "Keep this database and open it with the matching feature build "
            "to export Notes before using the current release."
        )


def migrate(database: CharactersRAGDB, connection: sqlite3.Connection) -> None:
    """Append canonical language to the native current-dev schema."""
    from .ChaChaNotes_DB import SchemaError

    database._require_migration_entry_version(connection, 92, "V92→V93")
    path = (
        Path(__file__).parent
        / "migrations"
        / "chachanotes_v92_to_v93_note_content_language.sql"
    )
    with database.transaction() as cursor:
        database._execute_migration_statements(
            cursor, path.read_text(encoding="utf-8"), "V92→V93"
        )
        updated = cursor.execute(
            "UPDATE db_schema_version SET version=93 WHERE schema_name=? AND version=92",
            (database._SCHEMA_NAME,),
        )
        if updated.rowcount != 1:
            raise SchemaError("V92→V93 version update failed")


def validate(value: object) -> None:
    """Keep future mode identifiers opaque within the metadata boundary."""
    from .ChaChaNotes_DB import InputError

    if value is not None and (not isinstance(value, str) or not 1 <= len(value) <= 100):
        raise InputError(
            "content_language must be null or a string of 1 to 100 characters."
        )


def _validate_title(title: object) -> None:
    from .ChaChaNotes_DB import InputError

    if not isinstance(title, str) or not title.strip():
        raise InputError("Note title must be nonblank text.")


def validate_insert(title: object, language: object) -> None:
    """Validate metadata without rewriting title or source."""
    _validate_title(title)
    validate(language)


def validate_update(values: dict[str, Any]) -> None:
    """Validate only metadata present in the current optimistic update."""
    if "content_language" in values:
        validate(values["content_language"])
    if "title" in values:
        _validate_title(values["title"])


def get_note(
    database: CharactersRAGDB, note_id: str, include_deleted: bool
) -> dict[str, Any] | None:
    """Read the canonical row with explicit recovery visibility."""
    query = "SELECT * FROM notes WHERE id = ?"
    if not include_deleted:
        query += " AND deleted = 0"
    row = database.execute_query(query, (note_id,)).fetchone()
    return dict(row) if row else None


def add_note_with_cursor(
    database: CharactersRAGDB,
    cursor: sqlite3.Cursor,
    *,
    title: str,
    content: str,
    note_id: str | None = None,
    content_language: str | None = None,
) -> str:
    """Insert through the caller's existing transaction and backlink owner."""
    from .ChaChaNotes_DB import InputError

    validate_insert(title, content_language)
    if content is None:  # Allow empty string for content
        raise InputError("Note content cannot be None.")

    final_note_id = note_id or database._generate_uuid()
    now = database._get_current_utc_timestamp_iso()
    client_id_to_use = database.client_id  # Notes use the instance's client_id directly

    query = """
        INSERT INTO notes (id, title, content, last_modified, client_id, version, deleted, created_at, content_language)
        VALUES (?, ?, ?, ?, ?, 1, 0, ?, ?)
    """
    params = (
        final_note_id,
        title,
        content,
        now,
        client_id_to_use,
        now,
        content_language,
    )  # created_at is also now

    cursor.execute(query, params)
    database.replace_note_links(cursor, final_note_id, content)
    return final_note_id
