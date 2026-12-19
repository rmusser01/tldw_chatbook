"""Native Prompt snapshots and writes used by the enrolled artifact replica."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Utils.prompt_sync_record import canonical_keywords, validate_record

from .keyword_store import KeywordStore
from .sql_identifier_core import split_migration_statements

if TYPE_CHECKING:
    from .Prompts_DB import PromptsDatabase

FIELDS = (
    "name",
    "author",
    "details",
    "system_prompt",
    "user_prompt",
    "artifact_type",
    "prompt_format",
    "prompt_schema_version",
    "prompt_definition",
)
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def migrate_artifact_sync(db: PromptsDatabase, conn: sqlite3.Connection) -> None:
    """Upgrade an installed v6 library while holding its writer lock."""
    sql = (
        Path(__file__).with_name("migrations") / "prompts_v6_to_v7_artifact_sync.sql"
    ).read_text(encoding="utf-8")
    with db.transaction(immediate=True):
        if conn.execute("SELECT version FROM schema_version").fetchone()[0] == 6:
            for statement in split_migration_statements(sql, error_type=ValueError):
                conn.execute(statement)


def encode(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def native_row(conn: sqlite3.Connection, uid: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM Prompts WHERE uuid=?", (uid,)).fetchone()


def valid_stored_keywords(words: object) -> bool:
    """Native Trash and Undo preserve exact dictionary spellings in sorted receipts."""
    return (
        isinstance(words, list)
        and all(
            isinstance(word, str)
            and word
            and word == " ".join(word.split())
            and "\0" not in word
            for word in words
        )
        and words == sorted(words)
        and len({word.translate(_ASCII_LOWER) for word in words}) == len(words)
    )


def keyword_spellings_available(conn: sqlite3.Connection, words: list[str]) -> bool:
    """SQLite NOCASE may resolve a requested spelling to a different shared keyword."""
    for word in words:
        existing = conn.execute(
            "SELECT keyword FROM PromptKeywordsTable WHERE keyword=?", (word,)
        ).fetchone()
        if existing and existing[0] != word:
            return False
    return True


def replace_stored_keywords(
    db: PromptsDatabase, prompt_id: int, words: list[str]
) -> None:
    """Apply captured display strings using the native dictionary, links, events and FTS."""
    exact_keywords = KeywordStore(
        db,
        replace(db._keywords.spec, normalize_keyword=str, canonicalize_keywords=list),
    )
    exact_keywords.update_keywords_for_entity(prompt_id, words)


def _record(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
    if row["deleted"] not in (0, 1):
        raise ValueError("Unsupported native prompt lifecycle")
    if row["deleted"]:
        tombstone = conn.execute(
            "SELECT payload FROM sync_log WHERE entity='Prompts' AND entity_uuid=? "
            "AND operation='delete' AND version=? ORDER BY change_id DESC LIMIT 1",
            (row["uuid"], row["version"]),
        ).fetchone()
        payload = json.loads(tombstone[0]) if tombstone and tombstone[0] else None
        if (
            not isinstance(payload, dict)
            or payload.get("keywords_captured") is not True
            or not isinstance(payload.get("keywords"), list)
        ):
            raise ValueError("Prompt trash has no verified keyword receipt")
        words = payload["keywords"]
    else:
        words = [
            r[0]
            for r in conn.execute(
                "SELECT k.keyword FROM PromptKeywordLinks l JOIN PromptKeywordsTable k ON k.id=l.keyword_id "
                "WHERE l.prompt_id=? AND k.deleted=0",
                (row["id"],),
            )
        ]
    return validate_record(
        dict(
            v=1,
            **{key: row[key] for key in FIELDS},
            keywords=canonical_keywords(words),
            deleted=bool(row["deleted"]),
        )
    )


def portable_source(conn: sqlite3.Connection, row: sqlite3.Row) -> dict | None:
    """Read the current portable fields, including keywords outside the prompt row."""
    try:
        return _record(conn, row)
    except (TypeError, ValueError, RecursionError):
        # An unsupported native artifact remains editable and is never put on the wire.
        return None


def capture_source(
    conn: sqlite3.Connection, row: sqlite3.Row | None
) -> sqlite3.Row | None:
    """Freeze the committed edit. An ineligible edit has a witness and no portable body."""
    if row is None or row["artifact_type"] not in ("prompt", "recipe"):
        return None
    record = portable_source(conn, row)
    encoded = encode(record) if record is not None else None
    uid, native_id, version = row["uuid"], row["id"], row["version"]
    source = conn.execute(
        "SELECT * FROM prompt_sync_sources WHERE prompt_uuid=?", (uid,)
    ).fetchone()
    if source is None or (
        source["native_id"],
        source["native_version"],
        source["record_json"],
    ) != (native_id, version, encoded):
        conn.execute(
            "INSERT INTO prompt_sync_sources VALUES(?,?,?,?,?) ON CONFLICT(prompt_uuid) DO UPDATE SET "
            "source_id=excluded.source_id,native_id=excluded.native_id,native_version=excluded.native_version,record_json=excluded.record_json",
            (uid, str(uuid4()), native_id, version, encoded),
        )
        source = conn.execute(
            "SELECT * FROM prompt_sync_sources WHERE prompt_uuid=?", (uid,)
        ).fetchone()
    return source


def capture_native_changes(conn: sqlite3.Connection, changed: set[str]) -> None:
    """Capture each affected artifact once, after every sanctioned link edit is visible."""
    if changed and conn.execute("SELECT 1 FROM prompt_sync_home").fetchone():
        for uid in changed:
            capture_source(conn, native_row(conn, uid))


def materialization_issue(
    conn: sqlite3.Connection, uid: str, row: sqlite3.Row | None, record: dict
) -> str | None:
    """Check every uniqueness boundary before touching either native object."""
    if row and row["artifact_type"] not in ("prompt", "recipe"):
        return "unsupported_local_kind"
    if conn.execute(
        "SELECT 1 FROM Prompts WHERE name=? AND uuid<>?", (record["name"], uid)
    ).fetchone():
        return "name_collision"
    words = record["keywords"]
    if not valid_stored_keywords(sorted(words)) or not keyword_spellings_available(
        conn, words
    ):
        return "keyword_spelling"
    return None


def install_record(
    db: PromptsDatabase,
    conn: sqlite3.Connection,
    uid: str,
    row: sqlite3.Row | None,
    record: dict,
) -> None:
    """Write exactly one native identity, its history, search index and recoverable Trash."""
    if row is not None and not row["deleted"] and record["deleted"]:
        try:
            only_trash = _record(conn, row) == {**record, "deleted": False}
        except (TypeError, ValueError, RecursionError):
            only_trash = False
        if only_trash:
            db._delete_prompt_in_transaction(
                conn, row=row, expected_version=row["version"]
            )
            return
    values = {
        **record,
        "uuid": uid,
        "modified": db._get_current_utc_timestamp_str(),
        "client": db.client_id,
    }
    if row is None:
        cursor = conn.execute(
            "INSERT INTO Prompts(name,author,details,system_prompt,user_prompt,artifact_type,prompt_format,"
            "prompt_schema_version,prompt_definition,uuid,last_modified,client_id) "
            "VALUES(:name,:author,:details,:system_prompt,:user_prompt,:artifact_type,:prompt_format,"
            ":prompt_schema_version,:prompt_definition,:uuid,:modified,:client)",
            values,
        )
        prompt_id = cursor.lastrowid
    else:
        prompt_id = row["id"]
        if not row["deleted"]:
            db._delete_fts_prompt(conn, prompt_id)
        updated = conn.execute(
            "UPDATE Prompts SET name=:name,author=:author,details=:details,system_prompt=:system_prompt,"
            "user_prompt=:user_prompt,artifact_type=:artifact_type,prompt_format=:prompt_format,"
            "prompt_schema_version=:prompt_schema_version,prompt_definition=:prompt_definition,"
            "deleted=0,version=version+1,last_modified=:modified,client_id=:client WHERE id=:id AND version=:version",
            {**values, "id": prompt_id, "version": row["version"]},
        )
        if updated.rowcount != 1:
            raise ValueError("The native prompt changed before applying its revision")
    active = native_row(conn, uid)
    payload = dict(active)
    event = db._log_sync_event(
        conn,
        "Prompts",
        uid,
        "create" if row is None else "update",
        active["version"],
        payload,
    )
    replace_stored_keywords(db, prompt_id, record["keywords"])
    db._finalize_prompt_sync_snapshot(conn, event, prompt_id, payload)
    db._update_fts_prompt(
        conn,
        prompt_id,
        *(
            record[key]
            for key in ("name", "author", "details", "system_prompt", "user_prompt")
        ),
    )
    if record["deleted"]:
        db._delete_prompt_in_transaction(
            conn, row=active, expected_version=active["version"]
        )
