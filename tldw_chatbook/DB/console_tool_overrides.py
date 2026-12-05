"""Local-only conversation tool override persistence; writes borrow caller's cursor."""

from __future__ import annotations

import sqlite3

from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
    decode_tool_overrides,
    encode_tool_overrides,
)


def _require_transaction(cursor: sqlite3.Cursor) -> None:
    if not cursor.connection.in_transaction:
        raise RuntimeError("tool_overrides_parent_transaction_required")


def read_tool_overrides(
    cursor: sqlite3.Cursor, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Read stored overrides without turning unknown or corrupt rows into an empty set."""
    row = cursor.execute(
        "SELECT schema_version, revision, overrides_json "
        "FROM console_tool_override_preferences WHERE conversation_id=?",
        (conversation_id,),
    ).fetchone()
    if row is None:
        return decode_tool_overrides(None, revision=0)
    schema_version, revision, raw_json = row[0], row[1], row[2]
    if schema_version != 1 or type(revision) is not int or revision < 0:
        return ConsoleSessionToolOverrides(
            revision=revision if isinstance(revision, int) and revision >= 0 else 0,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail=(
                f"Unsupported tool override row metadata (schema_version={schema_version!r})."
            ),
        )
    return decode_tool_overrides(raw_json, revision=revision)


def save_tool_overrides(
    cursor: sqlite3.Cursor,
    conversation_id: str,
    *,
    expected_revision: int,
    value: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """CAS-write one conversation's tool overrides inside caller's transaction."""
    _require_transaction(cursor)
    if (
        type(expected_revision) is not int
        or expected_revision < 0
        or type(value) is not ConsoleSessionToolOverrides
        or value.blocks_send
    ):
        raise ToolOverrideConflictError("tool_override_invalid_argument")
    current = read_tool_overrides(cursor, conversation_id)
    if current.blocks_send or current.revision != expected_revision:
        raise ToolOverrideConflictError("tool_override_revision_conflict")
    next_revision = expected_revision + 1
    if not value.disabled_tools:
        if current.read_status is ToolOverrideReadStatus.ABSENT:
            return ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=expected_revision,
                read_status=ToolOverrideReadStatus.ABSENT,
            )
        result = cursor.execute(
            "DELETE FROM console_tool_override_preferences "
            "WHERE conversation_id=? AND revision=? AND schema_version=1",
            (conversation_id, expected_revision),
        )
        if result.rowcount != 1:
            raise ToolOverrideConflictError("tool_override_revision_conflict")
        return ConsoleSessionToolOverrides(
            disabled_tools=frozenset(),
            revision=next_revision,
            read_status=ToolOverrideReadStatus.ABSENT,
        )
    saved = ConsoleSessionToolOverrides(
        disabled_tools=value.disabled_tools,
        revision=next_revision,
        read_status=ToolOverrideReadStatus.VALID,
    )
    raw = encode_tool_overrides(saved)
    if current.read_status is ToolOverrideReadStatus.ABSENT:
        cursor.execute(
            "INSERT INTO console_tool_override_preferences"
            "(conversation_id, schema_version, revision, overrides_json) VALUES (?, ?, ?, ?)",
            (conversation_id, 1, saved.revision, raw),
        )
    else:
        result = cursor.execute(
            "UPDATE console_tool_override_preferences "
            "SET revision=?, overrides_json=? "
            "WHERE conversation_id=? AND revision=? AND schema_version=1",
            (saved.revision, raw, conversation_id, expected_revision),
        )
        if result.rowcount != 1:
            raise ToolOverrideConflictError("tool_override_revision_conflict")
    return saved


def reset_tool_overrides_row(
    cursor: sqlite3.Cursor, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Explicit recovery action: delete any valid or corrupt override row."""
    _require_transaction(cursor)
    cursor.execute(
        "DELETE FROM console_tool_override_preferences WHERE conversation_id=?",
        (conversation_id,),
    )
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(),
        revision=0,
        read_status=ToolOverrideReadStatus.ABSENT,
    )


def copy_tool_overrides_for_fork(
    cursor: sqlite3.Cursor, source_conversation_id: str, target_conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Copy valid overrides onto a forked conversation; refuse if source is CORRUPT."""
    _require_transaction(cursor)
    source = read_tool_overrides(cursor, source_conversation_id)
    if source.blocks_send:
        raise ToolOverrideConflictError("cannot_fork_corrupt_tool_overrides")
    if not source.disabled_tools:
        return ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.ABSENT)
    return save_tool_overrides(
        cursor,
        target_conversation_id,
        expected_revision=0,
        value=source,
    )
