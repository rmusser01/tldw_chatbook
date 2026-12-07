"""Lazy-loaded tool override persistence helpers for ChatPersistenceService."""

from __future__ import annotations

from typing import Any

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
)
from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.console_tool_overrides import (
    copy_tool_overrides_for_fork,
    read_tool_overrides,
    reset_tool_overrides_row,
    save_tool_overrides,
)


def get_conversation_tool_overrides(
    db: Any, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Read conversation-local tool overrides through the owned DB transaction."""
    with operation_owned_connection(db), db.transaction() as cursor:
        return read_tool_overrides(cursor, conversation_id)


def save_conversation_tool_overrides(
    db: Any,
    *,
    conversation_id: str,
    expected_revision: int,
    value: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """CAS-save conversation tool overrides in an immediate transaction."""
    with operation_owned_connection(db), db.transaction(immediate=True) as cursor:
        return save_tool_overrides(
            cursor,
            conversation_id,
            expected_revision=expected_revision,
            value=value,
        )


def reset_conversation_tool_overrides(
    db: Any, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Explicit recovery reset: delete stored overrides in an immediate transaction."""
    with operation_owned_connection(db), db.transaction(immediate=True) as cursor:
        return reset_tool_overrides_row(cursor, conversation_id)


def reset_and_save_conversation_tool_overrides(
    db: Any,
    *,
    conversation_id: str,
    value: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """Atomically delete a corrupt override row and write replacement overrides."""
    with operation_owned_connection(db), db.transaction(immediate=True) as cursor:
        reset_res = reset_tool_overrides_row(cursor, conversation_id)
        if not value.disabled_tools:
            return reset_res
        return save_tool_overrides(
            cursor,
            conversation_id,
            expected_revision=0,
            value=value,
        )


def validate_tool_overrides_for_write(
    tool_overrides: ConsoleSessionToolOverrides | None,
) -> None:
    """Raise ``ToolOverrideConflictError`` if staged overrides are invalid or blocking."""
    if tool_overrides is not None and (
        type(tool_overrides) is not ConsoleSessionToolOverrides
        or tool_overrides.blocks_send
    ):
        raise ToolOverrideConflictError("tool_override_invalid_argument")


def save_initial_tool_overrides(
    cursor: Any,
    conversation_id: str,
    tool_overrides: ConsoleSessionToolOverrides | None,
) -> None:
    """Persist initial non-empty tool overrides during first commit or promotion."""
    if tool_overrides is not None and tool_overrides.disabled_tools:
        save_tool_overrides(
            cursor,
            conversation_id,
            expected_revision=0,
            value=tool_overrides,
        )


def apply_fork_tool_overrides(
    cursor: Any, snapshot: Any, target_id: str
) -> None:
    """Copy or initialize tool overrides inside a durable Console fork transaction."""
    fork_tool_overrides = snapshot.configuration.tool_overrides
    if fork_tool_overrides.blocks_send:
        raise ToolOverrideConflictError("cannot_fork_corrupt_tool_overrides")
    if snapshot.source_conversation_id is not None:
        source_overrides = read_tool_overrides(cursor, snapshot.source_conversation_id)
        if source_overrides.blocks_send:
            raise ToolOverrideConflictError("cannot_fork_corrupt_tool_overrides")
        if source_overrides.disabled_tools != fork_tool_overrides.disabled_tools:
            raise ValueError("Console fork source changed.")
        copy_tool_overrides_for_fork(cursor, snapshot.source_conversation_id, target_id)
    elif fork_tool_overrides.disabled_tools:
        save_tool_overrides(
            cursor,
            target_id,
            expected_revision=0,
            value=fork_tool_overrides,
        )


def verify_fork_tool_overrides(
    cursor: Any, snapshot: Any, target_id: str
) -> None:
    """Verify a forked target conversation's stored tool overrides match ``snapshot``."""
    existing_overrides = read_tool_overrides(cursor, target_id)
    if (
        existing_overrides.blocks_send
        or existing_overrides.disabled_tools
        != snapshot.configuration.tool_overrides.disabled_tools
    ):
        raise RuntimeError("Console fork target identity collision.")
