"""Capture authenticated native Chat changes before their product transaction commits."""

from __future__ import annotations

import json
import sqlite3

from tldw_chatbook.DB.chachanotes_chat_capture import (
    install_chat_capture as install_chat_capture,
    physical_identity as physical_identity,
    remember_writer as remember_writer,
)

CONVERSATION = "chat.conversation"
MESSAGE = "chat.message"
CONVERSATION_FIELDS = (
    "title",
    "root_id",
    "state",
    "rating",
    "topic_label",
    "cluster_id",
    "source",
    "external_ref",
    "assistant_kind",
    "assistant_id",
    "character_id",
    "persona_memory_mode",
    "scope_type",
    "workspace_id",
    "created_at",
)
MESSAGE_FIELDS = (
    "conversation_id",
    "parent_message_id",
    "sender",
    "content",
    "ranking",
    "timestamp",
)
class ChatSyncHold(ValueError):
    """A content-free reason a Chat record cannot be transferred yet."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def native_row(cursor: sqlite3.Cursor, domain: str, key: str) -> sqlite3.Row | None:
    query = (
        "SELECT *, CAST(created_at AS TEXT) AS wire_created_at FROM conversations WHERE id=?"
        if domain == CONVERSATION
        else "SELECT *, CAST(timestamp AS TEXT) AS wire_timestamp FROM messages WHERE id=?"
    )
    return cursor.execute(query, (key,)).fetchone()


def portable_parent_id(
    connection: sqlite3.Connection | sqlite3.Cursor, row: sqlite3.Row
) -> str | None:
    """The nearest ancestor that syncs.

    A request sent to a named agent stays on this device (ADR-137), so a reply
    below one is joined to the row above it.
    """
    from tldw_chatbook.Chat.message_metadata import is_delegated_message_json

    parent_id = row["parent_message_id"]
    seen = {row["id"]}
    while parent_id is not None and parent_id not in seen:
        seen.add(parent_id)
        parent = connection.execute(
            "SELECT parent_message_id, metadata_json FROM messages "
            "WHERE id=? AND conversation_id=?",
            (parent_id, row["conversation_id"]),
        ).fetchone()
        if parent is None or not is_delegated_message_json(parent["metadata_json"]):
            return parent_id
        parent_id = parent["parent_message_id"]
    return None


def sender_role(sender: str) -> str:
    normalized = sender.lower()
    return normalized if normalized in {"user", "system", "tool"} else "assistant"


def _root_fork(cursor: sqlite3.Cursor, row: sqlite3.Row) -> bool:
    """Check ordinary Console provenance without dropping any authored sidecar."""
    if row["metadata_json"] is None:
        return False
    from tldw_chatbook.Chat.message_metadata import MessageMetadata

    try:
        obj = json.loads(row["metadata_json"])
    except (TypeError, ValueError):
        raise ChatSyncHold("chat_message_sidecar_unsupported") from None
    if not isinstance(obj, dict):
        raise ChatSyncHold("chat_message_sidecar_unsupported")
    if obj.get("canvas_cards"):
        raise ChatSyncHold("chat_canvas_dependency")
    defaults = json.loads(MessageMetadata().to_json())
    # The provider/model identify this device's run and the receipt drives the
    # local unread mark. Terminal text and explicit graph edges are portable.
    for field in ("engine", "model", "provider", "terminal_receipt_id"):
        if field in obj and not isinstance(obj.pop(field), str):
            raise ChatSyncHold("chat_message_sidecar_unsupported")
    # Every durable Console turn records its prompt-mixin attempt, including
    # a plain send with zero selections. Only that verified empty marker is
    # local provenance. Selected mixins and replacements remain under review.
    if obj.get("mixin_attempt_id"):
        attempt = obj["mixin_attempt_id"]
        schema = obj.get("mixin_snapshot_schema_version")
        if (
            not isinstance(attempt, str)
            or type(schema) is not int
            or schema != 1
            or not cursor.execute(
                """SELECT 1 FROM console_prompt_mixin_attempts a
                   WHERE a.conversation_id=? AND a.assistant_message_id=? AND a.attempt_id=?
                     AND a.schema_version=1 AND a.expected_item_count=0
                     AND a.replaces_attempt_id IS NULL AND a.retry_of_attempt_id IS NULL
                     AND NOT EXISTS (SELECT 1 FROM console_prompt_mixin_attempt_items i
                       WHERE i.conversation_id=a.conversation_id AND i.attempt_id=a.attempt_id)""",
                (row["conversation_id"], row["id"], attempt),
            ).fetchone()
        ):
            raise ChatSyncHold("chat_message_sidecar_unsupported")
        del obj["mixin_attempt_id"], obj["mixin_snapshot_schema_version"]
    fork = obj.pop("root_fork", False)
    if type(fork) is not bool or (fork and row["parent_message_id"] is not None):
        raise ChatSyncHold("chat_unsupported_root_fork")
    if any(
        field not in defaults
        or type(value) is not type(defaults[field])
        or value != defaults[field]
        for field, value in obj.items()
    ):
        raise ChatSyncHold("chat_message_sidecar_unsupported")
    return fork


def snapshot(
    cursor: sqlite3.Cursor,
    domain: str,
    row: sqlite3.Row,
    *,
    include_attachments: bool = False,
    contents: list[bytes] | None = None,
) -> dict:
    """Return v1 portable bytes or a reason the native authored data needs a newer owner."""
    if domain == CONVERSATION:
        if row["scope_type"] != "global" or row["workspace_id"] is not None:
            raise ChatSyncHold("chat_workspace_dependency")
        generic = (row["assistant_kind"], row["assistant_id"]) == ("generic", "console")
        if (
            not generic and (row["assistant_kind"], row["assistant_id"]) != (None, None)
        ) or any(
            row[k] is not None
            for k in ("character_id", "persona_memory_mode", "assistant_authority_id")
        ):
            raise ChatSyncHold("chat_assistant_dependency")
        if (
            row["root_id"] != row["id"]
            or row["forked_from_message_id"]
            or row["parent_conversation_id"]
        ):
            raise ChatSyncHold("chat_conversation_branch_unsupported")
        if (
            row["runtime_backend"] != "local"
            or row["discovery_owner"] != "general_chat"
            or row["discovery_entity_id"]
        ):
            raise ChatSyncHold("chat_conversation_source_unsupported")
        if (
            any(
                row[k] is not None
                for k in (
                    "system_prompt",
                    "metadata",
                    "context_summary",
                    "summary_boundary_message_id",
                    "topic_label_source",
                    "topic_last_tagged_at",
                    "topic_last_tagged_message_id",
                )
            )
            or row["archived"]
            or row["thinking_history_policy"] not in (None, "auto")
        ):
            raise ChatSyncHold("chat_conversation_fields_unsupported")
        if cursor.execute(
            "SELECT 1 FROM canvas_documents WHERE conversation_id=? AND deleted=0 LIMIT 1",
            (row["id"],),
        ).fetchone():
            raise ChatSyncHold("chat_canvas_dependency")
        payload = {
            k: row["wire_created_at"] if k == "created_at" else row[k]
            for k in CONVERSATION_FIELDS
        }
        if generic:
            payload.update(assistant_kind=None, assistant_id=None)
        return payload

    from .chat_attachments import native_files

    files, data = native_files(cursor, row, enabled=include_attachments)
    if cursor.execute(
        "SELECT 1 FROM canvas_revisions WHERE origin_message_id=? LIMIT 1", (row["id"],)
    ).fetchone():
        raise ChatSyncHold("chat_canvas_dependency")
    if row["provider_continuation_json"] is not None:
        raise ChatSyncHold("chat_continuation_unsupported")
    if row["assistant_generation_state"] not in (None, "complete"):
        raise ChatSyncHold("chat_unsettled_message")
    if row["role"] != sender_role(row["sender"]) or (not row["content"] and not files):
        raise ChatSyncHold("chat_speaker_or_content_unsupported")
    if (
        row["variant_of"]
        or row["variant_number"] != 1
        or row["total_variants"] != 1
        or not row["is_selected_variant"]
    ):
        raise ChatSyncHold("chat_variant_unsupported")
    if (
        any(row[k] is not None for k in ("feedback", "thinking_blocks_json"))
        or cursor.execute(
            "SELECT 1 FROM message_generation_metadata WHERE message_id=? LIMIT 1",
            (row["id"],),
        ).fetchone()
    ):
        raise ChatSyncHold("chat_message_sidecar_unsupported")
    if cursor.execute(
        "SELECT 1 FROM rag_message_trace_owners WHERE message_id=? AND state='active' LIMIT 1",
        (row["id"],),
    ).fetchone():
        raise ChatSyncHold("chat_citation_dependency")
    if (
        not _root_fork(cursor, row)
        and row["parent_message_id"] is None
        and cursor.execute(
            """SELECT 1 FROM messages WHERE conversation_id=? AND id<>? AND parent_message_id IS NULL
           AND deleted=0 AND COALESCE(CASE WHEN json_valid(metadata_json) THEN
               json_extract(metadata_json,'$.root_fork') END,0)<>1 LIMIT 1""",
            (row["conversation_id"], row["id"]),
        ).fetchone()
    ):
        raise ChatSyncHold("chat_legacy_parent_review")
    payload = {
        k: row["wire_timestamp"] if k == "timestamp" else row[k] for k in MESSAGE_FIELDS
    }
    payload["parent_message_id"] = portable_parent_id(cursor, row)
    if files:
        payload["attachments"] = files
        payload["content"] = payload["content"] or ""
        if contents is not None:
            contents.extend(data)
    return payload


def fill_intent(
    cursor: sqlite3.Cursor, intent_id: int, *, include_attachments: bool
) -> None:
    """Freeze this version before another native writer can change its bytes."""
    item = cursor.execute(
        "SELECT * FROM chat_sync_intents WHERE intent_id=?", (intent_id,)
    ).fetchone()
    row = native_row(cursor, item["domain"], item["object_id"])
    try:
        if item["operation"] == "removed" or row is None:
            raise ChatSyncHold("chat_native_removed")
        contents: list[bytes] = []
        payload = snapshot(
            cursor,
            item["domain"],
            row,
            include_attachments=include_attachments,
            contents=contents,
        )
        if item["domain"] == MESSAGE and item["operation"] == "append":
            # Dispatch can write several intermediate states before the assistant
            # settles. None was publishable and the final version owns the append.
            cursor.execute(
                """DELETE FROM chat_sync_intents WHERE domain=? AND object_id=? AND intent_id<?
                   AND hold_code='chat_unsettled_message' AND request_json IS NULL""",
                (MESSAGE, item["object_id"], intent_id),
            )
        if contents and item["operation"] == "append":
            # The primary row and each extra slot fire triggers within the same
            # native append. Only the fully assembled version may leave the owner.
            cursor.execute(
                """DELETE FROM chat_sync_intents WHERE domain=? AND object_id=? AND local_version=?
                   AND intent_id<? AND operation='append' AND request_json IS NULL
                   AND (hold_code IS NULL OR hold_code IN (
                       'chat_attachment_dependency','chat_attachment_manifest_invalid','chat_attachment_limit'))""",
                (MESSAGE, item["object_id"], item["local_version"], intent_id),
            )
            cursor.executemany(
                "INSERT INTO chat_sync_intent_attachments(intent_id,position,data) VALUES(?,?,?)",
                ((intent_id, position, data) for position, data in enumerate(contents)),
            )
        if item["operation"] == "tombstone":
            payload = {"id": row["id"], "deleted": True}
            if item["domain"] == MESSAGE:
                payload["conversation_id"] = row["conversation_id"]
        cursor.execute(
            """UPDATE chat_sync_intents SET payload_json=?,hold_code=NULL,conversation_id=?,parent_message_id=?
               WHERE intent_id=?""",
            (
                json.dumps(payload, ensure_ascii=False),
                payload.get("conversation_id"),
                payload.get("parent_message_id"),
                intent_id,
            ),
        )
    except ChatSyncHold as exc:
        cursor.execute(
            "UPDATE chat_sync_intents SET hold_code=? WHERE intent_id=?",
            (exc.code, intent_id),
        )
