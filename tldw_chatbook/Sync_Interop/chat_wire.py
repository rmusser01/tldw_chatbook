"""Validate personal Chat changes and their accepted object lineage."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from tldw_chatbook.Sync_Interop.chat_capture import (
    CONVERSATION,
    CONVERSATION_FIELDS,
    MESSAGE,
    MESSAGE_FIELDS,
    ChatSyncHold,
)
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.tldw_api import SyncV2Envelope


def receipt_fingerprint(env: SyncV2Envelope) -> str:
    return canonical_payload_hash(
        {
            k: getattr(env, k)
            for k in (
                "device_id",
                "client_envelope_id",
                "client_sequence",
                "stable_key",
                "domain",
                "object_id",
                "operation",
                "parent_id",
                "server_cursor",
                "object_revision",
                "payload_hash",
                "base_server_cursor",
                "base_object_revision",
                "base_object_hash",
                "routing_metadata",
                "dependencies",
            )
        }
    )


def is_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _timestamp(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate_origin(env: SyncV2Envelope, server_owner: str) -> None:
    """Only the authenticated home can supply server-origin metadata."""
    routing = env.routing_metadata
    if env.device_id == "server-origin":
        if (
            routing.get("origin") != "server"
            or routing.get("server_device_id") != env.device_id
            or routing.get("server_owner_user_id") != server_owner
        ):
            raise ChatSyncHold("chat_invalid_origin")
    elif (
        routing.get("origin") == "server"
        or "server_device_id" in routing
        or "server_owner_user_id" in routing
        or routing.get("source") == "chat-first-link"
    ):
        raise ChatSyncHold("chat_invalid_origin")


def validate_envelope(env: SyncV2Envelope, dataset_id: str, server_owner: str) -> None:
    if (
        env.dataset_id != dataset_id
        or env.domain not in (CONVERSATION, MESSAGE)
        or not is_identifier(env.object_id)
        or env.entity_id != env.object_id
        or not is_identifier(env.client_envelope_id)
        or not is_identifier(env.device_id)
        or not env.object_revision
        or not env.server_cursor
    ):
        raise ChatSyncHold("chat_invalid_scope_or_head")
    if env.apply_status != "applied":
        raise ChatSyncHold("chat_home_apply_unconfirmed")
    validate_origin(env, server_owner)
    binary_append = (
        env.domain == MESSAGE
        and env.operation == "append"
        and env.schema_version == env.adapter_version == 2
    )
    if (
        not (binary_append or env.schema_version == env.adapter_version == 1)
        or env.encryption_policy != "server_trusted_v1"
        or env.encryption_metadata.get("policy", env.encryption_policy)
        != env.encryption_policy
        or env.payload_ciphertext is not None
        or env.dependencies
        or env.payload_clear != env.payload
    ):
        raise ChatSyncHold("chat_unsupported_envelope")
    if env.payload_hash != canonical_payload_hash(env.payload):
        raise ChatSyncHold("chat_hash_mismatch")
    p = env.payload
    if env.deleted != (env.operation == "tombstone"):
        raise ChatSyncHold("chat_invalid_operation")
    if env.deleted:
        if (
            set(p) - {"id", "deleted", "client_id", "owner_user_id", "conversation_id"}
            or p.get("id", env.object_id) != env.object_id
            or p.get("deleted", True) is not True
            or ("owner_user_id" in p and p["owner_user_id"] != server_owner)
        ):
            raise ChatSyncHold("chat_invalid_tombstone")
    elif env.domain == CONVERSATION:
        if env.operation != "upsert" or set(p) - {
            *CONVERSATION_FIELDS,
            "client_id",
        }:
            raise ChatSyncHold("chat_conversation_fields_unsupported")
        if (
            p.get("scope_type", "global") != "global"
            or p.get("workspace_id") is not None
        ):
            raise ChatSyncHold("chat_workspace_dependency")
        if any(
            p.get(k) is not None
            for k in (
                "assistant_kind",
                "assistant_id",
                "character_id",
                "persona_memory_mode",
            )
        ):
            raise ChatSyncHold("chat_assistant_dependency")
        if p.get("root_id", env.object_id) not in (None, env.object_id):
            raise ChatSyncHold("chat_conversation_branch_unsupported")
        if p.get("rating") is not None and (
            type(p["rating"]) is not int or not 1 <= p["rating"] <= 5
        ):
            raise ChatSyncHold("chat_invalid_rating")
        if any(
            p.get(k) is not None and not isinstance(p[k], str)
            for k in (
                "title",
                "state",
                "topic_label",
                "source",
                "cluster_id",
                "external_ref",
            )
        ):
            raise ChatSyncHold("chat_invalid_conversation")
        if p.get("state") not in (
            None,
            "in-progress",
            "resolved",
            "backlog",
            "non-viable",
            "active",
            "open",
            "closed",
            "archived",
        ):
            raise ChatSyncHold("chat_invalid_conversation_state")
        if p.get("created_at") is not None and not _timestamp(p["created_at"]):
            raise ChatSyncHold("chat_invalid_timestamp")
    else:
        fields = {*MESSAGE_FIELDS, "client_id"}
        if binary_append:
            from .chat_attachments import validate_manifest

            validate_manifest(p.get("attachments"), dataset_id, env.object_id)
            fields.add("attachments")
        if (
            env.operation != "append"
            or set(p) - fields
            or not is_identifier(p.get("sender"))
            or not isinstance(p.get("content"), str)
            or not (p["content"] or binary_append)
        ):
            raise ChatSyncHold("chat_message_fields_unsupported")
        if p.get("timestamp") is not None and not _timestamp(p["timestamp"]):
            raise ChatSyncHold("chat_invalid_timestamp")
        if p.get("ranking") is not None and type(p["ranking"]) is not int:
            raise ChatSyncHold("chat_invalid_ranking")
        if p.get("parent_message_id") is not None and not is_identifier(
            p["parent_message_id"]
        ):
            raise ChatSyncHold("chat_invalid_parent")
    if env.domain == MESSAGE:
        if (
            not is_identifier(p.get("conversation_id"))
            or env.parent_id != p["conversation_id"]
        ):
            raise ChatSyncHold("chat_invalid_parent")
    elif env.parent_id is not None or "conversation_id" in p:
        raise ChatSyncHold("chat_invalid_parent")


def require_predecessor(env: SyncV2Envelope, head: sqlite3.Row | None) -> None:
    base = (env.base_server_cursor, env.base_object_revision, env.base_object_hash)
    if head is None:
        bootstrap = env.routing_metadata.get("source") == "chat-first-link"
        if bootstrap and (env.device_id != "server-origin" or env.deleted):
            raise ChatSyncHold("chat_invalid_bootstrap")
        if base == (None, None, None) and (env.object_revision == 1 or bootstrap):
            return
    elif (
        base == (head["server_cursor"], head["object_revision"], head["object_hash"])
        and env.object_revision == head["object_revision"] + 1
        and env.server_cursor > head["server_cursor"]
    ):
        return
    raise ChatSyncHold("chat_head_mismatch")
