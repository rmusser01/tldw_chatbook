"""Conversation fields shared by Chatbook export and same-identity restore."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..Chat.reasoning_prefill_persistence import (
    load_prefill_exchange_document,
    prefill_exchange_metadata,
    validate_persisted_prefill_exchange,
)
from ..Provider_Contract.thinking_blocks import normalize_thinking_history_policy


def read_conversation(path: Path) -> dict[str, Any]:
    """Decode a checked bundle member and validate its pin before any write."""
    with path.open("r", encoding="utf-8") as source:
        document = load_prefill_exchange_document(source.read())
    validate_persisted_prefill_exchange(document.get("metadata"))
    return document


def conversation_header(
    conversation: Mapping[str, Any], active_leaf: object
) -> dict[str, Any]:
    """Project the same durable fields for archive creation and comparison."""
    created = conversation["created_at"]
    updated = conversation.get("last_modified", created)
    return {
        "id": str(conversation["id"]),
        "name": conversation.get(
            "title", conversation.get("conversation_name", "Untitled")
        ),
        "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
        "updated_at": updated.isoformat() if hasattr(updated, "isoformat") else updated,
        "character_id": conversation.get("character_id"),
        "metadata": prefill_exchange_metadata(conversation.get("metadata")),
        "thinking_history_policy": normalize_thinking_history_policy(
            conversation.get("thinking_history_policy")
        ),
        "active_leaf_message_id": str(active_leaf)
        if isinstance(active_leaf, (str, int))
        else None,
    }
