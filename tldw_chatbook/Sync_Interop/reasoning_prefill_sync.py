"""Encrypted, whole-pin Sync v2 projection of committed conversation intent."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Any

from tldw_chatbook.Chat.reasoning_prefill import (
    PrefillValidationError,
    PrefillValue,
    merge_prefill_metadata,
    read_prefill_metadata,
    validate_prefill_exchange,
)
from tldw_chatbook.Chat.reasoning_prefill_persistence import (
    PrefillUnavailableError,
    ReasoningPrefillRepository,
    has_configured_prefill,
    read_persisted_prefill,
    validate_persisted_prefill_exchange,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_chatbook.Sync_Interop.domain_adapters._helpers import decrypt_envelope_payload
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash

if TYPE_CHECKING:
    from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
    from tldw_chatbook.Sync_Interop.sync_state_repository import SyncStateRepository
    from tldw_chatbook.tldw_api import SyncV2Envelope

FEATURE = "chat.reasoning_prefill.v1"
RECORD_TYPE = "conversation_reasoning_prefill"


def prefill_payload(
    conversation_id: str, value: PrefillValue | None
) -> dict[str, object]:
    owned = json.loads(merge_prefill_metadata(None, value)).get("reasoning_prefill")
    return {
        "version": 1,
        "conversation_id": conversation_id,
        "reasoning_prefill": owned,
    }


def _peer_flags(capabilities: object) -> dict[str, object]:
    flags = (
        capabilities.get("compatibility_flags")
        if isinstance(capabilities, dict)
        else None
    )
    return flags if isinstance(flags, dict) else {}


def peer_supports_prefill(capabilities: object) -> bool:
    """Require the peer's explicit feature flag, without inferring generic support."""
    return _peer_flags(capabilities).get(FEATURE) is True


def unsupported_chat_reason(
    capabilities: object,
    *,
    continuation: str | None,
    thinking: str | None,
) -> str | None:
    """Check canonical private fields at both intent projection and dispatch."""
    flags = _peer_flags(capabilities)
    if continuation is not None:
        version = json.loads(continuation)["schema_version"]
        if (
            version in {2, 4}
            and flags.get(f"chat.provider_continuation.v{version}") is not True
        ):
            return "peer_continuation_unsupported"
    if thinking is not None:
        version = json.loads(thinking)["version"]
        if version == 2 and flags.get("chat.thinking.v2") is not True:
            return "peer_thinking_unsupported"
    return None


def peer_supports_chat_envelope(
    envelope: SyncV2Envelope, *, capabilities: object, dataset_key: bytes
) -> bool:
    """Recheck encrypted chat semantics without exposing versions in routing."""
    if envelope.routing_metadata.get("record_type") == RECORD_TYPE:
        return peer_supports_prefill(capabilities)
    if envelope.operation == "delete":
        return True
    try:
        payload = decrypt_envelope_payload(envelope, dataset_key=dataset_key)
        return (
            unsupported_chat_reason(
                capabilities,
                continuation=payload.get("provider_continuation_json"),
                thinking=payload.get("thinking_blocks_json"),
            )
            is None
        )
    except (ValueError, TypeError, KeyError):
        # The service persists exception messages. Never include private data.
        raise ValueError("Cannot verify encrypted chat compatibility.") from None


class ReasoningPrefillSyncAdapter:
    """Validate before mutation, then compare complete pin hashes atomically."""

    def apply(
        self,
        envelope: SyncV2Envelope,
        *,
        dataset_key: bytes,
        local_store: CharactersRAGDB,
        record_conflict: Callable[..., dict[str, Any]],
    ) -> dict[str, object]:
        def conflict(kind):
            return record_conflict(
                envelope,
                conflict_type=kind,
                message="Reasoning prefill could not be applied.",
            )

        try:
            payload = decrypt_envelope_payload(envelope, dataset_key=dataset_key)
            cid = payload.get("conversation_id")
            if (
                set(payload) != {"version", "conversation_id", "reasoning_prefill"}
                or type(payload["version"]) is not int
                or payload["version"] != 1
                or type(cid) is not str
                or not cid
                or envelope.operation != "upsert"
                or envelope.stable_key != f"{cid}:reasoning_prefill"
                or envelope.entity_id != f"{cid}:reasoning_prefill"
                or envelope.routing_metadata
                != {
                    "record_type": RECORD_TYPE,
                    "conversation_id": cid,
                    "entity_kind": "conversation",
                }
                or envelope.payload_clear
                or envelope.payload
                or canonical_payload_hash(payload) != envelope.payload_hash
            ):
                raise PrefillValidationError("Invalid reasoning prefill record.")
            raw = (
                {}
                if payload["reasoning_prefill"] is None
                else {"reasoning_prefill": payload["reasoning_prefill"]}
            )
            validate_prefill_exchange(raw)
            value = read_prefill_metadata(raw).value
        except (ValueError, TypeError, KeyError, RecursionError):
            return conflict("invalid_reasoning_prefill_payload")
        repository = ReasoningPrefillRepository(local_store)
        try:
            with local_store.transaction(immediate=True):
                current, version = repository.read(cid)
                if current.status in {"invalid", "unknown"}:
                    return conflict("reasoning_prefill_hash_mismatch")
                current_hash = canonical_payload_hash(
                    prefill_payload(cid, current.value)
                )
                unconfigured = (
                    current.status == "absent"
                    and not has_configured_prefill(
                        local_store.get_conversation_by_id(cid)["metadata"]
                    )
                )
                if current_hash == envelope.payload_hash:
                    if value is None and unconfigured:
                        # A received clear is configuration even when no pin existed.
                        # Preserve it for lossless export, independently of Sync heads.
                        repository.write(cid, None, expected_version=version)
                        return {"status": "applied"}
                    return {"status": "noop"}
                if envelope.base_version != current_hash and not (
                    unconfigured and envelope.base_version is None
                ):
                    return conflict("reasoning_prefill_hash_mismatch")
                repository.write(cid, value, expected_version=version)
        except PrefillUnavailableError:
            return conflict("reasoning_prefill_conversation_missing")
        except (ConflictError, PrefillValidationError):
            return conflict("reasoning_prefill_hash_mismatch")
        return {"status": "applied"}


def committed_prefill_intents(
    db: CharactersRAGDB, conversation_id: str
) -> list[dict[str, Any]]:
    """Return the exact retained committed current whole-conversation intent.

    v46 deliberately prunes superseded bodies. Unprojected edits coalesce;
    already-projected envelopes remain chained in the separate durable outbox.
    """
    connection = db.get_connection()
    if connection.in_transaction:
        return []
    rows = connection.execute(
        "SELECT s.version, s.payload FROM sync_log s JOIN conversations c "
        "ON c.id=s.entity_id AND c.version=s.version WHERE s.entity='conversations' "
        "AND s.entity_id=? AND s.operation IN ('create','update') AND c.deleted=0",
        (conversation_id,),
    ).fetchall()
    if len(rows) != 1:
        return []
    try:
        from tldw_chatbook.Chat.reasoning_prefill_persistence import (
            load_prefill_exchange_document,
        )

        row = rows[0]
        source = load_prefill_exchange_document(row["payload"])
        current = dict(
            connection.execute(
                "SELECT * FROM conversations WHERE id=? AND deleted=0",
                (conversation_id,),
            ).fetchone()
            or {}
        )
        if (
            not {"id", "version", "metadata", "client_id"}.issubset(source)
            or source.get("id") != conversation_id
            or type(source.get("version")) is not int
            or source["version"] != row["version"]
            or source.get("deleted")
            or any(
                (
                    datetime.fromisoformat(value)
                    if isinstance(current.get(key), datetime) and isinstance(value, str)
                    else value
                )
                != current.get(key)
                for key, value in source.items()
            )
        ):
            return []
        validate_persisted_prefill_exchange(source.get("metadata"))
        read = read_persisted_prefill(source.get("metadata"))
        payload = prefill_payload(conversation_id, read.value)
        return [
            {
                "conversation_id": conversation_id,
                "conversation_version": row["version"],
                "payload_hash": canonical_payload_hash(payload),
                "value": read.value,
                "configured": has_configured_prefill(source.get("metadata")),
            }
        ]
    except (ValueError, TypeError):
        return []


def enqueue_prefill_projection(
    repository: SyncStateRepository,
    *,
    scope: dict[str, Any],
    dataset_id: str,
    source: dict[str, Any],
    builder: SyncEnvelopeBuilder,
) -> dict[str, Any]:
    """Select a proven predecessor and enqueue its successor under one DB lock."""
    from tldw_chatbook.Sync_Interop.sync_state_repository import (
        _scope_value,
        _sync_v2_outbox_scope_key,
        _utc_now,
    )

    key = _sync_v2_outbox_scope_key(**scope)
    object_id = f"{source['conversation_id']}:reasoning_prefill"
    with repository.transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        receipts = conn.execute(
            "SELECT r.source_version,r.source_payload_hash,o.* FROM sync_v2_source_projection_receipts r "
            "JOIN sync_v2_local_outbox o ON o.source_scope_key=r.source_scope_key "
            "AND o.dataset_id=r.dataset_id AND o.client_envelope_id=r.client_envelope_id "
            "WHERE r.source_scope_key=? AND r.dataset_id=? AND r.domain='chat' "
            "AND r.source_entity_id=? ORDER BY r.source_version DESC",
            (key, dataset_id, object_id),
        ).fetchall()
        versions = set()
        try:
            for receipt in receipts:
                projected = repository._parse_outbox_envelope(
                    json.loads(receipt["envelope"])
                )
                if (
                    receipt["source_version"] in versions
                    or projected.domain != "chat"
                    or projected.object_id != object_id
                    or projected.entity_version != receipt["source_version"]
                    or projected.payload_hash != receipt["source_payload_hash"]
                    or projected.routing_metadata.get("record_type") != RECORD_TYPE
                ):
                    return {
                        "status": "skipped",
                        "reason": "ambiguous_delivery_baseline",
                    }
                versions.add(receipt["source_version"])
        except (ValueError, TypeError):
            return {"status": "skipped", "reason": "ambiguous_delivery_baseline"}
        if receipts:
            latest = receipts[0]
            if latest["source_version"] > source["conversation_version"]:
                return {"status": "skipped", "reason": "stale_source_version"}
            if latest["source_version"] == source["conversation_version"]:
                if latest["source_payload_hash"] != source["payload_hash"]:
                    return {"status": "skipped", "reason": "ambiguous_source_version"}
                return {
                    "status": "enqueued",
                    "outbox_entry": repository._outbox_from_row(latest),
                }
        pending = [row for row in receipts if row["status"] == "pending"]
        head = conn.execute(
            "SELECT payload_hash FROM sync_v2_remote_heads WHERE source_scope_key=? "
            "AND dataset_id=? AND domain='chat' AND object_id=?",
            (key, dataset_id, object_id),
        ).fetchone()
        base = (
            pending[0]["source_payload_hash"]
            if pending
            else head["payload_hash"]
            if head
            else receipts[0]["source_payload_hash"]
            if receipts
            else None
        )
        if base is not None and (
            type(base) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", base) is None
        ):
            return {"status": "skipped", "reason": "ambiguous_delivery_baseline"}
        envelope = builder.build_reasoning_prefill(
            source["conversation_id"],
            source["value"],
            base_version=base,
            entity_version=source["conversation_version"],
        )
        if envelope.payload_hash != source["payload_hash"]:
            return {"status": "skipped", "reason": "source_intent_unavailable"}
        envelope = envelope.model_copy(
            update={
                "client_envelope_id": f"{envelope.client_envelope_id}:source-version:{source['conversation_version']}"
            }
        )
        entry = repository._enqueue_sync_v2_outbox_in_transaction(
            conn, source_scope_key=key, **scope, dataset_id=dataset_id, parsed=envelope
        )
        conn.execute(
            "INSERT INTO sync_v2_source_projection_receipts (source_scope_key,server_profile_id,authenticated_principal_id,workspace_scope,dataset_id,domain,source_entity_id,source_version,source_payload_hash,client_envelope_id,created_at) VALUES (?,?,?,?,?,'chat',?,?,?,?,?)",
            (
                key,
                _scope_value(scope["server_profile_id"]),
                _scope_value(scope["authenticated_principal_id"]),
                _scope_value(scope["workspace_scope"]),
                dataset_id,
                object_id,
                source["conversation_version"],
                source["payload_hash"],
                envelope.client_envelope_id,
                _utc_now(),
            ),
        )
        return {"status": "enqueued", "outbox_entry": entry}
