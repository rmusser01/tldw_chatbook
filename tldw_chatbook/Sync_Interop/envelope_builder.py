"""Build local Chatbook changes into Sync v2 envelopes."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Literal, Mapping

from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationValidationError,
    dump_provider_continuation_json,
    parse_provider_continuation_json,
)
from tldw_chatbook.DB.assistant_generation_state import (
    AssistantGenerationState,
    normalize_assistant_generation_state,
)
from tldw_chatbook.Sync_Interop.crypto import encrypt_sync_payload
from tldw_chatbook.Sync_Interop.validation import is_valid_notes_note_payload
from tldw_chatbook.Sync_Interop.hashing import (
    canonical_payload_hash,
    canonical_thinking_blocks_json,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue
    from tldw_chatbook.Sync_Interop.notes_mirror import MirrorRecord
    from tldw_chatbook.tldw_api import SyncV2Envelope


class SyncEnvelopeBuilder:
    """Small builder for first-pass local-first Sync v2 envelopes."""

    def __init__(
        self,
        *,
        dataset_id: str,
        device_id: str,
        dataset_key: bytes,
        adapter_version: int = 1,
        notes_mirror: Any = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.device_id = device_id
        self.dataset_key = dataset_key
        self.adapter_version = adapter_version
        self.notes_mirror = notes_mirror

    # ------------------------------------------------------------------ M1 dotted-domain builders

    @staticmethod
    def build_personal_context_whole_object(
        *,
        client_envelope_id: str,
        dataset_id: str,
        device_id: str,
        domain: str,
        object_id: str,
        parent_id: str | None,
        operation: Literal["upsert", "tombstone"],
        payload: Mapping[str, Any],
        payload_hash: str,
        payload_size_bytes: int,
        integrity_key_id: str,
        profile_id: str,
        purge_generation: int | None,
        base_version: str | int | None,
        entity_version: str | int | None,
        object_revision: int | None,
        base_server_cursor: int | None = None,
        base_object_revision: int | None = None,
        base_object_hash: str | None = None,
    ) -> SyncV2Envelope:
        """Build one clear, integrity-tagged Personal Context whole object."""

        from tldw_chatbook.tldw_api import SyncV2Envelope

        return SyncV2Envelope(
            client_envelope_id=client_envelope_id,
            dataset_id=dataset_id,
            domain=domain,
            object_id=object_id,
            parent_id=parent_id,
            operation=operation,
            adapter_version=1,
            schema_version=1,
            device_id=device_id,
            base_version=base_version,
            entity_version=entity_version,
            object_revision=object_revision,
            base_server_cursor=base_server_cursor,
            base_object_revision=base_object_revision,
            base_object_hash=base_object_hash,
            deleted=operation == "tombstone",
            routing_metadata={
                "integrity_key_id": integrity_key_id,
                "profile_id": profile_id,
                "purge_generation": purge_generation,
            },
            payload=dict(payload),
            payload_hash=payload_hash,
            payload_size_bytes=payload_size_bytes,
            encryption_policy="server_trusted_v1",
            encryption_metadata={"policy": "server_trusted_v1"},
        )

    def build_notes_note_upsert(
        self,
        *,
        note_id: str,
        title: str,
        content: str,
        conversation_id: str | None = None,
        message_id: str | None = None,
        restore_intent: bool = False,
    ) -> SyncV2Envelope:
        """Build a full note replacement, optionally restoring a tombstoned head."""
        payload = {"title": title, "content": content}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        if message_id is not None:
            payload["message_id"] = message_id
        if not is_valid_notes_note_payload(payload):
            raise ValueError("Invalid version-1 notes.note payload")
        return self._notes_note_envelope(
            note_id=note_id,
            operation="upsert",
            payload=payload,
            deleted=False,
            restore_intent=restore_intent,
        )

    def build_notes_note_tombstone(
        self, *, note_id: str, deleted_at: str | None = None
    ) -> SyncV2Envelope:
        payload = {"reason": "user_deleted"}
        if deleted_at is not None:
            payload["deleted_at"] = deleted_at
        return self._notes_note_envelope(
            note_id=note_id, operation="tombstone", payload=payload, deleted=True
        )

    def _notes_note_envelope(
        self,
        *,
        note_id: str,
        operation: str,
        payload: dict[str, Any],
        deleted: bool,
        restore_intent: bool = False,
    ) -> SyncV2Envelope:
        base = (
            self.notes_mirror.get(self.dataset_id, note_id)
            if self.notes_mirror is not None
            else None
        )
        return self.build_canonical_note(
            dataset_id=self.dataset_id,
            device_id=self.device_id,
            adapter_version=self.adapter_version,
            note_id=note_id,
            operation=operation,
            payload=payload,
            deleted=deleted,
            base=base,
            restore_intent=restore_intent,
        )

    @staticmethod
    def build_canonical_note(
        *,
        dataset_id: str,
        device_id: str,
        adapter_version: int,
        note_id: str,
        operation: str,
        payload: dict[str, Any],
        deleted: bool,
        base: MirrorRecord | None,
        restore_intent: bool,
    ) -> SyncV2Envelope:
        """Encode a canonical mutation at its acknowledged base without a dataset key."""
        from tldw_chatbook.tldw_api import SyncV2Envelope

        payload_hash = canonical_payload_hash(payload)
        if restore_intent and (
            base is None
            or not base.object_hash
            or base.object_revision < 1
            or base.server_cursor < 1
        ):
            raise ValueError(
                "A note restore requires the complete base of its tombstone"
            )
        # Preserve existing create identities. Returning to a previous body at
        # a newer head is a new mutation, while a retry of that edit is identical.
        mutation_hash = payload_hash
        if base is not None:
            mutation_hash = canonical_payload_hash(
                {
                    "payload_hash": payload_hash,
                    "operation": operation,
                    "restore_intent": restore_intent,
                    "base_server_cursor": base.server_cursor,
                    "base_object_revision": base.object_revision,
                    "base_object_hash": base.object_hash,
                }
            )
        return SyncV2Envelope(
            client_envelope_id=f"{device_id}:notes.note:{note_id}:{mutation_hash}",
            routing_metadata={"restore_intent": True} if restore_intent else {},
            dataset_id=dataset_id,
            device_id=device_id,
            domain="notes.note",
            object_id=note_id,
            operation=operation,
            adapter_version=adapter_version,
            schema_version=1,
            deleted=deleted,
            payload=payload,
            payload_hash=payload_hash,
            object_revision=base.object_revision + 1 if base else 1,
            base_object_revision=base.object_revision if base else None,
            base_object_hash=base.object_hash if base else None,
            base_server_cursor=base.server_cursor if base else None,
            encryption_policy="server_trusted_v1",
            encryption_metadata={"policy": "server_trusted_v1"},
        )

    # ------------------------------------------------------------------ legacy coarse-domain builders

    def build_note_upsert(
        self,
        *,
        note_id: str,
        title: str,
        body: str,
        status: str | None = None,
        tag_ids: list[str] | None = None,
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        payload = {"body": body, "title": title}
        clear: dict[str, Any] = {}
        if status is not None:
            clear["status"] = status
        if tag_ids is not None:
            clear["tag_ids"] = list(tag_ids)
        return self._encrypted_envelope(
            domain="notes",
            entity_id=note_id,
            operation="upsert",
            stable_key=note_id,
            payload=payload,
            payload_clear=clear,
            routing_metadata={"entity_kind": "note"},
            base_version=base_version,
            entity_version=entity_version,
        )

    def build_note_metadata_update(
        self,
        *,
        note_id: str,
        status: str | None = None,
        tag_ids: list[str] | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        clear: dict[str, Any] = {}
        if status is not None:
            clear["status"] = status
        if tag_ids is not None:
            clear["tag_ids"] = list(tag_ids)
        return self._clear_envelope(
            domain="notes",
            entity_id=note_id,
            operation="upsert",
            stable_key=note_id,
            payload_clear=clear,
            routing_metadata={"entity_kind": "note", "record_type": "metadata"},
            payload_hash=self._payload_hash(clear),
            entity_version=entity_version,
        )

    def build_note_delete(
        self,
        *,
        note_id: str,
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        clear = {"deleted": True}
        return self._clear_envelope(
            domain="notes",
            entity_id=note_id,
            operation="delete",
            stable_key=note_id,
            payload_clear=clear,
            routing_metadata={"entity_kind": "note"},
            payload_hash=self._payload_hash(clear),
            base_version=base_version,
            entity_version=entity_version,
        )

    def build_reasoning_prefill(
        self,
        conversation_id: str,
        value: PrefillValue | None,
        *,
        base_version: str | None,
        entity_version: int,
    ) -> SyncV2Envelope:
        """Encrypt the complete conversation pin; routing never carries its body."""
        from .reasoning_prefill_sync import RECORD_TYPE, prefill_payload

        stable_key = f"{conversation_id}:reasoning_prefill"
        return self._encrypted_envelope(
            domain="chat",
            entity_id=stable_key,
            operation="upsert",
            stable_key=stable_key,
            payload=prefill_payload(conversation_id, value),
            payload_clear={},
            routing_metadata={
                "record_type": RECORD_TYPE,
                "conversation_id": conversation_id,
                "entity_kind": "conversation",
            },
            base_version=base_version,
            entity_version=entity_version,
        )

    def build_chat_message(
        self,
        *,
        conversation_id: str,
        message_id: str,
        role: str,
        content: str,
        parent_message_id: str | None = None,
        sequence: int | None = None,
        variant_turn_id: str | None = None,
        variant_index: int | None = None,
        variant_count: int | None = None,
        selected_variant_id: str | None = None,
        provider_continuation_json: str | None = None,
        thinking_blocks_json: str | None = None,
        assistant_generation_state: str | None = None,
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        """Build an encrypted Chat message upsert envelope.

        Args:
            conversation_id: Stable conversation identifier that owns the message.
            message_id: Stable message identifier within the conversation.
            role: Chat role stored with the message payload.
            content: Message content encrypted into the private payload.
            parent_message_id: Optional previous message ID for transcript restore order.
            sequence: Optional 1-based order among sync-eligible transcript messages.
            variant_turn_id: Optional regenerated-turn identifier shared by variants.
            variant_index: Optional currently selected variant index.
            variant_count: Optional number of available variants for the message.
            selected_variant_id: Optional selected variant identifier.
            provider_continuation_json: Optional canonical private continuation.
            thinking_blocks_json: Optional canonical displayable/proprietary evidence.
            assistant_generation_state: Portable assistant generation lifecycle state.
            base_version: Optional previous payload hash for versioned updates.
            entity_version: Optional explicit entity version after this mutation.

        Returns:
            A Sync v2 envelope with encrypted Chat content and clear routing metadata.
        """
        stable_key = f"{conversation_id}:{message_id}"
        routing_metadata: dict[str, Any] = {
            "conversation_id": conversation_id,
            "entity_kind": "message",
        }
        if parent_message_id is not None:
            routing_metadata["parent_message_id"] = parent_message_id
        if sequence is not None:
            routing_metadata["sequence"] = sequence
        if variant_turn_id is not None:
            routing_metadata["variant_turn_id"] = variant_turn_id
        if variant_index is not None:
            routing_metadata["variant_index"] = variant_index
        if variant_count is not None:
            routing_metadata["variant_count"] = variant_count
        if selected_variant_id is not None:
            routing_metadata["selected_variant_id"] = selected_variant_id
        checkpoint = None
        if provider_continuation_json is not None and provider_continuation_json != "":
            if role != "assistant":
                raise ContinuationValidationError(
                    "Invalid provider continuation data."
                ) from None
            checkpoint = parse_provider_continuation_json(provider_continuation_json)
        if assistant_generation_state is not None and role != "assistant":
            raise ValueError("Invalid assistant generation state.")
        if thinking_blocks_json is not None and role != "assistant":
            raise ValueError("Invalid thinking data.")
        try:
            normalized_state = normalize_assistant_generation_state(
                role=role,
                raw_state=assistant_generation_state,
                has_valid_active_continuation=(
                    checkpoint is not None and checkpoint.state == "active"
                ),
            )
        except ValueError:
            raise ValueError("Invalid assistant generation state.") from None
        if normalized_state is AssistantGenerationState.CONTINUATION_ACTIVE and (
            checkpoint is None or checkpoint.state != "active"
        ):
            raise ValueError("Invalid assistant generation state.")
        payload = {
            "assistant_generation_state": normalized_state.value
            if normalized_state is not None
            else None,
            "content": content,
            "role": role,
        }
        if checkpoint is not None:
            payload["provider_continuation_json"] = dump_provider_continuation_json(
                checkpoint
            )
        if thinking_blocks_json is not None:
            payload["thinking_blocks_json"] = canonical_thinking_blocks_json(
                thinking_blocks_json
            )
        return self._encrypted_envelope(
            domain="chat",
            entity_id=message_id,
            operation="upsert",
            stable_key=stable_key,
            payload=payload,
            payload_clear={},
            routing_metadata=routing_metadata,
            base_version=base_version,
            entity_version=entity_version,
        )

    def build_chat_message_delete(
        self,
        *,
        conversation_id: str,
        message_id: str,
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        """Build a clear Chat message tombstone without private row data."""
        clear = {"deleted": True}
        return self._clear_envelope(
            domain="chat",
            entity_id=message_id,
            operation="delete",
            stable_key=f"{conversation_id}:{message_id}",
            payload_clear=clear,
            routing_metadata={
                "conversation_id": conversation_id,
                "entity_kind": "message",
            },
            payload_hash=self._payload_hash(clear),
            base_version=base_version,
            entity_version=entity_version,
        )

    def build_workspace_source_ref(
        self,
        *,
        workspace_id: str,
        source_id: str,
        operation: Literal["link", "unlink"],
    ) -> SyncV2Envelope:
        clear = {"workspace_id": workspace_id, "source_id": source_id}
        return self._clear_envelope(
            domain="workspaces",
            entity_id=f"{workspace_id}:{source_id}",
            operation=operation,
            stable_key=f"{workspace_id}:{source_id}",
            payload_clear=clear,
            routing_metadata={"entity_kind": "workspace_source"},
            payload_hash=self._payload_hash(clear),
        )

    def build_source_cache(
        self,
        *,
        source_id: str,
        content_hash: str,
        cache_kind: str,
        content: str,
    ) -> SyncV2Envelope:
        stable_key = f"{source_id}:{content_hash}"
        return self._encrypted_envelope(
            domain="source_cache",
            entity_id=stable_key,
            operation="upsert",
            stable_key=stable_key,
            payload={"content": content},
            payload_clear={
                "source_id": source_id,
                "payload_hash": content_hash,
                "record_type": cache_kind,
            },
            routing_metadata={"entity_kind": "source_cache"},
        )

    def build_media_compat(
        self,
        *,
        entity_id: str,
        operation: Literal["upsert", "delete"],
        metadata: Mapping[str, Any],
    ) -> SyncV2Envelope:
        return self._clear_envelope(
            domain="media",
            entity_id=entity_id,
            operation=operation,
            stable_key=entity_id,
            payload_clear=dict(metadata),
            routing_metadata={"entity_kind": "media"},
            payload_hash=self._payload_hash(metadata),
            encryption_policy="server_trusted",
        )

    def _encrypted_envelope(
        self,
        *,
        domain: str,
        entity_id: str,
        operation: str,
        stable_key: str,
        payload: Mapping[str, Any],
        payload_clear: Mapping[str, Any],
        routing_metadata: Mapping[str, Any],
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
    ) -> SyncV2Envelope:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope

        encrypted = encrypt_sync_payload(payload, key=self.dataset_key)
        payload_hash = self._payload_hash(payload)
        return SyncV2Envelope(
            client_envelope_id=f"{self.device_id}:{domain}:{stable_key}:{payload_hash}",
            dataset_id=self.dataset_id,
            device_id=self.device_id,
            domain=domain,
            entity_id=entity_id,
            operation=operation,
            adapter_version=self.adapter_version,
            stable_key=stable_key,
            base_version=base_version,
            entity_version=entity_version or payload_hash,
            routing_metadata=dict(routing_metadata),
            payload_ciphertext=encrypted.model_dump_json(),
            payload_clear=dict(payload_clear),
            payload_hash=payload_hash,
            payload_size_bytes=len(encrypted.ciphertext),
        )

    def _clear_envelope(
        self,
        *,
        domain: str,
        entity_id: str,
        operation: str,
        stable_key: str,
        payload_clear: Mapping[str, Any],
        routing_metadata: Mapping[str, Any],
        payload_hash: str,
        base_version: str | int | None = None,
        entity_version: str | int | None = None,
        encryption_policy: str = "client_private_v1",
    ) -> SyncV2Envelope:
        # Deferred import: avoid module-scope tldw_api schema import (task-285 phase 2).
        from tldw_chatbook.tldw_api import SyncV2Envelope

        return SyncV2Envelope(
            client_envelope_id=f"{self.device_id}:{domain}:{stable_key}:{payload_hash}",
            dataset_id=self.dataset_id,
            device_id=self.device_id,
            domain=domain,
            entity_id=entity_id,
            operation=operation,
            adapter_version=self.adapter_version,
            stable_key=stable_key,
            base_version=base_version,
            entity_version=entity_version or payload_hash,
            routing_metadata=dict(routing_metadata),
            payload_clear=dict(payload_clear),
            payload_hash=payload_hash,
            encryption_policy=encryption_policy,
        )

    @staticmethod
    def _payload_hash(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return f"sha256:{hashlib.sha256(encoded).hexdigest()}"
