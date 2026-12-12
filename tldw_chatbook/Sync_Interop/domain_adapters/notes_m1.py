"""Server-trusted M1 apply adapter for notes.note (cleartext, idempotent)."""

from __future__ import annotations

from typing import Any, Callable, TYPE_CHECKING

from tldw_chatbook.Sync_Interop.validation import normalize_pulled_notes_payload

if TYPE_CHECKING:
    from tldw_chatbook.tldw_api import SyncV2Envelope


class NotesM1SyncAdapter:
    def apply(
        self,
        envelope: SyncV2Envelope,
        *,
        local_store: Any,
        notes_mirror: Any,
        dataset_id: str,
        record_conflict: Callable[..., dict[str, Any]],
    ) -> dict[str, Any]:
        if notes_mirror is None or dataset_id is None:
            raise ValueError(
                "notes_mirror and dataset_id must be provided to NotesM1SyncAdapter"
            )
        object_id = envelope.object_id or envelope.entity_id
        if object_id is None:
            return record_conflict(
                envelope,
                conflict_type="missing_object_id",
                message="notes.note envelopes require object_id or entity_id.",
            )
        cursor = envelope.server_cursor
        revision = envelope.object_revision
        payload_hash = envelope.payload_hash
        if not cursor or not revision or not payload_hash:
            return record_conflict(
                envelope,
                conflict_type="missing_note_head",
                message="The server did not return a complete revision for this note.",
            )
        existing = notes_mirror.get(dataset_id, object_id)
        if existing is not None:
            if existing.object_revision > revision:
                # Stale envelope (older revision than local) — drop, do not overwrite.
                return {"status": "noop", "object_id": object_id}
            if existing.object_revision == revision:
                if existing.object_hash == payload_hash:
                    return {"status": "noop", "object_id": object_id}
                return record_conflict(
                    envelope,
                    conflict_type="note_revision_hash_mismatch",
                    message="The same note revision has two different hashes.",
                )

        if envelope.operation == "tombstone" or envelope.deleted:
            local_store.soft_delete_note(object_id, object_revision=revision)
        else:
            payload = normalize_pulled_notes_payload(envelope.payload)
            if payload is None:
                return record_conflict(
                    envelope,
                    conflict_type="invalid_notes_payload",
                    message="Invalid version-1 notes.note payload.",
                )
            local_store.upsert_note(object_id, payload, object_revision=revision)
        notes_mirror.record(
            dataset_id,
            object_id,
            object_revision=revision,
            object_hash=payload_hash,
            server_cursor=cursor,
        )
        return {"status": "applied", "object_id": object_id}
