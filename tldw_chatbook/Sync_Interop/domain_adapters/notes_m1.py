"""Server-trusted M1 apply adapter for notes.note (cleartext, idempotent)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from tldw_chatbook.Sync_Interop.sync_state import validate_note_language

NOTES_NOTE_TITLE_MAX_CHARS = 255
NOTES_NOTE_CONTENT_MAX_CHARS = 5_000_000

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
        if (envelope.adapter_version, envelope.schema_version) not in {(1, 1), (2, 2)}:
            return record_conflict(
                envelope,
                conflict_type="notes_language_upgrade_required",
                message="Unsupported Notes snapshot version.",
            )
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
        cursor = envelope.server_cursor or 0
        revision = envelope.object_revision or 0
        payload_hash = envelope.payload_hash or ""
        existing = notes_mirror.get(dataset_id, object_id)
        if existing is not None:
            if existing.object_revision > revision:
                # Stale envelope (older revision than local) — drop, do not overwrite.
                return {"status": "noop", "object_id": object_id}
            if (
                existing.object_revision == revision
                and existing.object_hash == payload_hash
            ):
                # Exact duplicate already applied.
                return {"status": "noop", "object_id": object_id}

        if envelope.operation == "tombstone" or envelope.deleted:
            local_store.soft_delete_note(object_id, object_revision=revision)
        else:
            payload = self._validated_note_payload(envelope.payload)
            if envelope.adapter_version == 2 and set(envelope.payload) != {
                "title",
                "content",
                "conversation_id",
                "message_id",
                "content_language",
            }:
                payload = None
            if payload is None:
                return record_conflict(
                    envelope,
                    conflict_type="invalid_notes_payload",
                    message=(
                        "notes.note requires a nonblank title of at most 255 characters "
                        "and nonempty content of at most 5,000,000 characters; "
                        "both must be strings without control characters other than tab, CR, or LF."
                    ),
                )
            from tldw_chatbook.Sync_Interop.notes_local_store import (
                NotesMaterializationUnsupported,
            )

            try:
                local_store.upsert_note(object_id, payload, object_revision=revision)
            except NotesMaterializationUnsupported:
                return record_conflict(
                    envelope,
                    conflict_type="notes_materialization_unsupported",
                    message="The Notes materializer cannot retain complete snapshot backlinks.",
                )
        notes_mirror.record(
            dataset_id,
            object_id,
            object_revision=revision,
            object_hash=payload_hash,
            server_cursor=cursor,
        )
        return {"status": "applied", "object_id": object_id}

    @staticmethod
    def _validated_note_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
        title = payload.get("title")
        content = payload.get("content", payload.get("body"))
        if not isinstance(title, str) or not isinstance(content, str):
            return None
        if (
            not title.strip()
            or not content
            or len(title) > NOTES_NOTE_TITLE_MAX_CHARS
            or len(content) > NOTES_NOTE_CONTENT_MAX_CHARS
        ):
            return None
        # Reject unsafe controls rather than silently deleting source characters.
        if any(ord(char) < 32 and char not in "\t\n\r" for char in title + content):
            return None
        result = {"title": title, "content": content}
        if "content_language" in payload:
            try:
                validate_note_language(payload["content_language"])
            except ValueError:
                return None
            result["content_language"] = payload["content_language"]
        for backlink in ("conversation_id", "message_id"):
            if backlink in payload:
                value = payload[backlink]
                if value is not None and not isinstance(value, str):
                    return None
                result[backlink] = value
        return result
