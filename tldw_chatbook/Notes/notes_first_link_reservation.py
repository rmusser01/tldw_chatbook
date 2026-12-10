"""Recognize and reassign an unsent or definitively refused first-link create."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sqlite3
from typing import TYPE_CHECKING

from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.Sync_Interop.validation import is_valid_notes_note_payload
from tldw_chatbook.tldw_api import SyncV2PushRequest

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.tldw_api import SyncV2Envelope


@dataclass(frozen=True)
class FirstLinkCreate:
    """Identify a prepared refusal or a protected, never-sent reservation."""

    object_id: str = field(repr=False)
    envelope_id: str = field(repr=False)
    client_sequence: int
    refused: bool

    def matches_attempt(self, event: SyncV2Envelope, device_id: str) -> bool:
        """Compare both server idempotency identities against this device's attempt."""
        return event.client_envelope_id == self.envelope_id or (
            event.device_id == device_id
            and event.client_sequence == self.client_sequence
        )


def reviewable_create(
    cursor: sqlite3.Cursor, writer: NotesPublication, object_id: str | None = None
) -> FirstLinkCreate | None:
    """Select a live same-ID create whose successors were never prepared for transport."""
    if writer.db._CURRENT_SCHEMA_VERSION < 94:
        return None
    row = cursor.execute(
        """SELECT i.* FROM note_sync_publish_intents i
           JOIN note_sync_publish_objects o USING(binding_id,local_note_id)
           JOIN note_sync_first_links f USING(binding_id)
           JOIN note_sync_replica_rows USING(local_note_id)
           JOIN notes n ON n.id=i.local_note_id
           WHERE i.binding_id=? AND f.phase IN ('remote','publish','catch_up')
             AND o.object_id=i.local_note_id AND (? IS NULL OR o.object_id=?)
             AND o.purged=0 AND n.deleted=0 AND n.version>=i.local_version
             AND i.operation='create' AND (
                 (i.blocked_reason='note_server_conflict' AND i.request_json IS NOT NULL)
                 OR (f.phase='remote' AND i.blocked_reason IS NULL AND i.request_json IS NULL))
             AND NOT EXISTS (SELECT 1 FROM note_sync_publish_intents s WHERE s.local_note_id=i.local_note_id
                 AND (s.binding_id<>i.binding_id OR (s.client_sequence<>i.client_sequence
                 AND (s.local_version<=i.local_version OR s.operation='create'
                 OR s.request_json IS NOT NULL OR s.blocked_reason IS NOT NULL))))
             AND NOT EXISTS (SELECT 1 FROM note_sync_first_link_changes c WHERE c.binding_id=i.binding_id
                 AND c.local_note_id=i.local_note_id AND c.operation='unverified')
             AND NOT EXISTS (SELECT 1 FROM note_sync_replica_heads h WHERE h.local_note_id=i.local_note_id
                 OR (h.server_profile_id=? AND h.authenticated_principal_id=? AND h.dataset_id=? AND h.object_id=o.object_id))
             AND NOT EXISTS (SELECT 1 FROM note_sync_publish_objects alt JOIN note_sync_publish_bindings b USING(binding_id)
                 WHERE b.server_profile_id=? AND b.authenticated_principal_id=? AND b.dataset_id=? AND alt.object_id=o.object_id
                 AND alt.binding_id<>i.binding_id)
           ORDER BY i.client_sequence LIMIT 1""",
        (
            writer.binding_id,
            object_id,
            object_id,
            *writer.replica.scope,
            *writer.replica.scope,
        ),
    ).fetchone()
    if row is None or writer.first_link_purged(cursor, row["local_note_id"]):
        return None
    try:
        payload = json.loads(row["payload_json"])
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or not is_valid_notes_note_payload(payload):
        return None
    env = SyncEnvelopeBuilder.build_canonical_note(
        dataset_id=writer.replica.dataset_id,
        device_id=writer.device_id,
        adapter_version=1,
        note_id=row["local_note_id"],
        operation="upsert",
        payload=payload,
        deleted=False,
        base=None,
        restore_intent=False,
    )
    env.client_sequence = row["client_sequence"]
    refused = row["request_json"] is not None
    if refused:
        try:
            request = SyncV2PushRequest.model_validate_json(row["request_json"])
        except ValueError:
            return None
        if request != SyncV2PushRequest(
            dataset_id=env.dataset_id,
            device_id=env.device_id,
            envelopes=[env],
            idempotency_key=env.client_envelope_id,
        ):
            return None
    return FirstLinkCreate(
        env.object_id, env.client_envelope_id, env.client_sequence, refused
    )


def accept_prepared_create(
    cursor: sqlite3.Cursor, writer: NotesPublication, accepted: SyncV2Envelope
) -> bool:
    """Receipt an exact authenticated own echo after a lost acknowledgement."""
    if writer.db._CURRENT_SCHEMA_VERSION < 94 or accepted.status != "accepted":
        return False
    item = cursor.execute(
        """SELECT i.*,o.object_id FROM note_sync_publish_intents i
           JOIN note_sync_publish_objects o USING(binding_id,local_note_id)
           JOIN note_sync_first_links f USING(binding_id)
           WHERE i.binding_id=? AND o.object_id=? AND o.local_note_id=o.object_id AND o.purged=0
             AND f.phase IN ('remote','catch_up') AND i.client_sequence=? AND i.operation='create'
             AND i.blocked_reason IS NULL AND i.request_json IS NOT NULL""",
        (writer.binding_id, accepted.object_id, accepted.client_sequence),
    ).fetchone()
    if item is None:
        return False
    try:
        writer.require_verified_local_source(cursor, item["local_note_id"])
    except ValueError:
        return False
    # Rebuild from the retained local version, including dependency and source
    # checks. A forged stored request cannot qualify its own echo.
    request = writer._prepare(cursor, item)
    if request is None:
        return False
    server_fields = {
        "status",
        "apply_status",
        "server_cursor",
        "server_sequence",
        "server_timestamp",
        "received_at_server",
    }
    if accepted.model_dump(exclude=server_fields) != request.envelopes[0].model_dump(
        exclude=server_fields
    ):
        return False
    return writer._finish_accepted(cursor, item, accepted) == "accepted"


def reassign_create(
    cursor: sqlite3.Cursor,
    writer: NotesPublication,
    reservation: FirstLinkCreate,
    new_id: str,
) -> None:
    """Rekey the immutable source snapshots with fresh sequences under this reviewed identity."""
    sequences = cursor.execute(
        """SELECT client_sequence FROM note_sync_publish_intents WHERE binding_id=? AND local_note_id=?
           ORDER BY local_version""",
        (writer.binding_id, reservation.object_id),
    ).fetchall()
    last = cursor.execute(
        """UPDATE note_sync_publish_bindings SET last_sequence=last_sequence+? WHERE binding_id=?
           RETURNING last_sequence""",
        (len(sequences), writer.binding_id),
    ).fetchone()[0]
    cursor.execute(
        "UPDATE note_sync_publish_objects SET object_id=? WHERE binding_id=? AND local_note_id=?",
        (new_id, writer.binding_id, reservation.object_id),
    )
    for fresh, row in enumerate(sequences, start=last - len(sequences) + 1):
        cursor.execute(
            """UPDATE note_sync_publish_intents SET client_sequence=?,request_json=NULL,blocked_reason=NULL
               WHERE binding_id=? AND client_sequence=?""",
            (fresh, writer.binding_id, row["client_sequence"]),
        )
