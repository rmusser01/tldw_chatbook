"""Atomically project canonical notes.note envelopes into the ordinary Notes store."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import re
import sqlite3
from typing import TYPE_CHECKING, Callable

from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.Sync_Interop.validation import (
    is_valid_notes_note_payload,
    normalize_pulled_notes_payload,
)

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.tldw_api import SyncV2Envelope

# The Chat owner proves both canonical references and their relationship on the
# same connection. A Notes-only installation has no qualified Chat owner yet.
DependencyProof = Callable[
    [sqlite3.Cursor, tuple[str, str, str], str | None, str | None], bool
]

_RECORDED_SOURCE = "notes-provenance-bootstrap"


def _conflict(reason: str) -> dict[str, str]:
    return {"status": "conflict", "conflict_type": reason}


@contextmanager
def _apply_authority(
    cursor: sqlite3.Cursor, authorize: Callable[[sqlite3.Cursor], None] | None
) -> Iterator[None]:
    if authorize is not None:
        authorize(cursor)
    yield
    if authorize is not None:
        authorize(cursor)


class NotesReplicaRepository:
    """A Notes replica bound to one local database, server, principal and dataset."""

    def __init__(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str,
        dataset_id: str,
        dependencies_present: DependencyProof | None = None,
        server_owner_user_id: str | None = None,
    ) -> None:
        self.db = db
        # The Sync execution scope admits this exact ChaChaNotes file.
        self.db_path = db.db_path_str
        self.scope = (server_profile_id, authenticated_principal_id, dataset_id)
        if not all(isinstance(part, str) and part.strip() for part in self.scope):
            raise ValueError("A Notes replica requires a complete authenticated scope")
        self.dataset_id = dataset_id
        # Runtime principals may be opaque local IDs. The authenticated home
        # profile supplies the raw user ID carried by server-origin envelopes.
        self.server_owner_user_id = (
            authenticated_principal_id
            if server_owner_user_id is None
            else server_owner_user_id
        )
        if (
            not isinstance(self.server_owner_user_id, str)
            or not self.server_owner_user_id.strip()
        ):
            raise ValueError("A Notes replica requires an authenticated server owner")
        self.dependencies_present = dependencies_present

    def apply_note_envelope(
        self,
        envelope: SyncV2Envelope,
        *,
        authorize: Callable[[sqlite3.Cursor], None] | None = None,
    ) -> dict[str, str]:
        """Commit a product transition and its immutable receipt, or leave both alone."""
        reason = self._validate(envelope)
        if reason:
            return _conflict(reason)
        carries_content = self._carries_content(envelope)
        if carries_content:
            payload = normalize_pulled_notes_payload(envelope.payload)
            if payload is None:
                return _conflict("invalid_notes_payload")
            # Fingerprints and optimistic bases always use the original wire
            # hash. Only the product projection translates the historical alias.
            if payload is not envelope.payload:
                envelope = envelope.model_copy(update={"payload": payload})
        if self.db.get_connection().in_transaction:
            raise RuntimeError("A Notes apply receipt must own its commit boundary")
        fingerprint = self._receipt_fingerprint(envelope)
        with (
            self.db.transaction(immediate=True) as cursor,
            _apply_authority(cursor, authorize),
        ):
            if self.db._CURRENT_SCHEMA_VERSION >= 95:
                from tldw_chatbook.Notes.notes_purge_store import wire_fence

                fence = wire_fence(cursor, self.scope, envelope.object_id)
                if fence == "purged":
                    # Historical pull cursors can safely advance over a permanently retired ID.
                    return {"status": "noop", "object_id": envelope.object_id}
                if fence == "pending":
                    return _conflict("note_purge_confirmation_pending")
            head = cursor.execute(
                """SELECT * FROM note_sync_replica_heads WHERE server_profile_id=?
                   AND authenticated_principal_id=? AND dataset_id=? AND object_id=?""",
                (*self.scope, envelope.object_id),
            ).fetchone()
            local_id = head["local_note_id"] if head is not None else envelope.object_id
            if self.db._CURRENT_SCHEMA_VERSION >= 94:
                from tldw_chatbook.Notes.notes_first_link_store import first_link_purged

                if first_link_purged(cursor, self.scope, local_id):
                    return _conflict("note_first_link_purged")
            receipt = cursor.execute(
                """SELECT envelope_fingerprint FROM note_sync_replica_receipts
                   WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
                     AND (server_cursor=? OR client_envelope_id=? OR (object_id=? AND object_revision=?))""",
                (
                    *self.scope,
                    envelope.server_cursor,
                    envelope.client_envelope_id,
                    envelope.object_id,
                    envelope.object_revision,
                ),
            ).fetchone()
            if receipt is not None:
                if receipt["envelope_fingerprint"] != fingerprint:
                    return _conflict("note_receipt_mismatch")
                return {"status": "noop", "object_id": envelope.object_id}

            note = cursor.execute(
                """SELECT n.version, n.deleted, r.local_note_id AS witness FROM notes AS n
                   LEFT JOIN note_sync_replica_rows AS r ON r.local_note_id=n.id WHERE n.id=?""",
                (local_id,),
            ).fetchone()
            if self.db._CURRENT_SCHEMA_VERSION >= 92:
                reservation = cursor.execute(
                    """SELECT local_note_id, purged FROM note_sync_publish_objects AS o
                       JOIN note_sync_publish_bindings AS b USING (binding_id)
                       WHERE (b.server_profile_id=? AND b.authenticated_principal_id=?
                       AND b.dataset_id=? AND o.object_id=?) OR o.local_note_id=?""",
                    (*self.scope, envelope.object_id, local_id),
                ).fetchone()
                if reservation and (reservation["purged"] or head is None):
                    writer = getattr(self.db, "_notes_publication", None)
                    if (
                        not reservation["purged"]
                        and head is None
                        and writer is not None
                        and writer.replica.scope == self.scope
                        and reservation["local_note_id"] == local_id
                    ):
                        from tldw_chatbook.Notes.notes_first_link_reservation import (
                            accept_prepared_create,
                            reviewable_create,
                        )

                        if envelope.device_id == writer.device_id:
                            if authorize is not None and accept_prepared_create(
                                cursor, writer, envelope
                            ):
                                return {
                                    "status": "noop",
                                    "object_id": envelope.object_id,
                                }
                        else:
                            candidate = reviewable_create(cursor, writer, local_id)
                            if (
                                candidate is not None
                                and candidate.envelope_id != envelope.client_envelope_id
                            ):
                                return _conflict("note_identity_collision")
                    return _conflict("note_reserved_for_publication")
            if head is None:
                # Check bindings even for missing rows. A prior permanent purge
                # leaves a head behind until its owner reconciles deletion.
                other = cursor.execute(
                    "SELECT 1 FROM note_sync_replica_heads WHERE local_note_id=?",
                    (local_id,),
                ).fetchone()
                if note is not None and note["deleted"]:
                    return _conflict("note_local_trash_collision")
                if note is not None or other is not None:
                    return _conflict("note_identity_collision")
            elif note is None:
                if head["synced_local_version"] != 0:
                    return _conflict("note_owner_missing")
            elif (
                note["witness"] is None
                or note["version"] != head["synced_local_version"]
                or note["deleted"] != head["deleted"]
            ):
                return _conflict("note_local_edit")

            if not self._follows_head(envelope, head):
                return _conflict("note_head_mismatch")
            if carries_content:
                conversation, message = (
                    envelope.payload.get(field)
                    for field in ("conversation_id", "message_id")
                )
                if (conversation is not None or message is not None) and (
                    self.dependencies_present is None
                    or not self.dependencies_present(
                        cursor, self.scope, conversation, message
                    )
                ):
                    return _conflict("missing_note_dependency")

            if carries_content and self.note_link_mapping_required(
                cursor, envelope.payload["content"], from_server=True
            ):
                return _conflict("note_link_mapping_required")
            version = self._project(cursor, local_id, note, envelope)
            self._record_accepted(cursor, envelope, local_id, version)
        return {"status": "applied", "object_id": envelope.object_id}

    @staticmethod
    def _receipt_fingerprint(envelope: SyncV2Envelope) -> str:
        """Identify the immutable accepted wire event, including its exact predecessor."""
        group = {}
        if envelope.routing_metadata.get("source") == _RECORDED_SOURCE:
            # Older ordinary receipt hashes also identify durable outbound acknowledgements.
            group["source_group"] = [
                envelope.mutation_group_id,
                envelope.mutation_step,
                envelope.mutation_step_count,
                envelope.mutation_plan_hash,
            ]
        return canonical_payload_hash(
            {
                **group,
                "object_id": envelope.object_id,
                "operation": envelope.operation,
                "client_envelope_id": envelope.client_envelope_id,
                "device_id": envelope.device_id,
                "object_revision": envelope.object_revision,
                "server_cursor": envelope.server_cursor,
                "payload_hash": envelope.payload_hash,
                "base": [
                    envelope.base_server_cursor,
                    envelope.base_object_revision,
                    envelope.base_object_hash,
                ],
                "routing_metadata": envelope.routing_metadata,
                "dependencies": envelope.dependencies,
            }
        )

    def _record_accepted(
        self,
        cursor: sqlite3.Cursor,
        envelope: SyncV2Envelope,
        local_id: str,
        version: int,
    ) -> None:
        """Commit the accepted head and receipt inside the caller's product transaction."""
        cursor.execute(
            """INSERT INTO note_sync_replica_heads (
                   server_profile_id, authenticated_principal_id, dataset_id, object_id, local_note_id,
                   synced_local_version, object_revision, object_hash, server_cursor, deleted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(server_profile_id, authenticated_principal_id, dataset_id, object_id)
               DO UPDATE SET synced_local_version=excluded.synced_local_version,
                   object_revision=excluded.object_revision, object_hash=excluded.object_hash,
                   server_cursor=excluded.server_cursor, deleted=excluded.deleted""",
            (
                *self.scope,
                envelope.object_id,
                local_id,
                version,
                envelope.object_revision,
                envelope.payload_hash,
                envelope.server_cursor,
                int(envelope.operation == "tombstone"),
            ),
        )
        cursor.execute(
            """INSERT INTO note_sync_replica_receipts (
                server_profile_id, authenticated_principal_id, dataset_id, server_cursor,
                client_envelope_id, object_id, object_revision, envelope_fingerprint)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                *self.scope,
                envelope.server_cursor,
                envelope.client_envelope_id,
                envelope.object_id,
                envelope.object_revision,
                self._receipt_fingerprint(envelope),
            ),
        )

    def _validate(self, env: SyncV2Envelope) -> str | None:
        """Check the approved wire contract before reading or mutating product state."""
        if env.dependencies:
            return "unsupported_note_dependencies"
        if env.apply_status != "applied":
            return "note_server_apply_unconfirmed"
        if env.dataset_id != self.dataset_id or env.domain != "notes.note":
            return "note_scope_mismatch"
        if (
            env.schema_version != 1
            or env.adapter_version != 1
            or env.encryption_policy != "server_trusted_v1"
            or env.encryption_metadata.get("policy", env.encryption_policy)
            != env.encryption_policy
            or env.payload_ciphertext is not None
        ):
            return "unsupported_note_envelope"
        if (
            not env.object_id
            or not env.client_envelope_id
            or not env.object_revision
            or not env.server_cursor
            or env.object_id != env.entity_id
        ):
            return "missing_note_head"
        if env.operation not in {"upsert", "tombstone"} or env.deleted != (
            env.operation == "tombstone"
        ):
            return "invalid_note_operation"
        if "restore_intent" in env.routing_metadata and (
            env.routing_metadata["restore_intent"] is not True
            or env.operation != "upsert"
        ):
            return "invalid_note_restore"
        if env.payload_hash != canonical_payload_hash(env.payload):
            return "note_payload_hash_mismatch"
        routing = env.routing_metadata
        if (
            routing.get("source") == _RECORDED_SOURCE
            or "notes_provenance_parent_version" in routing
        ):
            if not self._valid_recorded_source(env):
                return "invalid_note_source_head"
            if not is_valid_notes_note_payload(env.payload):
                return "invalid_notes_payload"
        return None

    def _valid_recorded_source(self, env: SyncV2Envelope) -> bool:
        """Match the pinned server's owner-scoped, no-predecessor product capture."""
        routing = env.routing_metadata
        version = routing.get("notes_provenance_parent_version")
        return (
            env.device_id == "server-origin"
            and routing.get("source") == _RECORDED_SOURCE
            and routing.get("origin") == "server"
            and routing.get("server_device_id") == env.device_id
            and routing.get("server_owner_user_id") == self.server_owner_user_id
            and isinstance(routing.get("bootstrap_id"), str)
            and bool(routing["bootstrap_id"].strip())
            and type(version) is int
            and version > 0
            and version == env.object_revision
            and isinstance(env.mutation_group_id, str)
            and bool(env.mutation_group_id.strip())
            and type(env.mutation_step) is int
            and type(env.mutation_step_count) is int
            and 0 <= env.mutation_step < env.mutation_step_count
            and isinstance(env.mutation_plan_hash, str)
            and re.fullmatch(r"[0-9a-f]{64}", env.mutation_plan_hash) is not None
            and (env.base_server_cursor, env.base_object_revision, env.base_object_hash)
            == (None, None, None)
            and "restore_intent" not in routing
        )

    @staticmethod
    def _carries_content(env: SyncV2Envelope) -> bool:
        """A validated recorded tombstone carries the original recoverable product row."""
        return (
            env.operation == "upsert"
            or env.routing_metadata.get("source") == _RECORDED_SOURCE
        )

    def _follows_head(self, env: SyncV2Envelope, head: sqlite3.Row | None) -> bool:
        base = (env.base_server_cursor, env.base_object_revision, env.base_object_hash)
        restore = env.routing_metadata.get("restore_intent") is True
        if head is None:
            if env.routing_metadata.get("source") == _RECORDED_SOURCE:
                return self._valid_recorded_source(env)
            return (
                base == (None, None, None) and env.object_revision == 1 and not restore
            )
        return (
            base
            == (head["server_cursor"], head["object_revision"], head["object_hash"])
            and env.server_cursor > head["server_cursor"]
            and env.object_revision == head["object_revision"] + 1
            and restore == (bool(head["deleted"]) and env.operation == "upsert")
        )

    def note_link_mapping_required(
        self, cursor: sqlite3.Cursor, content: str, *, from_server: bool
    ) -> bool:
        """Check literal note:// targets after a first-link decision split two identities."""
        if self.db._CURRENT_SCHEMA_VERSION < 93 or "note://" not in content:
            return False
        import json
        from tldw_chatbook.DB.ChaChaNotes_DB import extract_note_link_targets

        targets = extract_note_link_targets(content, source_note_id="")
        if not targets:
            return False
        # Each inbound target names a portable Notes object; each outgoing
        # target names a local Notes row. Other namespaces are never compared.
        return (
            cursor.execute(
                """WITH targets(id) AS (SELECT value FROM json_each(?))
               SELECT 1 FROM note_sync_replica_heads
               WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
               AND local_note_id<>object_id
               AND CASE WHEN ? THEN object_id ELSE local_note_id END IN targets
               UNION ALL
               SELECT 1 FROM note_sync_publish_objects JOIN note_sync_publish_bindings USING(binding_id)
               WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
               AND local_note_id<>object_id
               AND CASE WHEN ? THEN object_id ELSE local_note_id END IN targets LIMIT 1""",
                (
                    json.dumps(targets),
                    *self.scope,
                    from_server,
                    *self.scope,
                    from_server,
                ),
            ).fetchone()
            is not None
        )

    def _project(
        self,
        cursor: sqlite3.Cursor,
        local_id: str,
        note: sqlite3.Row | None,
        env: SyncV2Envelope,
    ) -> int:
        """Apply inside the admitted owner transaction; SQL triggers maintain the Notes FTS index."""
        now = self.db._get_current_utc_timestamp_iso()
        if env.operation == "tombstone" and (
            note is not None or not self._carries_content(env)
        ):
            if note is None:
                # A tombstone before a product copy reserves the identity; a
                # later explicit restore may create its first product version.
                return 0
            cursor.execute(
                "UPDATE notes SET deleted=1, version=version+1, last_modified=?, client_id=? WHERE id=?",
                (now, self.db.client_id, local_id),
            )
            return note["version"] + 1

        fields = (
            env.payload["title"],
            env.payload["content"],
            env.payload.get("conversation_id"),
            env.payload.get("message_id"),
        )
        if note is None:
            cursor.execute(
                """INSERT INTO notes (title, content, conversation_id, message_id, id,
                   last_modified, created_at, client_id, version, deleted)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (*fields, local_id, now, now, self.db.client_id, int(env.deleted)),
            )
            cursor.execute(
                "INSERT INTO note_sync_replica_rows (local_note_id) VALUES (?)",
                (local_id,),
            )
            version = 1
        else:
            cursor.execute(
                """UPDATE notes SET title=?, content=?, conversation_id=?, message_id=?,
                   last_modified=?, client_id=?, deleted=0, version=version+1 WHERE id=?""",
                (*fields, now, self.db.client_id, local_id),
            )
            version = note["version"] + 1
        self.db.replace_note_links(cursor, local_id, env.payload["content"])
        return version
