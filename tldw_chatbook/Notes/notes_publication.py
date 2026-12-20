"""Transactional publication of user-authored changes from an enrolled Notes store."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Callable

from tldw_chatbook.Sync_Interop.envelope_builder import SyncEnvelopeBuilder
from tldw_chatbook.Sync_Interop.notes_mirror import MirrorRecord
from tldw_chatbook.Sync_Interop.native_device_sequence import reserve_device_sequence
from tldw_chatbook.Sync_Interop.validation import is_valid_notes_note_payload

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider
    from tldw_chatbook.tldw_api import (
        SyncV2Envelope,
        SyncV2PushRequest,
        SyncV2PushResponse,
    )


class NotesPublication:
    """One source handle, authenticated destination, device and first-link/purge gate."""

    def __init__(
        self,
        replica: NotesReplicaRepository,
        *,
        device_id: str,
        client_provider: RuntimeServerContextProvider,
        publication_allowed: Callable[[], bool],
        check_local_authority: Callable[[], None] | None = None,
        deletion_recovery_only: bool = False,
    ) -> None:
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("Notes publication requires an enrolled device")
        self.replica = replica
        self.db = replica.db
        self.device_id = device_id
        self.provider = client_provider
        self.publication_allowed = publication_allowed
        self.check_local_authority = check_local_authority
        self.deletion_recovery_only = deletion_recovery_only
        self.path = Path(replica.db_path)
        self.binding_id: int | None = None
        self.identity: tuple[int, int] | None = None

    @contextmanager
    def capture_source(self) -> Iterator[None]:
        """Pin this editor's credential without requiring a server transport for local custody."""
        if self.check_local_authority is None:
            with self.provider.sync_client_for_principal(*self.replica.scope[:2]):
                yield
        else:
            self.check_local_authority()
            yield
            self.check_local_authority()

    def _source_identity(self) -> tuple[int, int]:
        # Never reopen a vanished path via SQLite; that would create a new owner.
        stat = self.path.stat()
        return stat.st_dev, stat.st_ino

    def attach_writer(self, *, last_server_sequence: int, exclusive_source: bool = False) -> None:
        """Attach after explicit source selection, with the server-confirmed device sequence floor."""
        if type(last_server_sequence) is not int or last_server_sequence < 0:
            raise ValueError("A nonnegative device sequence floor is required")
        from tldw_chatbook.Backup_Recovery.activation import execution_scope

        with execution_scope(
            ("config", "runtime.sync_state", "db.chachanotes.primary"), self.path
        ) as allowed:
            if not allowed:
                raise PermissionError("Notes source is not active")
            with self.capture_source():
                identity = self._source_identity()
                scope = (*self.replica.scope, self.device_id)
                with self.db.transaction(immediate=True) as cursor:
                    if (
                        exclusive_source
                        and cursor.execute(
                            """SELECT 1 FROM note_sync_publish_bindings WHERE
                           (server_profile_id,authenticated_principal_id,dataset_id,device_id,source_dev,source_ino)
                           <> (?,?,?,?,?,?) LIMIT 1""",
                            (*scope, *identity),
                        ).fetchone()
                    ):
                        raise PermissionError("A different Notes owner selected this library")
                    if (
                        self.db._CURRENT_SCHEMA_VERSION >= 95
                        and self.requires_purge_reconciliation()
                    ):
                        if cursor.execute(
                            """SELECT 1 FROM note_sync_purge_scopes WHERE server_profile_id=?
                                           AND authenticated_principal_id=? AND dataset_id=?
                                           AND verified_device_id=?""",
                            scope,
                        ).fetchone():
                            raise PermissionError(
                                "Copied Notes publication requires source reconciliation and a new device"
                            )
                    cursor.execute(
                        """INSERT INTO note_sync_publish_bindings
                           (server_profile_id,authenticated_principal_id,dataset_id,device_id,
                            source_dev,source_ino,last_sequence) VALUES (?,?,?,?,?,?,?)
                           ON CONFLICT(server_profile_id,authenticated_principal_id,dataset_id,device_id)
                           DO NOTHING""",
                        (*scope, *identity, last_server_sequence),
                    )
                    row = cursor.execute(
                        """SELECT * FROM note_sync_publish_bindings WHERE server_profile_id=?
                           AND authenticated_principal_id=? AND dataset_id=? AND device_id=?""",
                        scope,
                    ).fetchone()
                    if identity != (row["source_dev"], row["source_ino"]):
                        raise PermissionError(
                            "Copied Notes publication requires source reconciliation"
                        )
                    cursor.execute(
                        """UPDATE note_sync_publish_bindings SET last_sequence=max(last_sequence,?)
                           WHERE binding_id=?""",
                        (last_server_sequence, row["binding_id"]),
                    )
                    if self.check_local_authority is not None:
                        self.check_local_authority()
        self.binding_id = row["binding_id"]
        self.identity = identity
        if self.deletion_recovery_only:
            self.db._notes_deletion_recovery = self
            return
        self.db._notes_publication = self
        if self.db._CURRENT_SCHEMA_VERSION >= 94:
            from tldw_chatbook.DB.notes_sync_capture import (
                register_first_link_writer,
            )

            register_first_link_writer(self)

    def requires_purge_reconciliation(self) -> bool:
        """Check whether the current source was restored and its Notes are still quarantined."""
        if self.db._CURRENT_SCHEMA_VERSION < 95 or self.db.is_memory_db:
            return False
        self.db.get_connection()
        return getattr(self.db._local, "notes_restore_gate", None) is not None

    def is_attached(self) -> bool:
        """Check the specific role this physical handle admitted."""
        slot = (
            "_notes_deletion_recovery"
            if self.deletion_recovery_only
            else "_notes_publication"
        )
        return getattr(self.db, slot, None) is self

    def _check_owner(self, cursor: sqlite3.Cursor) -> None:
        if (
            self.binding_id is None
            or not self.is_attached()
            or self._source_identity() != self.identity
        ):
            raise PermissionError("Notes source changed")
        row = cursor.execute(
            """SELECT 1 FROM note_sync_publish_bindings WHERE binding_id=? AND server_profile_id=?
               AND authenticated_principal_id=? AND dataset_id=? AND device_id=? AND source_dev=? AND source_ino=?""",
            (self.binding_id, *self.replica.scope, self.device_id, *self.identity),
        ).fetchone()
        if row is None:
            raise PermissionError("Notes publication binding changed")

    @staticmethod
    def _head_scope(head: sqlite3.Row) -> tuple[str, str, str]:
        return (
            head["server_profile_id"],
            head["authenticated_principal_id"],
            head["dataset_id"],
        )

    def _purge_fence(self, cursor: sqlite3.Cursor, object_id: str) -> str | None:
        if self.db._CURRENT_SCHEMA_VERSION < 95:
            return None
        from tldw_chatbook.Notes.notes_purge_store import wire_fence

        return wire_fence(cursor, self.replica.scope, object_id)

    def _wire_claimed(self, cursor: sqlite3.Cursor, object_id: str) -> bool:
        return bool(self._purge_fence(cursor, object_id)) or (
            cursor.execute(
                """SELECT 1 FROM note_sync_replica_heads WHERE server_profile_id=?
               AND authenticated_principal_id=? AND dataset_id=? AND object_id=?
               UNION ALL SELECT 1 FROM note_sync_publish_objects AS o
               JOIN note_sync_publish_bindings AS b USING(binding_id) WHERE b.server_profile_id=?
               AND b.authenticated_principal_id=? AND b.dataset_id=? AND o.object_id=? LIMIT 1""",
                (*self.replica.scope, object_id, *self.replica.scope, object_id),
            ).fetchone()
            is not None
        )

    def _claimed_object(
        self, cursor: sqlite3.Cursor, local_id: str
    ) -> sqlite3.Row | None:
        return cursor.execute(
            "SELECT * FROM note_sync_publish_objects WHERE local_note_id=?", (local_id,)
        ).fetchone()

    def _accepted_head(
        self, cursor: sqlite3.Cursor, local_id: str
    ) -> sqlite3.Row | None:
        return cursor.execute(
            "SELECT * FROM note_sync_replica_heads WHERE local_note_id=?", (local_id,)
        ).fetchone()

    def _reserve(self, cursor: sqlite3.Cursor, local_id: str, object_id: str) -> None:
        cursor.execute(
            "INSERT INTO note_sync_publish_objects (local_note_id,binding_id,object_id) VALUES(?,?,?)",
            (local_id, self.binding_id, object_id),
        )
        cursor.execute(
            "INSERT OR IGNORE INTO note_sync_replica_rows(local_note_id) VALUES(?)",
            (local_id,),
        )

    def stage_local_create(
        self,
        cursor: sqlite3.Cursor,
        *,
        local_note_id: str,
        object_id: str,
        expected_version: int,
    ) -> None:
        """Reserve an explicitly reviewed live row and queue its snapshot in the review transaction."""
        if (
            not cursor.connection.in_transaction
            or cursor.connection is not self.db.get_connection()
        ):
            raise ValueError(
                "Local adoption requires the active Notes owner transaction"
            )
        with self.provider.sync_client_for_principal(*self.replica.scope[:2]):
            self._check_owner(cursor)
            self.require_verified_local_source(cursor, local_note_id)
            row = cursor.execute(
                "SELECT * FROM notes WHERE id=? AND version=? AND deleted=0",
                (local_note_id, expected_version),
            ).fetchone()
            if (
                row is None
                or not object_id
                or self._wire_claimed(cursor, object_id)
                or self._accepted_head(cursor, local_note_id) is not None
                or self._claimed_object(cursor, local_note_id)
            ):
                raise ValueError("Local Notes adoption changed or is already claimed")
            self._reserve(cursor, local_note_id, object_id)
            self._append(cursor, row, "create")

    def capture(self, cursor: sqlite3.Cursor, note_id: str, operation: str) -> None:
        """Keep an immutable snapshot with an authorized local mutation. Incoming apply bypasses this writer."""
        if self.db._CURRENT_SCHEMA_VERSION >= 94:
            from tldw_chatbook.DB.notes_sync_capture import (
                capture_first_link_change,
            )

            if capture_first_link_change(
                cursor, str(self.path), note_id, operation, writer=self
            ):
                return
        if operation == "baseline":
            return
        # A switched account can still work locally. Any later edit after an untracked
        # version gap requires first-link reconciliation before its bytes can leave.
        with ExitStack() as source:
            try:
                source.enter_context(self.capture_source())
                self._check_owner(cursor)
            except (ValueError, PermissionError, FileNotFoundError):
                return
            self._capture_bound(cursor, note_id, operation)

    def first_link_purged(self, cursor: sqlite3.Cursor, local_note_id: str) -> bool:
        """Check local purge history before assigning any new portable identity."""
        if self.db._CURRENT_SCHEMA_VERSION < 94:
            return False
        from tldw_chatbook.Notes.notes_first_link_store import first_link_purged

        return bool(self._purge_fence(cursor, local_note_id)) or first_link_purged(
            cursor, self.replica.scope, local_note_id
        )

    def require_verified_local_source(
        self, cursor: sqlite3.Cursor, local_note_id: str
    ) -> None:
        """Refuse to release or disclose work whose authoring credential could not be verified."""
        if (
            self.db._CURRENT_SCHEMA_VERSION >= 94
            and cursor.execute(
                """SELECT 1 FROM note_sync_first_link_changes WHERE binding_id=? AND local_note_id=?
               AND operation='unverified' LIMIT 1""",
                (self.binding_id, local_note_id),
            ).fetchone()
        ):
            raise ValueError("note_source_unverified")

    def finish_review_capture(self, cursor: sqlite3.Cursor, local_note_id: str) -> None:
        """Release deferred local snapshots only in the transaction deciding their accepted identity."""
        if self.db._CURRENT_SCHEMA_VERSION >= 94:
            self.require_verified_local_source(cursor, local_note_id)
            cursor.execute(
                "DELETE FROM note_sync_first_link_changes WHERE binding_id=? AND local_note_id=?",
                (self.binding_id, local_note_id),
            )

    def _capture_bound(
        self,
        cursor: sqlite3.Cursor,
        note_id: str,
        operation: str,
        *,
        defer_invalid_create: bool = False,
    ) -> None:
        from tldw_chatbook.DB.notes_sync_capture import journal_first_link_change, note_sync_contents
        from tldw_chatbook.Notes.notes_first_link_store import first_link_purged

        if self.db._CURRENT_SCHEMA_VERSION >= 94 and first_link_purged(cursor, self.replica.scope, note_id):
            return
        note = cursor.execute("SELECT * FROM notes WHERE id=?", (note_id,)).fetchone()
        obj = self._claimed_object(cursor, note_id)
        head = self._accepted_head(cursor, note_id)
        if obj is None:
            if operation == "create":
                if head is not None or self._wire_claimed(cursor, note_id):
                    return
                if defer_invalid_create and not is_valid_notes_note_payload(
                    note_sync_contents(note)
                ):
                    journal_first_link_change(cursor, self.binding_id, note_id, operation)
                    return
                self._reserve(cursor, note_id, note_id)
            else:
                if head is None or self._head_scope(head) != self.replica.scope:
                    return
                if not self._witness(cursor, note_id):
                    return
                self._reserve(cursor, note_id, head["object_id"])
        elif (
            obj["purged"]
            or obj["binding_id"] != self.binding_id
            or not self._witness(cursor, note_id)
        ):
            return
        self._append(cursor, note, operation)

    @staticmethod
    def _witness(cursor: sqlite3.Cursor, local_id: str) -> bool:
        return (
            cursor.execute(
                "SELECT 1 FROM note_sync_replica_rows WHERE local_note_id=?",
                (local_id,),
            ).fetchone()
            is not None
        )

    def _append(
        self, cursor: sqlite3.Cursor, note: sqlite3.Row, operation: str
    ) -> None:
        self._append_snapshot(
            cursor,
            note["id"],
            note["version"],
            operation,
            {
                k: note[k]
                for k in ("title", "content", "conversation_id", "message_id")
                if note[k] is not None
            },
        )

    def _append_snapshot(
        self,
        cursor: sqlite3.Cursor,
        note_id: str,
        local_version: int,
        operation: str,
        payload: dict,
    ) -> None:
        if operation == "trash":
            payload = {"reason": "user_deleted"}
        wire = self._claimed_object(cursor, note_id)
        fence = self._purge_fence(cursor, wire["object_id"]) if wire is not None else None
        if fence == "purged":
            return
        reason = "note_purge_pending" if fence == "pending" else None
        if operation != "trash" and reason is None:
            if not is_valid_notes_note_payload(payload):
                reason = "unsupported_note_payload"
            elif self.replica.note_link_mapping_required(
                cursor, payload["content"], from_server=False
            ):
                reason = "note_link_mapping_required"
        if self.db._CURRENT_SCHEMA_VERSION >= 96:
            seq = reserve_device_sequence(cursor, (*self.replica.scope, self.device_id))
            cursor.execute(
                "UPDATE note_sync_publish_bindings SET last_sequence=? WHERE binding_id=?",
                (seq, self.binding_id),
            )
        else:
            seq = cursor.execute(
                "UPDATE note_sync_publish_bindings SET last_sequence=last_sequence+1 WHERE binding_id=? RETURNING last_sequence",
                (self.binding_id,),
            ).fetchone()[0]
        cursor.execute(
            """INSERT INTO note_sync_publish_intents(binding_id,client_sequence,local_note_id,
            local_version,operation,payload_json,blocked_reason) VALUES (?,?,?,?,?,?,?)""",
            (
                self.binding_id,
                seq,
                note_id,
                local_version,
                operation,
                json.dumps(payload),
                reason,
            ),
        )

    def _next(self, cursor: sqlite3.Cursor) -> sqlite3.Row | None:
        return cursor.execute(
            """SELECT i.*,o.object_id FROM note_sync_publish_intents i
            JOIN note_sync_publish_objects o USING(local_note_id,binding_id)
            WHERE i.binding_id=? AND i.blocked_reason IS NULL AND o.purged=0
            AND NOT EXISTS (SELECT 1 FROM note_sync_publish_intents earlier WHERE earlier.local_note_id=i.local_note_id
                            AND earlier.local_version<i.local_version)
            ORDER BY i.client_sequence LIMIT 1""",
            (self.binding_id,),
        ).fetchone()

    def _prepare(
        self, cursor: sqlite3.Cursor, item: sqlite3.Row
    ) -> SyncV2PushRequest | None:
        from tldw_chatbook.tldw_api import SyncV2PushRequest

        local_id = item["local_note_id"]
        head = self._accepted_head(cursor, local_id)
        is_create = item["operation"] == "create"
        note = cursor.execute(
            "SELECT version FROM notes WHERE id=?", (local_id,)
        ).fetchone()
        if (
            note is None
            or note["version"] < item["local_version"]
            or not self._witness(cursor, local_id)
            or (head is None) != is_create
            or (
                head is not None
                and (
                    head["synced_local_version"] != item["local_version"] - 1
                    or head["object_id"] != item["object_id"]
                    or self._head_scope(head) != self.replica.scope
                    or bool(head["deleted"]) != (item["operation"] == "restore")
                )
            )
        ):
            self._block(cursor, item, "note_owner_diverged")
            return None
        try:
            payload = json.loads(item["payload_json"])
        except ValueError:
            payload = None
        trash = item["operation"] == "trash"
        if not isinstance(payload, dict) or (
            payload != {"reason": "user_deleted"}
            if trash
            else not is_valid_notes_note_payload(payload)
        ):
            self._block(cursor, item, "unsupported_note_payload")
            return None
        conversation, message = (
            payload.get("conversation_id"),
            payload.get("message_id"),
        )
        if conversation is not None or message is not None:
            proof = self.replica.dependencies_present
            if proof is None or not proof(
                cursor, self.replica.scope, conversation, message
            ):
                return None
        base = (
            MirrorRecord(
                head["object_revision"], head["object_hash"], head["server_cursor"]
            )
            if head is not None
            else None
        )
        env = SyncEnvelopeBuilder.build_canonical_note(
            dataset_id=self.replica.dataset_id,
            device_id=self.device_id,
            adapter_version=1,
            note_id=item["object_id"],
            operation="tombstone" if trash else "upsert",
            payload=payload,
            deleted=trash,
            base=base,
            restore_intent=item["operation"] == "restore",
        )
        env.client_sequence = item["client_sequence"]
        req = SyncV2PushRequest(
            dataset_id=self.replica.dataset_id,
            device_id=self.device_id,
            envelopes=[env],
            idempotency_key=env.client_envelope_id,
        )
        if item["request_json"] is not None:
            # A stored request is never authority to change the object or destination.
            # Compare typed content so a serializer formatting change cannot strand a retry.
            try:
                retained = SyncV2PushRequest.model_validate_json(item["request_json"])
            except ValueError:
                self._block(cursor, item, "note_request_mismatch")
                return None
            if req != retained:
                self._block(cursor, item, "note_request_mismatch")
                return None
            return retained
        cursor.execute(
            "UPDATE note_sync_publish_intents SET request_json=? WHERE binding_id=? AND client_sequence=?",
            (req.model_dump_json(), self.binding_id, item["client_sequence"]),
        )
        return req

    def _block(self, cursor: sqlite3.Cursor, item: sqlite3.Row, reason: str) -> None:
        cursor.execute(
            "UPDATE note_sync_publish_intents SET blocked_reason=? WHERE binding_id=? AND client_sequence=?",
            (reason, self.binding_id, item["client_sequence"]),
        )

    def _first_link_holds_push(self, cursor: sqlite3.Cursor) -> bool:
        if self.db._CURRENT_SCHEMA_VERSION < 94:
            return False
        return (
            cursor.execute(
                "SELECT 1 FROM note_sync_first_links WHERE binding_id<>? OR phase NOT IN ('publish','complete')",
                (self.binding_id,),
            ).fetchone()
            is not None
        )

    async def push_next(self, *, check_scope: Callable[[], None] | None = None) -> str:
        """Attempt one exact request. A transport failure keeps the prepared request for retry."""
        from tldw_chatbook.Backup_Recovery.activation import execution_scope
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        if self.deletion_recovery_only:
            raise PermissionError("Restored Notes deletion recovery cannot publish content")
        if self.check_local_authority is not None and check_scope is None:
            raise PermissionError("Database Notes publication requires an admitted manual run")
        with (
            acquire_storage(self.path) as lease,
            execution_scope(
                ("config", "runtime.sync_state", "db.chachanotes.primary"),
                self.path,
                retained=lease,
            ) as allowed,
        ):
            if not allowed or not self.publication_allowed():
                raise PermissionError("Notes publication is not active")
            self._source_identity()
            if self.db.get_connection().in_transaction:
                raise RuntimeError("Notes publication requires its own commit boundary")
            with (
                self.db.transaction(immediate=True) as cursor,
                self.provider.sync_client_for_principal(*self.replica.scope[:2]),
            ):
                self._check_owner(cursor)
                if check_scope is not None:
                    check_scope()
                if self._first_link_holds_push(cursor):
                    return "blocked"
                item = self._next(cursor)
                if item is None:
                    held = cursor.execute(
                        "SELECT 1 FROM note_sync_publish_intents WHERE binding_id=? LIMIT 1",
                        (self.binding_id,),
                    ).fetchone()
                    return "blocked" if held else "idle"
                request = self._prepare(cursor, item)
            if request is None:
                return "blocked"
            # Revalidate the source, readiness, and exact retained mutation at the
            # actual handoff, including each subsequent attempt after a timeout.
            with self.provider.sync_client_for_principal(
                *self.replica.scope[:2]
            ) as client:
                lease.execution_context(self.path)
                if (
                    not self.publication_allowed()
                    or self._source_identity() != self.identity
                ):
                    raise PermissionError("Notes publication authority changed")
                with self.db.transaction() as cursor:
                    self._check_owner(cursor)
                    if check_scope is not None:
                        check_scope()
                    if self._first_link_holds_push(cursor) or self._purge_fence(cursor, item["object_id"]):
                        return "blocked"
                    current = cursor.execute(
                        """SELECT 1 FROM note_sync_publish_intents AS i
                           JOIN note_sync_publish_objects AS o USING(binding_id,local_note_id)
                           JOIN note_sync_replica_rows AS r USING(local_note_id)
                           JOIN notes AS n ON n.id=i.local_note_id
                           WHERE i.binding_id=? AND i.client_sequence=? AND i.request_json=?
                             AND i.blocked_reason IS NULL AND o.purged=0""",
                        (
                            self.binding_id,
                            item["client_sequence"],
                            item["request_json"] or request.model_dump_json(),
                        ),
                    ).fetchone()
                if current is None:
                    return "blocked"
                response = await client.push_sync_v2_envelopes(request)
            # The authenticated context rechecks its credential before we can record a reply.
            lease.execution_context(self.path)
            if (
                not self.publication_allowed()
                or self._source_identity() != self.identity
            ):
                raise PermissionError("Notes publication authority changed")
            with (
                self.db.transaction(immediate=True) as cursor,
                self.provider.sync_client_for_principal(*self.replica.scope[:2]),
            ):
                self._check_owner(cursor)
                if check_scope is not None:
                    check_scope()
                if self._first_link_holds_push(cursor):
                    return "blocked"
                return self._acknowledge(cursor, item, request, response)

    def _acknowledge(
        self,
        cursor: sqlite3.Cursor,
        item: sqlite3.Row,
        request: SyncV2PushRequest,
        response: SyncV2PushResponse,
    ) -> str:
        env = request.envelopes[0]
        if self._purge_fence(cursor, env.object_id):
            return "blocked"
        retained = cursor.execute(
            "SELECT * FROM note_sync_publish_intents WHERE binding_id=? AND client_sequence=?",
            (self.binding_id, item["client_sequence"]),
        ).fetchone()
        if retained is not None and (
            retained["request_json"]
            != (item["request_json"] or request.model_dump_json())
            or retained["blocked_reason"]
        ):
            return "blocked"
        if response.dataset_id != self.replica.dataset_id:
            return "blocked"
        ack_items = [*response.accepted, *response.idempotent]
        if response.conflicts or response.rejected or response.apply_errors:
            if (
                not ack_items
                and not response.conflicts
                and not response.apply_errors
                and len(response.rejected) == 1
            ):
                refusal = response.rejected[0]
                if refusal.client_envelope_id == env.client_envelope_id:
                    if refusal.error_code in {
                        "quota_exceeded",
                        "sync_quota_exceeded",
                        "payload_too_large",
                    }:
                        return "quota_exceeded"
                    if refusal.error_code in {"permission_denied", "forbidden"}:
                        return "permission_denied"
                    if refusal.error_code in {
                        "device_revoked",
                        "device_not_registered",
                    }:
                        return "device_revoked"
            if (
                not ack_items
                and len(response.conflicts) == 1
                and not response.rejected
                and not response.apply_errors
            ):
                conflict = response.conflicts[0]
                if (
                    conflict.client_envelope_id == env.client_envelope_id
                    and conflict.domain == env.domain
                    and conflict.entity_id == env.object_id
                    and conflict.conflict_id
                    and conflict.server_sequence
                ):
                    self._block(cursor, item, "note_server_conflict")
            if not ack_items and any(
                i.client_envelope_id == env.client_envelope_id and not i.retryable
                for i in response.rejected
            ):
                self._block(cursor, item, "note_server_rejected")
            return "blocked"
        if len(ack_items) != 1:
            return "blocked"
        ack = ack_items[0]
        if (
            ack.client_envelope_id != env.client_envelope_id
            or ack.object_id != env.object_id
            or ack.domain not in {None, env.domain}
            or ack.apply_status != "applied"
            or not ack.server_cursor
            or ack.object_revision != env.object_revision
            or ack.server_cursor <= (env.base_server_cursor or 0)
        ):
            return "blocked"
        accepted = env.model_copy(
            update={"server_cursor": ack.server_cursor, "apply_status": "applied"}
        )
        if retained is None:
            receipt = cursor.execute(
                """SELECT envelope_fingerprint FROM note_sync_replica_receipts WHERE server_profile_id=?
                   AND authenticated_principal_id=? AND dataset_id=? AND client_envelope_id=?""",
                (*self.replica.scope, env.client_envelope_id),
            ).fetchone()
            if receipt and receipt[
                "envelope_fingerprint"
            ] == self.replica._receipt_fingerprint(accepted):
                return "accepted"
            return "blocked"
        return self._finish_accepted(cursor, item, accepted)

    def _finish_accepted(
        self, cursor: sqlite3.Cursor, item: sqlite3.Row, accepted: SyncV2Envelope
    ) -> str:
        """Acknowledge this exact local version while retaining newer queued mutations."""
        head = self._accepted_head(cursor, item["local_note_id"])
        if not self.replica._follows_head(accepted, head) or not self._witness(
            cursor, item["local_note_id"]
        ):
            return "blocked"
        self.replica._record_accepted(
            cursor, accepted, item["local_note_id"], item["local_version"]
        )
        cursor.execute(
            "DELETE FROM note_sync_publish_intents WHERE binding_id=? AND client_sequence=?",
            (self.binding_id, item["client_sequence"]),
        )
        return "accepted"
