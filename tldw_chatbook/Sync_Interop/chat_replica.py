"""One authenticated personal Chat library, with transactional capture and replay."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING

from tldw_chatbook.DB.chachanotes_chat_capture import physical_identity, remember_writer
from tldw_chatbook.Sync_Interop.chat_capture import (
    CONVERSATION,
    MESSAGE,
    ChatSyncHold,
    fill_intent,
    native_row,
    snapshot,
)
from tldw_chatbook.Sync_Interop.chat_wire import (
    is_identifier,
    receipt_fingerprint,
    require_predecessor,
    validate_envelope,
    validate_origin,
)
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.Sync_Interop.native_review import Decision, NativeReview
from tldw_chatbook.tldw_api import SyncV2Envelope, SyncV2PushRequest, SyncV2PushResponse

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


def _head(cursor: sqlite3.Cursor, domain: str, key: str) -> sqlite3.Row | None:
    return cursor.execute(
        "SELECT * FROM chat_sync_heads WHERE domain=? AND object_id=?", (domain, key)
    ).fetchone()


def _exclude_local_intents(cursor: sqlite3.Cursor, intent_id: int | None = None) -> bool:
    """Leave unclaimed workspace rows to Research Chat, including old inventory holds.

    A request sent to a named agent never syncs (ADR-137), so it holds nothing.
    Preserve frozen requests and acknowledged global identities for scope-change review.
    """
    # The single-intent trigger path must use the primary key, even during a large first link.
    cursor.execute(
        """DELETE FROM chat_sync_intents WHERE intent_id IN (
            SELECT i.intent_id FROM chat_sync_intents i
            LEFT JOIN messages m ON i.domain='chat.message' AND m.id=i.object_id
            JOIN conversations c ON c.id=CASE WHEN i.domain='chat.message'
                THEN m.conversation_id ELSE i.object_id END
            WHERE i.intent_id BETWEEN COALESCE(?1, 0)
                  AND COALESCE(?1, (SELECT max(intent_id) FROM chat_sync_intents))
              AND i.request_json IS NULL AND (
                CASE WHEN json_valid(m.metadata_json)
                  THEN json_extract(m.metadata_json,'$.origin') END='queued_delegation'
                OR c.scope_type='workspace' AND c.workspace_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM chat_sync_heads h WHERE h.domain=i.domain AND h.object_id=i.object_id
                UNION ALL SELECT 1 FROM chat_sync_heads h WHERE h.domain='chat.conversation'
                  AND h.object_id=c.id)))""",
        (intent_id,),
    )
    return cursor.rowcount > 0


class ChatReplicaOwner:
    """Own one physical product database, its immutable requests and accepted heads."""

    def __init__(
        self,
        db: CharactersRAGDB,
        *,
        server_profile_id: str,
        authenticated_principal_id: str,
        dataset_id: str,
        device_id: str,
        check_scope: Callable[[], None] | None = None,
        server_owner_user_id: str | None = None,
        include_attachments: bool = False,
    ) -> None:
        self.db = db
        self.scope = (
            server_profile_id,
            authenticated_principal_id,
            dataset_id,
            device_id,
        )
        if not all(is_identifier(value) for value in self.scope) or db.is_memory_db:
            raise ValueError(
                "Chat requires a file-backed source and an authenticated device"
            )
        self.include_attachments = include_attachments
        self.dataset_id = dataset_id
        self.device_id = device_id
        self.check_scope = check_scope
        self.server_owner = server_owner_user_id or authenticated_principal_id
        self.identity = physical_identity(db.db_path_str)

    def bind(self) -> None:
        """Enroll an unclaimed file or reattach its previously authorized runtime."""
        if self.check_scope is not None:
            self.check_scope()
        with self.db.transaction(immediate=True) as cursor:
            cursor.execute(
                """INSERT OR IGNORE INTO chat_sync_binding(singleton,server_profile_id,
                   authenticated_principal_id,dataset_id,device_id,source_dev,source_ino)
                   VALUES(1,?,?,?,?,?,?)""",
                (*self.scope, *self.identity),
            )
            self.check_authority(cursor)
            _exclude_local_intents(cursor)
        self.db._chat_replica = self
        remember_writer(self)

    def capture_intent(self, cursor: sqlite3.Cursor, intent_id: int) -> None:
        """Freeze an authenticated native mutation within its original transaction."""
        if not _exclude_local_intents(cursor, intent_id):
            fill_intent(cursor, intent_id, include_attachments=self.include_attachments)

    def check_authority(self, cursor: sqlite3.Cursor) -> None:
        if self.check_scope is not None:
            self.check_scope()
        row = cursor.execute(
            """SELECT server_profile_id,authenticated_principal_id,dataset_id,device_id,
               source_dev,source_ino FROM chat_sync_binding WHERE singleton=1"""
        ).fetchone()
        if (
            row is None
            or tuple(row) != (*self.scope, *self.identity)
            or physical_identity(self.db.db_path_str) != self.identity
        ):
            raise ChatSyncHold("chat_source_changed")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Cursor]:
        if physical_identity(self.db.db_path_str) != self.identity:
            raise ChatSyncHold("chat_source_changed")
        if self.db.get_connection().in_transaction:
            raise RuntimeError("A Chat sync operation must own its commit boundary")
        with self.db.transaction(immediate=True) as cursor:
            self.check_authority(cursor)
            yield cursor
            self.check_authority(cursor)

    def scan_page(self, limit: int = 100) -> bool:
        """Inventory one keyset page. Concurrent native edits already have source intents."""
        if type(limit) is not int or not 0 < limit <= 1000:
            raise ValueError("Chat inventory page size must be between 1 and 1000")
        with self._transaction() as cursor:
            phase, after = cursor.execute(
                "SELECT scan_phase,scan_after FROM chat_sync_binding"
            ).fetchone()
            if phase == "complete":
                return True
            query = (
                "SELECT rowid,id,version FROM conversations WHERE rowid>? AND deleted=0 ORDER BY rowid LIMIT ?"
                if phase == CONVERSATION
                else "SELECT rowid,id,version FROM messages WHERE rowid>? AND deleted=0 ORDER BY rowid LIMIT ?"
            )
            rows = cursor.execute(query, (after, limit)).fetchall()
            for position, key, version in rows:
                cursor.execute(
                    """INSERT INTO chat_sync_intents(domain,object_id,local_version,operation)
                       SELECT ?,?,?,? WHERE NOT EXISTS(
                         SELECT 1 FROM chat_sync_intents WHERE domain=? AND object_id=?
                         UNION ALL SELECT 1 FROM chat_sync_heads WHERE domain=? AND object_id=?)""",
                    (
                        phase,
                        key,
                        version,
                        "upsert" if phase == CONVERSATION else "append",
                        phase,
                        key,
                        phase,
                        key,
                    ),
                )
                after = position
            if len(rows) < limit:
                phase = MESSAGE if phase == CONVERSATION else "complete"
                after = 0
            cursor.execute(
                "UPDATE chat_sync_binding SET scan_phase=?,scan_after=?", (phase, after)
            )
            return phase == "complete"

    @staticmethod
    def _deps(
        cursor: sqlite3.Cursor,
        payload: dict,
        *,
        tombstone: bool = False,
        at_cursor: int | None = None,
    ) -> None:
        conv = payload.get("conversation_id")
        if not conv:
            return
        if not (head := _head(cursor, CONVERSATION, conv)) or (
            head["deleted"] and not tombstone
        ):
            raise ChatSyncHold("chat_parent_conversation_unavailable")
        conv_row = native_row(cursor, CONVERSATION, conv)
        if conv_row is None or conv_row["deleted"] and not tombstone:
            raise ChatSyncHold("chat_parent_conversation_unavailable")
        parent_id = payload.get("parent_message_id")
        if cursor.execute(
            """SELECT 1 FROM chat_sync_review_holds WHERE
               ((domain='chat.conversation' AND object_id=?) OR (domain='chat.message' AND object_id=?))
               AND (? IS NULL OR server_cursor<=?) LIMIT 1""",
            (conv, parent_id, at_cursor, at_cursor),
        ).fetchone():
            raise ChatSyncHold("chat_parent_needs_review")
        if parent_id:
            parent = _head(cursor, MESSAGE, parent_id)
            parent_row = native_row(cursor, MESSAGE, parent_id)
            if (
                parent is None
                or parent_row is None
                or parent_row["conversation_id"] != conv
                or parent["deleted"]
                or parent_row["deleted"]
            ):
                raise ChatSyncHold("chat_parent_message_unavailable")

    def _native_hash(
        self, cursor: sqlite3.Cursor, domain: str, row: sqlite3.Row | None
    ) -> str | None:
        if row is None:
            return None
        return canonical_payload_hash(
            snapshot(cursor, domain, row, include_attachments=self.include_attachments)
        )

    def _prepare(
        self,
        cursor: sqlite3.Cursor,
        item: sqlite3.Row,
        reserve_sequence: Callable[[sqlite3.Cursor], int],
        max_blob_bytes: int | None,
    ) -> SyncV2PushRequest | None:
        if item["hold_code"]:
            raise ChatSyncHold(item["hold_code"])
        domain, key = item["domain"], item["object_id"]
        payload = json.loads(item["payload_json"])
        tombstone = item["operation"] == "tombstone"
        family = key if domain == CONVERSATION else payload.get("conversation_id")
        if cursor.execute(
            """SELECT 1 FROM chat_sync_review_holds WHERE (domain=? AND object_id=?)
               OR conversation_id=? LIMIT 1""",
            (domain, key, family),
        ).fetchone():
            raise ChatSyncHold("chat_tree_needs_review")
        if (
            tombstone
            and domain == MESSAGE
            and cursor.execute(
                "SELECT 1 FROM chat_sync_undo_items WHERE message_id=? AND tombstone_version=?",
                (key, item["local_version"]),
            ).fetchone()
        ):
            raise ChatSyncHold("chat_undo_open")
        row = native_row(cursor, domain, key)
        if row is None:
            raise ChatSyncHold("chat_native_removed")
        # Attachments and Canvas can be added by the same native transaction
        # after the primary row trigger. Never send a deceptively complete item.
        frozen = item["request_json"] is not None
        if not frozen:
            snapshot(cursor, domain, row, include_attachments=self.include_attachments)
            self._deps(cursor, payload, tombstone=tombstone)
        head = _head(cursor, domain, key)
        if head and head["local_version"] is None:
            raise ChatSyncHold("chat_identity_collision")
        if head and not tombstone and not frozen:
            if (
                not head["deleted"]
                and canonical_payload_hash(payload) == head["local_hash"]
            ):
                cursor.execute(
                    "DELETE FROM chat_sync_intents WHERE intent_id=?",
                    (item["intent_id"],),
                )
                cursor.execute(
                    "UPDATE chat_sync_heads SET local_version=? WHERE domain=? AND object_id=?",
                    (item["local_version"], domain, key),
                )
                return None
            if domain == MESSAGE:
                raise ChatSyncHold("chat_immutable_message_changed")
        if head is None and tombstone:
            raise ChatSyncHold("chat_unadopted_deletion")
        wire_version = 2 if "attachments" in payload else 1
        if wire_version == 2 and not self.include_attachments:
            raise ChatSyncHold("chat_attachment_dependency")
        if max_blob_bytes is not None and any(
            f["size_bytes"] > max_blob_bytes for f in payload.get("attachments", ())
        ):
            raise ChatSyncHold("chat_attachment_limit")
        sequence = item["client_sequence"] if frozen else reserve_sequence(cursor)
        if type(sequence) is not int or sequence < 1:
            if frozen:
                raise ChatSyncHold("chat_request_mismatch")
            raise ValueError(
                "An enrolled Chat request needs a positive client sequence"
            )
        token = canonical_payload_hash(
            {
                "scope": self.scope,
                "intent": item["intent_id"],
                "domain": domain,
                "id": key,
                "version": item["local_version"],
                "payload": payload,
            }
        )
        env = SyncV2Envelope(
            dataset_id=self.dataset_id,
            device_id=self.device_id,
            domain=domain,
            schema_version=wire_version,
            adapter_version=wire_version,
            object_id=key,
            parent_id=payload.get("conversation_id"),
            operation=item["operation"],
            deleted=tombstone,
            client_envelope_id=token,
            stable_key=token,
            client_sequence=sequence,
            object_revision=head["object_revision"] + 1 if head else 1,
            base_object_revision=head["object_revision"] if head else None,
            base_server_cursor=head["server_cursor"] if head else None,
            base_object_hash=head["object_hash"] if head else None,
            payload=payload,
            payload_hash=canonical_payload_hash(payload),
            encryption_policy="server_trusted_v1",
            encryption_metadata={"policy": "server_trusted_v1"},
        )
        request = SyncV2PushRequest(
            dataset_id=self.dataset_id,
            device_id=self.device_id,
            idempotency_key=token,
            envelopes=[env],
        )
        if frozen:
            try:
                stored = SyncV2PushRequest.model_validate_json(item["request_json"])
            except ValueError:
                raise ChatSyncHold("chat_request_mismatch") from None
            if stored != request:
                raise ChatSyncHold("chat_request_mismatch")
            return stored
        cursor.execute(
            "UPDATE chat_sync_intents SET request_json=?,client_sequence=? WHERE intent_id=?",
            (request.model_dump_json(), sequence, item["intent_id"]),
        )
        return request

    def next_request(
        self,
        reserve_sequence: Callable[[sqlite3.Cursor], int],
        max_blob_bytes: int | None = None,
    ) -> SyncV2PushRequest | None:
        """Prepare an independent ready change or report the earliest remaining hold."""
        reason = None
        with self._transaction() as cursor:
            if self.include_attachments:
                # Consent may follow a text-only enrollment. Re-capture only a
                # previously authorized hold whose exact native version survives.
                held = cursor.execute(
                    """SELECT max(i.intent_id) FROM chat_sync_intents i JOIN messages m ON m.id=i.object_id
                       WHERE i.domain=? AND i.hold_code='chat_attachment_dependency'
                       AND i.local_version=m.version AND i.request_json IS NULL
                       GROUP BY i.object_id,i.operation ORDER BY max(i.intent_id) LIMIT 100""",
                    (MESSAGE,),
                ).fetchall()
                for (intent_id,) in held:
                    fill_intent(cursor, intent_id, include_attachments=True)
            after = 0
            while True:
                item = cursor.execute(
                    """SELECT * FROM chat_sync_intents AS i WHERE intent_id>? AND hold_code IS NULL AND NOT EXISTS
                       (SELECT 1 FROM chat_sync_intents AS p WHERE p.domain=i.domain AND
                        p.object_id=i.object_id AND p.intent_id<i.intent_id)
                       ORDER BY intent_id LIMIT 1""",
                    (after,),
                ).fetchone()
                if item is None:
                    break
                after = item["intent_id"]
                try:
                    request = self._prepare(
                        cursor, item, reserve_sequence, max_blob_bytes
                    )
                except ChatSyncHold as exc:
                    reason = reason or exc.code
                    continue
                if request is not None:
                    return request
            if reason is None:
                blocked = cursor.execute(
                    "SELECT hold_code FROM chat_sync_intents WHERE hold_code IS NOT NULL ORDER BY intent_id LIMIT 1"
                ).fetchone()
                reason = blocked[0] if blocked is not None else None
        if reason:
            raise ChatSyncHold(reason)
        return None

    def outgoing_attachments(self, request: SyncV2PushRequest) -> tuple[bytes, ...]:
        """Read the immutable source bytes for this scoped frozen mutation."""
        from .chat_attachments import verify_bytes

        if not self.include_attachments or (request.dataset_id, request.device_id) != (
            self.dataset_id,
            self.device_id,
        ):
            raise ChatSyncHold("chat_attachment_dependency")
        with self._transaction() as cursor:
            item = cursor.execute(
                "SELECT intent_id FROM chat_sync_intents WHERE domain=? AND object_id=? AND request_json=?",
                (MESSAGE, request.envelopes[0].object_id, request.model_dump_json()),
            ).fetchone()
            if item is None:
                raise ChatSyncHold("chat_request_mismatch")
            contents = tuple(
                row[0]
                for row in cursor.execute(
                    "SELECT data FROM chat_sync_intent_attachments WHERE intent_id=? ORDER BY position",
                    (item[0],),
                )
            )
            verify_bytes(request.envelopes[0].payload["attachments"], contents)
            return contents

    def last_published(self) -> tuple[int, str] | None:
        """Return the highest witnessed home acknowledgement of a local Chat write."""
        with self._transaction() as cursor:
            witness = cursor.execute(
                """SELECT b.last_published_cursor,r.client_envelope_id FROM chat_sync_binding AS b
                   LEFT JOIN chat_sync_receipts AS r ON r.server_cursor=b.last_published_cursor"""
            ).fetchone()
            if witness[0] is None:
                return None
            if witness[1] is None:
                raise ChatSyncHold("chat_receipt_mismatch")
            return tuple(witness)

    def first_hold(self) -> tuple[int, str] | None:
        """Return the first unresolved remote cursor and a content-free review reason."""
        with self._transaction() as cursor:
            row = cursor.execute(
                "SELECT server_cursor,reason FROM chat_sync_review_holds ORDER BY server_cursor LIMIT 1"
            ).fetchone()
            return tuple(row) if row is not None else None

    def hold_incoming(self, event: SyncV2Envelope, reason: str) -> None:
        """Keep the earliest held change per object, without retaining remote content."""
        validate_origin(event, self.server_owner)
        if (
            event.dataset_id != self.dataset_id
            or event.domain not in (CONVERSATION, MESSAGE)
            or not is_identifier(event.object_id)
            or event.object_id != event.entity_id
            or not is_identifier(event.client_envelope_id)
            or not is_identifier(event.device_id)
            or event.device_id == self.device_id
            or not event.server_cursor
            or event.apply_status != "applied"
            or re.fullmatch(r"[a-z][a-z0-9_]{1,79}", reason) is None
        ):
            raise ChatSyncHold("chat_invalid_review")
        with self._transaction() as cursor:
            if self._replayed(cursor, event):
                return
            family = event.object_id
            if event.domain == MESSAGE:
                row = native_row(cursor, MESSAGE, event.object_id)
                family = row["conversation_id"] if row is not None else event.parent_id
                if not is_identifier(family):
                    family = None
            fingerprint = receipt_fingerprint(event)
            existing = cursor.execute(
                "SELECT fingerprint FROM chat_sync_review_holds WHERE server_cursor=?",
                (event.server_cursor,),
            ).fetchone()
            if existing is not None and existing[0] != fingerprint:
                raise ChatSyncHold("chat_receipt_mismatch")
            cursor.execute(
                """INSERT INTO chat_sync_review_holds(domain,object_id,conversation_id,server_cursor,reason,fingerprint)
                   VALUES(?,?,?,?,?,?) ON CONFLICT(domain,object_id) DO UPDATE SET
                   conversation_id=excluded.conversation_id,server_cursor=excluded.server_cursor,
                   reason=excluded.reason,fingerprint=excluded.fingerprint
                   WHERE excluded.server_cursor<chat_sync_review_holds.server_cursor""",
                (
                    event.domain,
                    event.object_id,
                    family,
                    event.server_cursor,
                    reason,
                    fingerprint,
                ),
            )

    @staticmethod
    def _replayed(cursor: sqlite3.Cursor, env: SyncV2Envelope) -> bool:
        row = cursor.execute(
            """SELECT fingerprint FROM chat_sync_receipts WHERE server_cursor=? OR client_envelope_id=?
               OR (domain=? AND object_id=? AND object_revision=?)""",
            (
                env.server_cursor,
                env.client_envelope_id,
                env.domain,
                env.object_id,
                env.object_revision,
            ),
        ).fetchone()
        if row is not None and row[0] != receipt_fingerprint(env):
            raise ChatSyncHold("chat_receipt_mismatch")
        return row is not None

    @staticmethod
    def _accept(
        cursor: sqlite3.Cursor,
        env: SyncV2Envelope,
        version: int | None,
        local_hash: str | None,
    ) -> None:
        cursor.execute(
            """INSERT INTO chat_sync_heads(domain,object_id,object_revision,server_cursor,
               object_hash,local_version,local_hash,deleted) VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(domain,object_id) DO UPDATE SET object_revision=excluded.object_revision,
               server_cursor=excluded.server_cursor,object_hash=excluded.object_hash,
               local_version=excluded.local_version,local_hash=excluded.local_hash,deleted=excluded.deleted""",
            (
                env.domain,
                env.object_id,
                env.object_revision,
                env.server_cursor,
                env.payload_hash,
                version,
                local_hash,
                int(env.deleted),
            ),
        )
        cursor.execute(
            """INSERT INTO chat_sync_receipts(server_cursor,client_envelope_id,domain,object_id,
               object_revision,fingerprint) VALUES(?,?,?,?,?,?)""",
            (
                env.server_cursor,
                env.client_envelope_id,
                env.domain,
                env.object_id,
                env.object_revision,
                receipt_fingerprint(env),
            ),
        )

    def acknowledge(
        self, request: SyncV2PushRequest, response: SyncV2PushResponse
    ) -> None:
        """Accept only the applied receipt for this exact frozen mutation and native version."""
        entries = [*response.accepted, *response.idempotent]
        if (
            len(request.envelopes) != 1
            or request.dataset_id != self.dataset_id
            or request.device_id != self.device_id
            or response.dataset_id != self.dataset_id
        ):
            raise ChatSyncHold("chat_push_unconfirmed")
        if response.rejected or response.conflicts or response.apply_errors:
            env = request.envelopes[0]
            refusal = (*response.rejected, *response.conflicts)
            if (
                len(refusal) == 1
                and not entries
                and not response.apply_errors
                and refusal[0].client_envelope_id == env.client_envelope_id
                and (
                    response.rejected
                    and not response.rejected[0].retryable
                    or response.conflicts
                    and response.conflicts[0].domain == env.domain
                    and response.conflicts[0].entity_id == env.object_id
                )
            ):
                code = (
                    "chat_server_conflict"
                    if response.conflicts
                    else "chat_server_rejected"
                )
                with self._transaction() as cursor:
                    cursor.execute(
                        """UPDATE chat_sync_intents SET hold_code=? WHERE domain=? AND
                           object_id=? AND request_json=?""",
                        (code, env.domain, env.object_id, request.model_dump_json()),
                    )
                raise ChatSyncHold(code)
            raise ChatSyncHold("chat_push_unconfirmed")
        if len(entries) != 1:
            raise ChatSyncHold("chat_ack_mismatch")
        env, ack = request.envelopes[0], entries[0]
        if (
            ack.client_envelope_id != env.client_envelope_id
            or ack.object_id != env.object_id
            or ack.domain not in (None, env.domain)
            or ack.object_revision != env.object_revision
            or not ack.server_cursor
            or ack.apply_status != "applied"
        ):
            raise ChatSyncHold("chat_ack_mismatch")
        applied = env.model_copy(
            update={"server_cursor": ack.server_cursor, "apply_status": "applied"}
        )
        validate_envelope(applied, self.dataset_id, self.server_owner)
        with self._transaction() as cursor:
            if self._replayed(cursor, applied):
                return
            item = cursor.execute(
                """SELECT * FROM chat_sync_intents WHERE domain=? AND object_id=?
                   ORDER BY intent_id LIMIT 1""",
                (env.domain, env.object_id),
            ).fetchone()
            if (
                not item
                or item["request_json"] is None
                or SyncV2PushRequest.model_validate_json(item["request_json"])
                != request
            ):
                raise ChatSyncHold("chat_request_mismatch")
            head = _head(cursor, env.domain, env.object_id)
            require_predecessor(applied, head)
            row = native_row(cursor, env.domain, env.object_id)
            if row is None:
                raise ChatSyncHold("chat_native_removed")
            version = item["local_version"]
            local_hash = env.payload_hash if not env.deleted else head["local_hash"]
            # Undo or a private view change may have moved the product version.
            # Never acknowledge a later local content change in its place.
            if row["version"] >= version and bool(row["deleted"]) == env.deleted:
                try:
                    if self._native_hash(cursor, env.domain, row) == local_hash:
                        version = row["version"]
                except ChatSyncHold:
                    pass
            self._accept(cursor, applied, version, local_hash)
            cursor.execute(
                "UPDATE chat_sync_binding SET last_published_cursor=max(coalesce(last_published_cursor,0),?)",
                (applied.server_cursor,),
            )
            cursor.execute(
                "DELETE FROM chat_sync_intents WHERE intent_id=?", (item["intent_id"],)
            )

    def _project(
        self,
        cursor: sqlite3.Cursor,
        env: SyncV2Envelope,
        row: sqlite3.Row | None,
        attachment_bytes: tuple[bytes, ...],
    ) -> None:
        key, payload = env.object_id, env.payload
        if env.deleted:
            if row is None:
                return
            if (
                env.domain == MESSAGE
                and row["conversation_id"] != payload["conversation_id"]
            ):
                raise ChatSyncHold("chat_invalid_parent")
            ancestry = (key, None) if env.domain == CONVERSATION else (None, key)
            # A remote parent cannot hide an unclaimed or locally edited reply. A
            # request sent to an agent never syncs, so it goes with its chat.
            if cursor.execute(
                """SELECT 1 FROM messages AS m LEFT JOIN chat_sync_heads AS h
                   ON h.domain='chat.message' AND h.object_id=m.id
                   WHERE (m.conversation_id=?1 OR m.parent_message_id=?2)
                   AND (?1 IS NULL OR CASE WHEN json_valid(m.metadata_json)
                     THEN json_extract(m.metadata_json,'$.origin') END
                     IS NOT 'queued_delegation')
                   AND ((m.deleted=0 AND h.object_id IS NULL) OR EXISTS(
                   SELECT 1 FROM chat_sync_intents WHERE domain='chat.message' AND object_id=m.id)) LIMIT 1""",
                ancestry,
            ).fetchone():
                raise ChatSyncHold("chat_unpublished_descendant")
            if env.domain == MESSAGE:
                self.db.soft_delete_message(key, row["version"])
            else:
                self.db.soft_delete_conversation(key, row["version"])
            return
        if env.domain == MESSAGE:
            if row is not None:
                raise ChatSyncHold("chat_immutable_message_changed")
            data = {**payload, "client_id": self.db.client_id, "id": key}
            if (
                payload.get("parent_message_id") is None
                and cursor.execute(
                    "SELECT 1 FROM messages WHERE conversation_id=? AND parent_message_id IS NULL LIMIT 1",
                    (payload["conversation_id"],),
                ).fetchone()
            ):
                # Legacy unmarked flat roots are chained on Console reopen.
                # The wire explicitly identified this message as another root.
                from tldw_chatbook.Chat.message_metadata import MessageMetadata

                data["metadata_json"] = MessageMetadata(root_fork=True).to_json()
            files = data.pop("attachments", [])
            if files:
                first = files[0]
                data.update(
                    image_data=attachment_bytes[0],
                    image_mime_type=first["mime_type"],
                    attachment_display_name=first["display_name"],
                )
                self.db.add_message_with_semantic_sidecars(
                    data,
                    attachments=[
                        dict(
                            position=i,
                            data=attachment_bytes[i],
                            mime_type=f["mime_type"],
                            display_name=f["display_name"] or "",
                        )
                        for i, f in enumerate(files)
                        if i
                    ],
                )
            else:
                self.db.add_message(data)
            return
        state = payload.get("state") or "in-progress"
        state = {
            "active": "in-progress",
            "open": "in-progress",
            "closed": "resolved",
            "archived": "resolved",
        }.get(state, state)
        if row is None:
            self.db.add_conversation(
                {**payload, "state": state, "client_id": self.db.client_id, "id": key}
            )
            # Some server-origin creates omit created_at. A local insert time
            # would make the next title edit look like a change of identity
            # to every other replica that received the same conversation.
            created = (
                payload.get("created_at")
                or env.server_timestamp
                or env.received_at_server
            )
            if created is not None:
                try:
                    datetime.fromisoformat(created)
                except ValueError as exc:
                    raise ChatSyncHold("chat_invalid_timestamp") from exc
                cursor.execute(
                    "UPDATE conversations SET created_at=? WHERE id=?",
                    (created, key),
                )
        else:
            if (
                payload.get("created_at")
                and datetime.fromisoformat(payload["created_at"]) != row["created_at"]
            ):
                raise ChatSyncHold("chat_creation_time_changed")
            cursor.execute(
                """UPDATE conversations SET title=?,rating=?,state=?,topic_label=?,cluster_id=?,source=?,
                   external_ref=?,deleted=0,version=version+1,last_modified=? WHERE id=?""",
                (
                    payload.get("title"),
                    payload.get("rating"),
                    state,
                    payload.get("topic_label"),
                    payload.get("cluster_id"),
                    payload.get("source"),
                    payload.get("external_ref"),
                    self.db._get_current_utc_timestamp_iso(),
                    key,
                ),
            )

    def review_edit(
        self, event: SyncV2Envelope, decision: Decision | None = None
    ) -> NativeReview:
        """Recheck a held conversation and resolve only a known, unfrozen local change."""
        validate_envelope(event, self.dataset_id, self.server_owner)
        if event.domain != CONVERSATION or event.device_id == self.device_id:
            raise ValueError("Only competing conversation changes can be reviewed")
        key = event.object_id
        with self._transaction() as cursor:
            held = cursor.execute(
                """SELECT fingerprint FROM chat_sync_review_holds WHERE domain=? AND object_id=?
                   AND server_cursor=? AND reason='chat_local_change'""",
                (CONVERSATION, key, event.server_cursor),
            ).fetchone()
            head = _head(cursor, CONVERSATION, key)
            row = native_row(cursor, CONVERSATION, key)
            intents = cursor.execute(
                "SELECT * FROM chat_sync_intents WHERE domain=? AND object_id=?",
                (CONVERSATION, key),
            ).fetchmany(2)
            if (
                not held
                or held[0] != receipt_fingerprint(event)
                or not head
                or not row
                or head["deleted"]
                or len(intents) != 1
                or intents[0]["request_json"] is not None
                or intents[0]["hold_code"]
                or intents[0]["local_version"] != row["version"]
                or bool(row["deleted"]) != (intents[0]["operation"] == "tombstone")
            ):
                raise ValueError("The conversation requires another review")
            require_predecessor(event, head)
            local = snapshot(cursor, CONVERSATION, row)
            if not row["deleted"] and json.loads(intents[0]["payload_json"]) != local:
                raise ValueError("The conversation changed after capture")
            if (
                event.payload.get("created_at")
                and datetime.fromisoformat(event.payload["created_at"])
                != row["created_at"]
            ):
                raise ValueError("Conversation identity changed")
            review = NativeReview(
                {**local, "deleted": bool(row["deleted"])},
                {**event.payload, "deleted": event.deleted},
                (
                    self.scope,
                    self.identity,
                    intents[0]["intent_id"],
                    row["version"],
                    held[0],
                ),
                ("home",) if event.deleted else ("home", "local"),
            )
            if decision is None:
                return review
            choice = review.confirm(decision)
            if choice == "home":
                cursor.execute(
                    "DELETE FROM chat_sync_intents WHERE intent_id=?",
                    (intents[0]["intent_id"],),
                )
                cursor.execute("UPDATE chat_sync_binding SET projecting=1")
                self._project(cursor, event, row, ())
                cursor.execute("UPDATE chat_sync_binding SET projecting=0")
                row = native_row(cursor, CONVERSATION, key)
                self._accept(
                    cursor,
                    event,
                    row["version"],
                    self._native_hash(cursor, CONVERSATION, row),
                )
            else:
                self._accept(cursor, event, head["local_version"], event.payload_hash)
            cursor.execute(
                "DELETE FROM chat_sync_review_holds WHERE server_cursor=?",
                (event.server_cursor,),
            )
            return review

    def apply(
        self, envelope: SyncV2Envelope, attachment_bytes: tuple[bytes, ...] = ()
    ) -> bool:
        """Commit a native projection and its receipt together, or keep both untouched."""
        validate_envelope(envelope, self.dataset_id, self.server_owner)
        domain, key = envelope.domain, envelope.object_id
        with self._transaction() as cursor:
            if self._replayed(cursor, envelope):
                return False
            held = cursor.execute(
                """SELECT server_cursor,fingerprint FROM chat_sync_review_holds WHERE
                   domain=? AND object_id=? AND server_cursor<=?
                   ORDER BY server_cursor LIMIT 1""",
                (domain, key, envelope.server_cursor),
            ).fetchone()
            if held is not None and (
                held[0] != envelope.server_cursor
                or held[1] != receipt_fingerprint(envelope)
            ):
                raise ChatSyncHold("chat_prior_review")
            head = _head(cursor, domain, key)
            row = native_row(cursor, domain, key)
            if head is None and row is not None:
                raise ChatSyncHold("chat_identity_collision")
            require_predecessor(envelope, head)
            if cursor.execute(
                "SELECT 1 FROM chat_sync_intents WHERE domain=? AND object_id=? LIMIT 1",
                (domain, key),
            ).fetchone():
                raise ChatSyncHold("chat_local_change")
            if head and (
                (row is None) != (head["local_version"] is None)
                or row is not None
                and (
                    row["version"] != head["local_version"]
                    or self._native_hash(cursor, domain, row) != head["local_hash"]
                )
            ):
                raise ChatSyncHold("chat_local_change")
            if head and domain == MESSAGE and not envelope.deleted:
                raise ChatSyncHold("chat_immutable_message_changed")
            self._deps(
                cursor,
                envelope.payload,
                tombstone=envelope.deleted,
                at_cursor=envelope.server_cursor,
            )
            cursor.execute("UPDATE chat_sync_binding SET projecting=1")
            if files := envelope.payload.get("attachments"):
                from .chat_attachments import verify_bytes

                if not self.include_attachments:
                    raise ChatSyncHold("chat_attachment_dependency")
                verify_bytes(files, attachment_bytes)
            self._project(cursor, envelope, row, attachment_bytes)
            cursor.execute("UPDATE chat_sync_binding SET projecting=0")
            projected = native_row(cursor, domain, key)
            self._accept(
                cursor,
                envelope,
                projected["version"] if projected else None,
                self._native_hash(cursor, domain, projected),
            )
            cursor.execute(
                "DELETE FROM chat_sync_review_holds WHERE domain=? AND object_id=? AND server_cursor=?",
                (domain, key, envelope.server_cursor),
            )
            return True
