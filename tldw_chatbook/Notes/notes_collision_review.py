"""Explicit first-link decisions for a live local Note and an unrelated same-ID server Note."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
import sqlite3
from typing import Any, Literal, TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Notes.notes_first_link_reservation import (
    FirstLinkCreate,
    reviewable_create,
    reassign_create,
)
from tldw_chatbook.Sync_Interop.hashing import canonical_payload_hash
from tldw_chatbook.Sync_Interop.native_review import Decision, NativeReview
from tldw_chatbook.Sync_Interop.validation import normalize_pulled_notes_payload

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_replica_repository import NotesReplicaRepository
    from tldw_chatbook.tldw_api import SyncV2Envelope


class NotesCollisionReview:
    """Review the exact source incarnation, remote history and local note in one owner.

    The first-link coordinator supplies a local, synchronous ``review_allowed``
    proof. It must confirm the current device and purge state, the pinned
    frontier, and that the given envelope is this object's actual head at that
    frontier. Review calls it inside the owner transaction, before and after
    the work. Network reads and inventory paging belong outside this boundary.
    """

    def __init__(
        self,
        publication: NotesPublication,
        *,
        review_allowed: Callable[[SyncV2Envelope, int], bool],
        owner: NotesReplicaRepository | None = None,
        reservation: FirstLinkCreate | None = None,
    ) -> None:
        self.review_allowed = review_allowed
        self.writer = publication
        self.reservation = reservation
        bound = publication.replica
        self.owner = bound if owner is None else owner
        if self.owner.db is not bound.db or self.owner.scope != bound.scope:
            raise ValueError("Notes review requires the publication's exact owner")

    @contextmanager
    def _transaction(
        self, tip: SyncV2Envelope, frontier: int
    ) -> Iterator[sqlite3.Cursor]:
        from tldw_chatbook.Backup_Recovery.activation import execution_scope

        writer = self.writer
        with execution_scope(
            ("config", "runtime.sync_state", "db.chachanotes.primary"), writer.path
        ) as allowed:
            if not allowed:
                raise PermissionError("Notes review requires an active source")
            if writer.db.get_connection().in_transaction:
                raise RuntimeError("A Notes review must own its commit boundary")
            # Check source and authority again before the database commits the decision.
            with writer.db.transaction(immediate=True) as cursor:
                with writer.provider.sync_client_for_principal(*self.owner.scope[:2]):
                    if not self.review_allowed(tip, frontier):
                        raise PermissionError("Notes review frontier is unavailable")
                    writer._check_owner(cursor)
                    yield cursor
                    writer._check_owner(cursor)
                    if not self.review_allowed(tip, frontier):
                        raise PermissionError("Notes review frontier changed")

    def _history(
        self, incoming: SyncV2Envelope | Sequence[SyncV2Envelope], frontier: int
    ) -> tuple[tuple[SyncV2Envelope, ...], str]:
        if type(frontier) is not int or frontier < 1:
            raise ValueError("Notes review requires a positive pinned frontier")
        wire_events = incoming if isinstance(incoming, Sequence) else (incoming,)
        events = tuple(event.model_copy(deep=True) for event in wire_events)
        if not events:
            raise ValueError("Notes review requires the complete object history")
        head = None
        identities = set()
        for event in events:
            reason = self.owner._validate(event)
            if reason:
                raise ValueError(reason)
            if (
                event.object_id != events[0].object_id
                or event.server_cursor > frontier
                or event.client_envelope_id in identities
                or not self.owner._follows_head(event, head)
            ):
                raise ValueError("Notes review history changed or is incomplete")
            if (
                event.operation == "upsert"
                and normalize_pulled_notes_payload(event.payload) is None
            ):
                raise ValueError("Invalid Notes review payload")
            identities.add(event.client_envelope_id)
            head = {
                "server_cursor": event.server_cursor,
                "object_revision": event.object_revision,
                "object_hash": event.payload_hash,
                "deleted": event.deleted,
            }
        if events[-1].deleted:
            raise ValueError("Deleted Notes require lifecycle reconciliation")
        digest = canonical_payload_hash(
            {"events": [self.owner._receipt_fingerprint(e) for e in events]}
        )
        return events, digest

    @staticmethod
    def _fields(row: sqlite3.Row) -> dict[str, str]:
        return {
            key: row[key]
            for key in ("title", "content", "conversation_id", "message_id")
            if row[key] is not None
        }

    def _subject(
        self, cursor: sqlite3.Cursor, events: Sequence[SyncV2Envelope]
    ) -> tuple[int, dict[str, str], dict[str, str]]:
        remote_id = events[-1].object_id
        if self.writer.first_link_purged(cursor, remote_id):
            raise ValueError("note_first_link_purged")
        self.writer.require_verified_local_source(cursor, remote_id)
        row = cursor.execute(
            "SELECT * FROM notes WHERE id=? AND deleted=0", (remote_id,)
        ).fetchone()
        if row is None:
            raise ValueError("The reviewed live local Notes row is unavailable")
        taken = cursor.execute(
            """SELECT 1 FROM note_sync_replica_heads WHERE local_note_id=?
               OR (server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=?)
               UNION ALL SELECT 1 FROM note_sync_publish_objects o JOIN note_sync_publish_bindings b USING(binding_id)
               WHERE o.local_note_id=? OR (server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND o.object_id=?)""",
            (
                remote_id,
                *self.owner.scope,
                remote_id,
                remote_id,
                *self.owner.scope,
                remote_id,
            ),
        ).fetchone()
        if self.reservation is not None:
            if reviewable_create(
                cursor, self.writer, remote_id
            ) != self.reservation or any(
                self.reservation.matches_attempt(event, self.writer.device_id)
                for event in events
            ):
                raise ValueError("note_create_refusal_unconfirmed")
        elif taken:
            raise ValueError("Notes identity already claimed or purged")
        local = self._fields(row)
        if normalize_pulled_notes_payload(local) is None:
            raise ValueError("Local note cannot be represented by this Notes adapter")
        remote_payloads = [
            normalize_pulled_notes_payload(event.payload)
            for event in events
            if self.owner._carries_content(event)
        ]
        for payload in [local, *remote_payloads]:
            conversation, message = (
                payload.get("conversation_id"),
                payload.get("message_id"),
            )
            if (conversation is not None or message is not None) and (
                self.owner.dependencies_present is None
                or not self.owner.dependencies_present(
                    cursor, self.owner.scope, conversation, message
                )
            ):
                raise ValueError("Missing scoped Notes dependency")
        remote = {k: v for k, v in remote_payloads[-1].items() if v is not None}
        if self.owner.note_link_mapping_required(
            cursor, local["content"], from_server=False
        ) or any(
            self.owner.note_link_mapping_required(
                cursor, payload["content"], from_server=True
            )
            for payload in remote_payloads
        ):
            raise ValueError("Notes link mapping requires review")
        return row["version"], local, remote

    def _choices(
        self,
        cursor: sqlite3.Cursor,
        events: Sequence[SyncV2Envelope],
        local: dict[str, str],
        remote: dict[str, str],
    ) -> tuple[str, ...]:
        from tldw_chatbook.DB.ChaChaNotes_DB import extract_note_link_targets

        rid = events[-1].object_id
        # The product reader opens note:// targets as literal *local* IDs. An
        # old inbound or self-reference cannot silently acquire the other copy.
        choices = ["adopt"] if local == remote else []
        # Organization adapters currently address subjects by their literal
        # Notes IDs. A split must not attach an existing relationship to its peer.
        has_organization_links = cursor.execute(
            """SELECT 1 FROM note_keywords WHERE note_id=?
               UNION ALL SELECT 1 FROM note_folder_memberships WHERE note_id=? LIMIT 1""",
            (rid, rid),
        ).fetchone()
        if not (
            has_organization_links
            or self.reservation is not None
            and self._pending_links_require_review(cursor, rid)
            or any(
                rid in extract_note_link_targets(payload["content"], source_note_id="")
                for payload in [local, remote]
            )
            or cursor.execute(
                "SELECT 1 FROM note_links WHERE target_note_id=? LIMIT 1", (rid,)
            ).fetchone()
        ):
            choices.append("keep_both")
        if not choices:
            raise ValueError(
                "Notes link mapping requires review before preserving both copies"
            )
        return tuple(choices)

    def _pending_links_require_review(self, cursor: sqlite3.Cursor, rid: str) -> bool:
        """Splitting an identity must preserve authored links in every queued local revision."""
        import json
        from tldw_chatbook.DB.ChaChaNotes_DB import extract_note_link_targets

        rows = cursor.connection.execute(
            """SELECT payload_json FROM note_sync_publish_intents WHERE binding_id=? AND local_note_id=? AND operation<>'trash'
               UNION ALL SELECT payload_json FROM note_sync_first_link_changes WHERE binding_id=? AND local_note_id=?""",
            (self.writer.binding_id, rid, self.writer.binding_id, rid),
        )
        for row in rows:
            try:
                raw = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                return True
            if not isinstance(raw, dict):
                return True
            payload = normalize_pulled_notes_payload(raw)
            if (
                payload is None
                or rid
                in extract_note_link_targets(payload["content"], source_note_id="")
                or (
                    self.owner.note_link_mapping_required(
                        cursor, payload["content"], from_server=False
                    )
                )
            ):
                return True
        return False

    def _local_witness(self, local: dict[str, str]) -> str:
        if self.reservation is None:
            return canonical_payload_hash(local)
        return canonical_payload_hash(
            {
                "local": local,
                "unaccepted_create": self.reservation.envelope_id,
                "refused": self.reservation.refused,
            }
        )

    def review_edit(
        self, tip: SyncV2Envelope, frontier: int, decision: Decision | None = None
    ) -> NativeReview:
        """Resolve a verified live successor against one enrolled, unsent Note edit."""
        owner, writer = self.owner, self.writer
        if owner._validate(tip) or tip.deleted or tip.server_cursor > frontier:
            raise ValueError("The current Note requires lifecycle recovery")
        with self._transaction(tip, frontier) as cursor:
            head = cursor.execute(
                """SELECT * FROM note_sync_replica_heads WHERE server_profile_id=?
                   AND authenticated_principal_id=? AND dataset_id=? AND object_id=?""",
                (*owner.scope, tip.object_id),
            ).fetchone()
            if not head or head["deleted"] or not owner._follows_head(tip, head):
                raise ValueError("The Note history changed")
            uid = head["local_note_id"]
            writer.require_verified_local_source(cursor, uid)
            note = cursor.execute("SELECT * FROM notes WHERE id=?", (uid,)).fetchone()
            obj = writer._claimed_object(cursor, uid)
            pending = cursor.execute(
                """SELECT * FROM note_sync_publish_intents WHERE binding_id=?
                   AND local_note_id=? ORDER BY local_version""",
                (writer.binding_id, uid),
            ).fetchmany(2)
            if (
                note is None
                or not obj
                or obj["binding_id"] != writer.binding_id
                or obj["object_id"] != tip.object_id
                or obj["purged"]
                or writer.first_link_purged(cursor, uid)
                or writer._purge_fence(cursor, tip.object_id)
                or not writer._witness(cursor, uid)
                or len(pending) != 1
                or pending[0]["request_json"] is not None
                or pending[0]["blocked_reason"]
                or pending[0]["local_version"] != note["version"]
                or note["version"] != head["synced_local_version"] + 1
                or bool(note["deleted"]) != (pending[0]["operation"] == "trash")
            ):
                raise ValueError("The Note has other pending changes")
            fields = self._fields(note)
            if not note["deleted"] and json.loads(pending[0]["payload_json"]) != fields:
                raise ValueError("The Note changed after capture")
            if owner.note_link_mapping_required(
                cursor, tip.payload["content"], from_server=True
            ):
                raise ValueError("The Note needs link review")
            links = tuple(tip.payload.get(k) for k in ("conversation_id", "message_id"))
            if any(v is not None for v in links) and (
                owner.dependencies_present is None
                or not owner.dependencies_present(cursor, owner.scope, *links)
            ):
                raise ValueError("Missing Note links")
            review = NativeReview(
                {**fields, "in_trash": bool(note["deleted"])},
                tip.payload,
                (
                    writer.binding_id,
                    uid,
                    note["version"],
                    pending[0]["client_sequence"],
                    owner._receipt_fingerprint(tip),
                ),
            )
            if decision is not None:
                version = head["synced_local_version"]
                if review.confirm(decision) == "home":
                    cursor.execute(
                        "DELETE FROM note_sync_publish_intents WHERE binding_id=? AND client_sequence=?",
                        (writer.binding_id, pending[0]["client_sequence"]),
                    )
                    version = owner._project(cursor, uid, note, tip)
                # Keeping this device leaves its original intent pending against the reviewed base.
                owner._record_accepted(cursor, tip, uid, version)
            return review

    def open(
        self, incoming: SyncV2Envelope | Sequence[SyncV2Envelope], *, frontier: int
    ) -> dict[str, Any]:
        """Display both payloads, keeping only their exact witnesses in the source database."""
        events, fingerprint = self._history(incoming, frontier)
        rid = events[-1].object_id
        with self._transaction(events[-1], frontier) as cursor:
            version, local, remote = self._subject(cursor, events)
            choices = self._choices(cursor, events, local, remote)
            witness = (frontier, version, self._local_witness(local), fingerprint)
            prior = cursor.execute(
                "SELECT * FROM note_sync_collision_reviews WHERE binding_id=? AND object_id=?",
                (self.writer.binding_id, rid),
            ).fetchone()
            if (
                prior
                and tuple(
                    prior[k]
                    for k in (
                        "frontier",
                        "local_version",
                        "local_hash",
                        "remote_fingerprint",
                    )
                )
                == witness
            ):
                token = prior["review_id"]
            else:
                if prior:
                    cursor.execute(
                        "DELETE FROM note_sync_collision_reviews WHERE review_id=? AND choice IS NULL",
                        (prior["review_id"],),
                    )
                token = str(uuid4())
                cursor.execute(
                    """INSERT INTO note_sync_collision_reviews(review_id,binding_id,local_note_id,object_id,
                       frontier,local_version,local_hash,remote_fingerprint) VALUES(?,?,?,?,?,?,?,?)""",
                    (token, self.writer.binding_id, rid, rid, *witness),
                )
        return {
            "review_id": token,
            "local": local,
            "remote": remote,
            "choices": choices,
        }

    def confirm(
        self,
        review_id: str,
        incoming: SyncV2Envelope | Sequence[SyncV2Envelope],
        *,
        choice: Literal["adopt", "keep_both"],
        frontier: int,
    ) -> dict[str, str]:
        """Commit the chosen identity mapping, all receipts, and the optional local-copy intent."""
        events, fingerprint = self._history(incoming, frontier)
        rid = events[-1].object_id
        with self._transaction(events[-1], frontier) as cursor:
            review = cursor.execute(
                """SELECT * FROM note_sync_collision_reviews WHERE review_id=? AND binding_id=?
                   AND object_id=? AND remote_fingerprint=? AND frontier=?""",
                (review_id, self.writer.binding_id, rid, fingerprint, frontier),
            ).fetchone()
            if review is None or choice not in {"adopt", "keep_both"}:
                raise ValueError("The confirmed Notes review is unavailable or stale")
            if review["choice"] is not None:
                if choice != review["choice"]:
                    raise ValueError("A different Notes decision already committed")
                return {
                    k: review[k]
                    for k in ("choice", "incoming_local_id", "local_object_id")
                }
            version, local, remote = self._subject(cursor, events)
            if (
                version != review["local_version"]
                or self._local_witness(local) != review["local_hash"]
                or choice not in self._choices(cursor, events, local, remote)
            ):
                raise ValueError("The reviewed Notes rows or choices changed")
            incoming_local_id = local_object_id = rid
            if choice == "keep_both":
                incoming_local_id, local_object_id = str(uuid4()), str(uuid4())
                if incoming_local_id == local_object_id or any(
                    self._id_in_use(cursor, value)
                    for value in (incoming_local_id, local_object_id)
                ):
                    raise ValueError("Fresh Notes mapping already in use")
                if self.reservation is not None:
                    reassign_create(
                        cursor, self.writer, self.reservation, local_object_id
                    )
                else:
                    self.writer.stage_local_create(
                        cursor,
                        local_note_id=rid,
                        object_id=local_object_id,
                        expected_version=version,
                    )
                live = events[-1].model_copy(update={"payload": remote})
                version = self.owner._project(cursor, incoming_local_id, None, live)
            else:
                if self.reservation is not None:
                    cursor.execute(
                        "DELETE FROM note_sync_publish_intents WHERE binding_id=? AND local_note_id=?",
                        (self.writer.binding_id, rid),
                    )
                else:
                    cursor.execute(
                        "INSERT INTO note_sync_replica_rows(local_note_id) VALUES(?)",
                        (rid,),
                    )
            # The user approved the materialized frontier state. Every verified
            # predecessor gets its immutable receipt under this same decision.
            for event in events:
                self.owner._record_accepted(cursor, event, incoming_local_id, version)
            # After rekeying a queue, local revisions authored since the last
            # inventory stay in the journal for its next page to append.
            if self.reservation is None or choice == "adopt":
                self.writer.finish_review_capture(cursor, rid)
            cursor.execute(
                "UPDATE note_sync_collision_reviews SET choice=?,incoming_local_id=?,local_object_id=? WHERE review_id=?",
                (choice, incoming_local_id, local_object_id, review_id),
            )
            return {
                "choice": choice,
                "incoming_local_id": incoming_local_id,
                "local_object_id": local_object_id,
            }

    def _id_in_use(self, cursor: sqlite3.Cursor, value: str) -> bool:
        return self.writer.first_link_purged(cursor, value) or (
            cursor.execute(
                """SELECT 1 FROM notes WHERE id=?
               UNION ALL SELECT 1 FROM note_sync_replica_heads WHERE local_note_id=? OR object_id=?
               UNION ALL SELECT 1 FROM note_sync_publish_objects WHERE local_note_id=? OR object_id=?
               LIMIT 1""",
                (value,) * 5,
            ).fetchone()
            is not None
        )
