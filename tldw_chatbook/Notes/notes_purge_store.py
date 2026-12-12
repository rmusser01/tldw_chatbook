"""Product-owner receipts for the permanent Database Notes deletion protocol."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
import json
import sqlite3
from typing import Any

from tldw_chatbook.DB.notes_sync_capture import (
    local_purge_requires_confirmation as local_purge_requires_confirmation,
)
from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
from tldw_chatbook.Notes.notes_publication import NotesPublication
from tldw_chatbook.Notes.notes_purge_restore import (
    install_restore_gate,
    observe_receipt,
    restored_generation,
    witnessed_device,
)


_SCOPE_KEYS = ("authority_id", "owner_id", "dataset_id", "dataset_generation")


def _identity(value: Any) -> str:
    if type(value) is not str or not value.strip() or len(value.encode("utf-8")) > 512:
        raise ValueError("Invalid Notes purge identity")
    return value


def _number(value: Any, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("Invalid Notes purge position")
    return value


def _items(document: Mapping, *, preview: bool = False) -> dict[str, str]:
    items = document.get("items")
    if not isinstance(items, (list, tuple)) or not 1 <= len(items) <= 100:
        raise ValueError("Invalid Notes purge selection")
    selection = {}
    for item in items:
        keys = {"note_id", "incarnation_id"}
        if preview:
            keys |= {"expected_head", "include_active_copies"}
        if not isinstance(item, Mapping) or set(item) != keys:
            raise ValueError("Invalid Notes purge item")
        rid = _identity(item["note_id"])
        if rid in selection or (preview and item["include_active_copies"] is not True):
            raise ValueError("Ambiguous Notes purge selection")
        selection[rid] = _identity(item["incarnation_id"])
    return selection


def wire_fence(
    cursor: sqlite3.Cursor, replica: tuple[str, str, str], wire_id: str
) -> str | None:
    """Read the terminal or pending fence in the same transaction as an apply/send."""
    row = cursor.execute(
        """SELECT 'purged' FROM note_sync_purge_items JOIN note_sync_purge_scopes USING(scope_id)
            WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=?
            UNION ALL SELECT 'pending' FROM note_sync_purge_pending_items
            JOIN note_sync_purge_scopes USING(scope_id) WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=? LIMIT 1""",
        (*replica, wire_id, *replica, wire_id),
    ).fetchone()
    return row[0] if row else None


class NotesPurgeStore:
    """A scoped Notes owner with crash-safe decisions, terminal identities, and replica ACKs."""

    def __init__(
        self,
        writer: NotesPublication,
        scope: Mapping[str, str],
        *,
        check_scope: Callable[[], None] | None = None,
    ) -> None:
        if set(scope) != set(_SCOPE_KEYS):
            raise PermissionError("Incomplete Notes deletion authority")
        self.scope = {key: _identity(scope[key]) for key in _SCOPE_KEYS}
        if scope["dataset_id"] != writer.replica.dataset_id:
            raise PermissionError("Notes deletion authority changed")
        self.writer = writer
        self._owner = NotesFirstLinkStore(writer, check_scope=check_scope)
        with self._owner._transaction() as c:
            # The runtime's local credential fingerprint can differ from the home user ID.
            prior = c.execute(
                """SELECT f.server_owner_user_id,b.source_dev,b.source_ino,b.device_id FROM note_sync_first_links f
                   JOIN note_sync_publish_bindings b USING(binding_id) WHERE b.server_profile_id=?
                   AND b.authenticated_principal_id=? AND b.dataset_id=?""",
                writer.replica.scope,
            ).fetchone()
            if prior and prior[0] and prior[0] != self.scope["owner_id"]:
                raise PermissionError("Notes deletion owner changed")
            checked_identity = (
                (prior[1], prior[2]) if prior is not None else writer.identity
            )
            gate = getattr(writer.db._local, "notes_restore_gate", None)
            inserted = c.execute(
                """INSERT INTO note_sync_purge_scopes
                   (server_profile_id,authenticated_principal_id,dataset_id,authority_id,owner_id,
                    dataset_generation,verified_dev,verified_ino,verified_generation,verified_device_id)
                   VALUES(?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(server_profile_id,authenticated_principal_id,dataset_id) DO NOTHING""",
                (
                    *writer.replica.scope,
                    scope["authority_id"],
                    scope["owner_id"],
                    scope["dataset_generation"],
                    *checked_identity,
                    restored_generation()
                    if tuple(checked_identity) == writer.identity and gate is None
                    else "",
                    prior[3] if prior else "" if gate else writer.device_id,
                ),
            )
            row = self._scope(c)
            self.scope_id = row["scope_id"]
            if inserted.rowcount and gate is None:
                observe_receipt(writer.path, row, (0, None), device_id=writer.device_id)
            if gate is not None:
                if writer.device_id in (
                    row["verified_device_id"],
                    witnessed_device(writer.path, row),
                ):
                    raise PermissionError(
                        "Restored Notes must enroll a fresh device identity"
                    )
                # Preserve the recovery hold even if only a prefix of the new feed commits.
                c.execute(
                    "UPDATE note_sync_purge_scopes SET verified_generation='' WHERE scope_id=?",
                    (self.scope_id,),
                )
        if getattr(writer.db._local, "notes_purge_monitor", None) is None:
            install_restore_gate(writer.db, writer.db.get_connection())

    def _scope(self, c: sqlite3.Cursor) -> sqlite3.Row:
        row = c.execute(
            "SELECT * FROM note_sync_purge_scopes WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?",
            self.writer.replica.scope,
        ).fetchone()
        if row is None or any(row[key] != self.scope[key] for key in _SCOPE_KEYS):
            raise PermissionError("Notes deletion scope changed")
        return row

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Cursor]:
        with self._owner._transaction() as c:
            if self._scope(c)["scope_id"] != self.scope_id:
                raise PermissionError("Notes deletion source changed")
            gate = getattr(self.writer.db._local, "notes_restore_gate", None)
            with gate.installing_barrier() if gate is not None else nullcontext():
                yield c

    def _incarnation(self, c: sqlite3.Cursor, wire_id: str) -> str | None:
        first = c.execute(
            """SELECT client_envelope_id FROM note_sync_replica_receipts WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
                AND object_id=? ORDER BY server_cursor LIMIT 1""",
            (*self.writer.replica.scope, wire_id),
        ).fetchone()
        return first[0] if first else None

    def _item(self, c: sqlite3.Cursor, local_id: str) -> dict:
        head = self.writer._accepted_head(c, local_id)
        if (
            head is None
            or self.writer._head_scope(head) != self.writer.replica.scope
            or not self.writer._witness(c, local_id)
        ):
            raise ValueError("Notes deletion requires a proven owner")
        first = self._incarnation(c, head["object_id"])
        if not first:
            raise ValueError("Notes deletion requires the original accepted identity")
        return dict(
            note_id=head["object_id"],
            incarnation_id=first,
            expected_head={
                key: head[key]
                for key in ("server_cursor", "object_revision", "object_hash")
            },
            include_active_copies=True,
        )

    def preview_items(self, local_note_ids: Iterable[str]) -> list[dict]:
        """Look up the exact accepted head and original incarnation for each selected row."""
        ids = [_identity(value) for value in local_note_ids]
        if not 1 <= len(ids) <= 100 or len(set(ids)) != len(ids):
            raise ValueError("Invalid Notes purge selection")
        with self._transaction() as c:
            self._require_live_reviewer()
            return [self._item(c, local_id) for local_id in ids]

    def _require_live_reviewer(self) -> None:
        if getattr(self.writer.db._local, "notes_restore_gate", None) is not None:
            raise PermissionError(
                "Restored Notes must reconcile before deletion review"
            )

    def _check_scope(self, doc: Mapping) -> None:
        if doc.get("scope") != self.scope:
            raise PermissionError("Notes deletion scope changed")

    def _decision(self, c: sqlite3.Cursor, row: sqlite3.Row) -> dict:
        items = [
            dict(
                note_id=i["object_id"],
                incarnation_id=i["incarnation_id"],
                expected_head={
                    k: i[k] for k in ("server_cursor", "object_revision", "object_hash")
                },
                include_active_copies=True,
            )
            for i in c.execute(
                """SELECT * FROM note_sync_purge_pending_items WHERE scope_id=? AND idempotency_key=?
               ORDER BY object_id""",
                (self.scope_id, row["idempotency_key"]),
            )
        ]
        return {
            "items": [
                {"note_id": i["note_id"], "incarnation_id": i["incarnation_id"]}
                for i in items
            ],
            "preview_body": {
                "scope": dict(self.scope),
                "origin_device_id": self.writer.device_id,
                "items": items,
            },
            "body": {
                "plan_id": row["plan_id"],
                "consent_id": row["consent_id"],
                "confirmed": True,
                "dataset_id": self.scope["dataset_id"],
                "device_id": self.writer.device_id,
            },
            "idempotency_key": row["idempotency_key"],
        }

    def confirm(self, plan: Mapping, *, idempotency_key: str) -> dict:
        """Freeze a single reviewed home plan and fence its wire IDs before any HTTP handoff."""
        self._check_scope(plan)
        if plan.get("origin_device_id") != self.writer.device_id:
            raise PermissionError("Notes deletion device changed")
        key, plan_id, consent = map(
            _identity, (idempotency_key, plan["plan_id"], plan["consent_id"])
        )
        items = _items(plan, preview=True)
        with self._transaction() as c:
            self._require_live_reviewer()
            previous = c.execute(
                "SELECT * FROM note_sync_purge_decisions WHERE scope_id=? AND idempotency_key=?",
                (self.scope_id, key),
            ).fetchone()
            if previous:
                repeated = self._decision(c, previous)
                if (
                    previous["binding_id"] != self.writer.binding_id
                    or previous["plan_id"] != plan_id
                    or previous["consent_id"] != consent
                    or repeated["preview_body"]["items"]
                    != sorted(plan["items"], key=lambda item: item["note_id"])
                ):
                    raise ValueError("Notes deletion decision changed")
                return repeated
            # New explicit consent can replace one refused plan for the same identities.
            overlap = c.execute(
                """SELECT DISTINCT p.idempotency_key,d.needs_review,d.binding_id
                                   FROM note_sync_purge_pending_items p JOIN note_sync_purge_decisions d
                                   USING(scope_id,idempotency_key) WHERE p.scope_id=? AND p.object_id IN
                                   (SELECT value FROM json_each(?))""",
                (self.scope_id, json.dumps(list(items))),
            ).fetchall()
            if overlap:
                if (
                    len(overlap) != 1
                    or not overlap[0]["needs_review"]
                    or overlap[0]["binding_id"] != self.writer.binding_id
                    or self._pending_items(c, overlap[0]["idempotency_key"]) != items
                ):
                    raise ValueError("Notes deletion overlaps an existing decision")
                self._retire_decision(c, overlap[0]["idempotency_key"])
            for item in plan["items"]:
                head = self._head(c, item["note_id"])
                if (
                    head is None
                    or self._item(c, head["local_note_id"]) != item
                    or wire_fence(c, self.writer.replica.scope, item["note_id"])
                ):
                    raise ValueError("Notes deletion plan changed")
            row = c.execute(
                """INSERT INTO note_sync_purge_decisions
                   (binding_id,scope_id,idempotency_key,plan_id,consent_id) VALUES(?,?,?,?,?) RETURNING *""",
                (self.writer.binding_id, self.scope_id, key, plan_id, consent),
            ).fetchone()
            c.executemany(
                """INSERT INTO note_sync_purge_pending_items
                   (scope_id,idempotency_key,object_id,incarnation_id,server_cursor,object_revision,object_hash)
                   VALUES(?,?,?,?,?,?,?)""",
                [
                    (
                        self.scope_id,
                        key,
                        i["note_id"],
                        i["incarnation_id"],
                        i["expected_head"]["server_cursor"],
                        i["expected_head"]["object_revision"],
                        i["expected_head"]["object_hash"],
                    )
                    for i in plan["items"]
                ],
            )
            c.execute(
                """UPDATE note_sync_publish_intents SET blocked_reason='note_purge_pending'
                         WHERE blocked_reason IS NULL AND local_note_id IN
                         (SELECT o.local_note_id FROM note_sync_publish_objects o JOIN note_sync_publish_bindings b
                          USING(binding_id) JOIN note_sync_purge_pending_items i USING(object_id)
                          WHERE i.scope_id=? AND i.idempotency_key=? AND b.server_profile_id=?
                          AND b.authenticated_principal_id=? AND b.dataset_id=?)""",
                (self.scope_id, key, *self.writer.replica.scope),
            )
            return self._decision(c, row)

    def _retire_decision(self, c: sqlite3.Cursor, key: str) -> None:
        c.execute(
            "DELETE FROM note_sync_purge_pending_items WHERE scope_id=? AND idempotency_key=?",
            (self.scope_id, key),
        )
        c.execute(
            "DELETE FROM note_sync_purge_decisions WHERE scope_id=? AND idempotency_key=?",
            (self.scope_id, key),
        )

    def _forget_installed_decision_items(self, c: sqlite3.Cursor, key: str) -> None:
        c.execute(
            """DELETE FROM note_sync_purge_pending_items AS i WHERE i.scope_id=? AND i.idempotency_key=?
               AND EXISTS (SELECT 1 FROM note_sync_purge_items p WHERE p.scope_id=i.scope_id
               AND p.object_id=i.object_id AND p.incarnation_id=i.incarnation_id)""",
            (self.scope_id, key),
        )
        if self._pending_items(c, key):
            c.execute(
                "UPDATE note_sync_purge_decisions SET needs_review=1 WHERE scope_id=? AND idempotency_key=?",
                (self.scope_id, key),
            )
        else:
            self._retire_decision(c, key)

    def require_review(self, idempotency_key: str) -> None:
        """Stop repeating a rejected decision and retain its fences for explicit fresh review."""
        with self._transaction() as c:
            if not c.execute(
                """SELECT 1 FROM note_sync_purge_decisions WHERE scope_id=?
                   AND binding_id=? AND idempotency_key=?""",
                (self.scope_id, self.writer.binding_id, _identity(idempotency_key)),
            ).fetchone():
                raise ValueError("Unknown Notes deletion decision")
            self._forget_installed_decision_items(c, idempotency_key)

    def renew_decision(self, idempotency_key: str, plan: Mapping) -> dict:
        """Accept a fresh grant only for the same home-verified, unchanged reviewed plan."""
        self._check_scope(plan)
        items = _items(plan, preview=True)
        key = _identity(idempotency_key)
        with self._transaction() as c:
            row = c.execute(
                """SELECT * FROM note_sync_purge_decisions WHERE scope_id=?
                               AND binding_id=? AND idempotency_key=? AND needs_review=0""",
                (self.scope_id, self.writer.binding_id, key),
            ).fetchone()
            if (
                row is None
                or row["consent_id"] != plan.get("consent_id")
                or plan.get("origin_device_id") != self.writer.device_id
            ):
                raise ValueError("Notes purge requires fresh review")
            before = self._decision(c, row)
            if items != self._pending_items(c, key) or before["preview_body"][
                "items"
            ] != sorted(plan["items"], key=lambda i: i["note_id"]):
                raise ValueError("Notes purge selection changed")
            renewed = c.execute(
                """UPDATE note_sync_purge_decisions SET plan_id=? WHERE scope_id=?
                                   AND idempotency_key=? RETURNING *""",
                (_identity(plan["plan_id"]), self.scope_id, key),
            ).fetchone()
            return self._decision(c, renewed)

    def pending(self) -> list[dict]:
        """Return the original immutable HTTP request and key after disconnection or restart."""
        with self._transaction() as c:
            return [
                self._decision(c, row)
                for row in c.execute(
                    "SELECT * FROM note_sync_purge_decisions WHERE scope_id=? AND binding_id=? AND needs_review=0 ORDER BY rowid",
                    (self.scope_id, self.writer.binding_id),
                ).fetchall()
            ]

    def _pending_items(self, c: sqlite3.Cursor, key: str) -> dict[str, str]:
        return dict(
            c.execute(
                "SELECT object_id,incarnation_id FROM note_sync_purge_pending_items WHERE scope_id=? AND idempotency_key=?",
                (self.scope_id, key),
            ).fetchall()
        )

    def _head(self, c: sqlite3.Cursor, rid: str) -> sqlite3.Row | None:
        return c.execute(
            "SELECT * FROM note_sync_replica_heads WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=?",
            (*self.writer.replica.scope, rid),
        ).fetchone()

    def _apply_item(
        self, c: sqlite3.Cursor, purge_id: str, rid: str, incarnation: str
    ) -> None:
        """Use only a materialized owner witness or the original locally prepared accepted create."""
        replica = self.writer.replica.scope
        head = self._head(c, rid)
        local = None
        if head:
            if self._incarnation(c, rid) != incarnation:
                raise ValueError("Notes purge incarnation changed")
            local = head["local_note_id"]
        else:
            prepared = c.execute(
                """SELECT i.local_note_id FROM note_sync_publish_intents i
                    JOIN note_sync_publish_objects o USING(local_note_id,binding_id)
                    JOIN note_sync_publish_bindings b USING(binding_id) WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
                    AND o.object_id=? AND i.operation='create' AND
                    json_extract(i.request_json,'$.envelopes[0].client_envelope_id')=?""",
                (*replica, rid, incarnation),
            ).fetchone()
            local = prepared[0] if prepared else None
        if local:
            row = c.execute("SELECT deleted FROM notes WHERE id=?", (local,)).fetchone()
            if row and not self.writer._witness(c, local):
                # Physical ID recycled by a local import; this decision is about its predecessor.
                local = None
        c.execute(
            """INSERT INTO note_sync_purge_items(scope_id,purge_id,object_id,incarnation_id,local_note_id)
                     VALUES(?,?,?,?,?)""",
            (self.scope_id, purge_id, rid, incarnation, local),
        )
        if local is not None:
            if row:
                if not row[0]:
                    c.execute("UPDATE notes SET deleted=1 WHERE id=?", (local,))
                self.writer.db.hard_delete_note(local)
        if local is not None:
            c.execute(
                "DELETE FROM note_sync_first_link_changes WHERE local_note_id=?",
                (local,),
            )
            c.execute(
                "DELETE FROM note_sync_publish_intents WHERE local_note_id=?", (local,)
            )
        # An independently reserved, still-unaccepted local row is retained. Its old wire
        # identity and any pending bytes are retired, so retries cannot revive the home ID.
        reserved = c.execute(
            """SELECT o.local_note_id FROM note_sync_publish_objects o JOIN note_sync_publish_bindings b
               USING(binding_id) WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?
               AND o.object_id=?""",
            (*replica, rid),
        ).fetchall()
        c.executemany(
            "DELETE FROM note_sync_publish_intents WHERE local_note_id=?", reserved
        )
        c.executemany(
            "UPDATE note_sync_publish_objects SET purged=1 WHERE local_note_id=?",
            reserved,
        )
        c.execute(
            "DELETE FROM note_sync_replica_heads WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=?",
            (*replica, rid),
        )
        c.execute(
            "DELETE FROM note_sync_replica_receipts WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND object_id=?",
            (*replica, rid),
        )
        c.execute(
            """DELETE FROM note_sync_collision_reviews WHERE object_id=? AND binding_id IN
                      (SELECT binding_id FROM note_sync_publish_bindings WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?)""",
            (rid, *replica),
        )
        c.execute(
            """UPDATE note_sync_first_links SET review_object_id=NULL,checkpoint_revision=checkpoint_revision+1
                      WHERE review_object_id=? AND binding_id IN
                      (SELECT binding_id FROM note_sync_publish_bindings WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=?)""",
            (rid, *replica),
        )

    def _install(self, c: sqlite3.Cursor, barrier: Mapping) -> list[str]:
        self._check_scope(barrier)
        if set(barrier) != {"scope", "purge_id", "barrier_sequence", "items"}:
            raise ValueError("Invalid Notes purge barrier")
        purge_id = _identity(barrier["purge_id"])
        seq = _number(barrier["barrier_sequence"], 1)
        items = _items(barrier)
        previous = c.execute(
            "SELECT * FROM note_sync_purges WHERE scope_id=? AND (purge_id=? OR barrier_sequence=?)",
            (self.scope_id, purge_id, seq),
        ).fetchone()
        if previous:
            known = self._barrier(c, previous)
            if (
                previous["purge_id"] != purge_id
                or previous["barrier_sequence"] != seq
                or _items(known) != items
            ):
                raise ValueError("Notes purge receipt changed")
        else:
            c.execute(
                "INSERT INTO note_sync_purges(scope_id,purge_id,barrier_sequence) VALUES(?,?,?)",
                (self.scope_id, purge_id, seq),
            )
            for rid, incarnation in items.items():
                if c.execute(
                    "SELECT 1 FROM note_sync_purge_items WHERE scope_id=? AND object_id=?",
                    (self.scope_id, rid),
                ).fetchone():
                    raise ValueError("Notes identity already purged")
                self._apply_item(c, purge_id, rid, incarnation)
            overlaps = c.execute(
                """SELECT DISTINCT i.idempotency_key FROM note_sync_purge_pending_items i
                   JOIN note_sync_purge_items p USING(scope_id,object_id,incarnation_id)
                   WHERE p.scope_id=? AND p.purge_id=?""",
                (self.scope_id, purge_id),
            ).fetchall()
            for (key,) in overlaps:
                # An exact match can still recover the original commit response on its stable key.
                # A partially superseded selection needs fresh consent for any surviving notes.
                if self._pending_items(c, key) != items:
                    self._forget_installed_decision_items(c, key)
        # This witness is outside ordinary backups. A crash before the native commit leaves it
        # ahead, so a restored pre-deletion product must reconcile before serving any Notes.
        observe_receipt(self.writer.path, self._scope(c), (seq, purge_id))
        return [local for _, local in self._cleanup(c, purge_id) if local is not None]

    def apply_barrier(self, barrier: Mapping) -> list[str]:
        """Install the whole content-free selection and scrub its native rows in one commit."""
        with self._transaction() as c:
            return self._install(c, barrier)

    def mark_committed(self, idempotency_key: str, barrier: Mapping) -> list[str]:
        """Accept the receipt only for the exact selection frozen under this commit key."""
        key = _identity(idempotency_key)
        with self._transaction() as c:
            decision = c.execute(
                """SELECT binding_id FROM note_sync_purge_decisions WHERE scope_id=?
                                    AND idempotency_key=?""",
                (self.scope_id, key),
            ).fetchone()
            if decision is None:
                # Concurrent retries may deliver the original response after its one-use grant
                # has already been retired. Only an exact installed receipt can be replayed.
                if c.execute(
                    "SELECT 1 FROM note_sync_purges WHERE scope_id=? AND purge_id=?",
                    (self.scope_id, _identity(barrier.get("purge_id"))),
                ).fetchone():
                    return self._install(c, barrier)
                raise ValueError("Notes purge lacks matching confirmation")
            if decision[0] != self.writer.binding_id or self._pending_items(
                c, key
            ) != _items(barrier):
                raise ValueError("Notes purge lacks matching confirmation")
            local = self._install(c, barrier)
            self._retire_decision(c, key)
            return local

    def _barrier(self, c: sqlite3.Cursor, row: sqlite3.Row) -> dict:
        items = c.execute(
            """SELECT object_id,incarnation_id FROM note_sync_purge_items
                            WHERE scope_id=? AND purge_id=? ORDER BY object_id""",
            (self.scope_id, row["purge_id"]),
        ).fetchall()
        return dict(
            scope=dict(self.scope),
            purge_id=row["purge_id"],
            barrier_sequence=row["barrier_sequence"],
            items=[dict(note_id=rid, incarnation_id=inc) for rid, inc in items],
        )

    def pending_acks(self) -> list[dict]:
        """List durable barriers awaiting this exact local device's owner-applied ACK."""
        with self._transaction() as c:
            rows = c.execute(
                """SELECT p.* FROM note_sync_purges p WHERE p.scope_id=? AND
                                NOT EXISTS (SELECT 1 FROM note_sync_purge_acks a WHERE a.scope_id=p.scope_id AND
                                a.purge_id=p.purge_id AND a.binding_id=?) ORDER BY p.barrier_sequence LIMIT 100""",
                (self.scope_id, self.writer.binding_id),
            ).fetchall()
            return [self._barrier(c, row) for row in rows]

    def _cleanup(
        self, c: sqlite3.Cursor, purge_id: str
    ) -> list[tuple[str, str | None]]:
        return [
            tuple(row)
            for row in c.execute(
                """SELECT object_id, local_note_id FROM note_sync_purge_items
                                                  WHERE scope_id=? AND purge_id=? ORDER BY object_id""",
                (self.scope_id, purge_id),
            )
        ]

    def cleanup_ids(self, purge_id: str) -> list[tuple[str, str | None]]:
        """Return wire IDs and their proven local projections for restartable secondary cleanup."""
        with self._transaction() as c:
            self._check_restored_identities(c)
            return self._cleanup(c, _identity(purge_id))

    def _check_restored_identities(self, c: sqlite3.Cursor) -> None:
        if getattr(self.writer.db._local, "notes_restore_gate", None) is None:
            return
        # Before adoption, the same physical ID could be independent local work or the
        # old contents of this deleted wire object. Preserve it behind the recovery gate.
        if c.execute(
            """SELECT 1 FROM note_sync_purge_items i JOIN notes n ON n.id=i.object_id
               WHERE i.scope_id=? AND i.local_note_id IS NULL LIMIT 1""",
            (self.scope_id,),
        ).fetchone():
            raise PermissionError("Restored Notes identity requires adoption review")

    def mark_acked(self, purge_id: str, barrier_sequence: int) -> None:
        """Checkpoint the already validated server response after secondary cleanup succeeds."""
        with self._transaction() as c:
            self._check_restored_identities(c)
            if not c.execute(
                "SELECT 1 FROM note_sync_purges WHERE scope_id=? AND purge_id=? AND barrier_sequence=?",
                (self.scope_id, _identity(purge_id), _number(barrier_sequence, 1)),
            ).fetchone():
                raise ValueError("Unknown Notes purge receipt")
            c.execute(
                "INSERT OR IGNORE INTO note_sync_purge_acks(scope_id,purge_id,binding_id) VALUES(?,?,?)",
                (self.scope_id, purge_id, self.writer.binding_id),
            )

    def watermark(self) -> int:
        """Read the home barrier feed checkpoint for this source."""
        with self._transaction() as c:
            return self._scope(c)["watermark"]

    def advance_watermark(self, after: int, next_after: int) -> None:
        """Persist an authenticated complete page only at its expected predecessor."""
        _number(next_after, _number(after))
        with self._transaction() as c:
            result = c.execute(
                """UPDATE note_sync_purge_scopes SET watermark=? WHERE scope_id=? AND watermark=?""",
                (next_after, self.scope_id, after),
            )
            if result.rowcount != 1:
                raise ValueError("Notes purge feed changed")

    def finish_reconciliation(self, through: int) -> None:
        """Release the copied source after the complete current feed and replica receipts are verified."""
        with self._transaction() as c:
            row = self._scope(c)
            self._check_restored_identities(c)
            if row["watermark"] != _number(through):
                raise ValueError("Notes purge reconciliation is incomplete")
            if c.execute(
                """SELECT 1 FROM note_sync_purges p WHERE p.scope_id=? AND NOT EXISTS (
                         SELECT 1 FROM note_sync_purge_acks a WHERE a.scope_id=p.scope_id AND
                         a.purge_id=p.purge_id AND a.binding_id=?) LIMIT 1""",
                (self.scope_id, self.writer.binding_id),
            ).fetchone():
                raise ValueError("Notes purge receipts are pending")
            last = c.execute(
                """SELECT barrier_sequence,purge_id FROM note_sync_purges WHERE scope_id=?
                                 ORDER BY barrier_sequence DESC LIMIT 1""",
                (self.scope_id,),
            ).fetchone()
            observe_receipt(self.writer.path, row, tuple(last) if last else (0, None))
            monitor = self.writer.db._local.notes_purge_monitor
            if monitor is not None and not monitor.matches():
                raise PermissionError(
                    "The recovered Notes lack a previously witnessed deletion"
                )
            generation = restored_generation()
            if (*self.writer.identity, generation) == (
                row["verified_dev"],
                row["verified_ino"],
                row["verified_generation"],
            ):
                return
            if row["verified_device_id"] == self.writer.device_id:
                raise PermissionError(
                    "Restored Notes must enroll a fresh device identity"
                )
            previous = c.execute(
                """SELECT b.binding_id FROM note_sync_first_links f JOIN note_sync_publish_bindings b
                                     USING(binding_id) WHERE b.server_profile_id=? AND b.authenticated_principal_id=?
                                     AND b.dataset_id=? AND b.device_id=?""",
                (*self.writer.replica.scope, row["verified_device_id"]),
            ).fetchone()
            c.execute(
                """UPDATE note_sync_purge_scopes SET verified_dev=?,verified_ino=?,verified_generation=?,
                         verified_device_id=?,rebind_from=? WHERE scope_id=?""",
                (
                    *self.writer.identity,
                    generation,
                    self.writer.device_id,
                    previous[0] if previous else None,
                    self.scope_id,
                ),
            )
            observe_receipt(
                self.writer.path,
                row,
                tuple(last) if last else (0, None),
                device_id=self.writer.device_id,
            )
