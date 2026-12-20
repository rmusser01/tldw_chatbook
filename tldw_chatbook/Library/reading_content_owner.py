"""Exchange separately selected Reading List children through one Collections authority."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import sqlite3
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Sync_Interop.reading_content_contract import (
    content_hash,
    read_content_item,
    validate_content,
)
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold, portable_id

from .collections_capture_models import CaptureIdentity, CollectionsCaptureError
from .reading_bookmark_owner import ReadingBookmarkOwner, _encode
from .reading_content_native import NativeReadingContent, TABLES

if TYPE_CHECKING:
    from .collections_capture_models import CaptureOfflineCopy
    from .collections_offline_store import CollectionsOfflineStore
    from .reading_content_targets import NativeReadingTargets


_TARGET_DOMAINS = {"note_link": ("notes.note",), "media_source": ("media.item",)}


def _preserve_wire(previous, baseline, current):
    """Keep the sender's spelling, explicit nulls and omitted defaults until that native field changes."""
    if baseline == current:
        return previous
    if not all(isinstance(value, dict) for value in (previous, baseline, current)):
        return current
    result = dict(previous)
    for key in baseline.keys() | current.keys():
        if key not in current:
            result.pop(key, None)
        elif key not in baseline:
            result[key] = current[key]
        elif baseline[key] != current[key]:
            result[key] = _preserve_wire(previous.get(key), baseline[key], current[key])
    return result


class ReadingContentOwner:
    """Keep exact sends, native receipts and witnessed human decisions in the Collections database."""

    def __init__(
        self,
        bookmarks: ReadingBookmarkOwner,
        selection_key: str,
        *,
        targets: NativeReadingTargets | None = None,
        copy_store: CollectionsOfflineStore | None = None,
    ) -> None:
        if not isinstance(selection_key, str) or not selection_key.strip():
            raise ValueError("Missing Reading List content enrollment")
        self.bookmarks = bookmarks
        self.authority = bookmarks.authority
        self.selection_key = selection_key
        self.native = NativeReadingContent(bookmarks.repository, targets, copy_store)
        self.copy_store = copy_store

    def _selected(self, conn) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM reading_content_selections WHERE authority_key=? AND selection_key=?",
                (self.authority, self.selection_key),
            ).fetchone()
            is not None
        )

    def selected(self) -> bool:
        with self.bookmarks._transaction(write=False) as conn:
            return self._selected(conn)

    def enable(self) -> None:
        """Enroll this device and library after bookmark enrollment and explicit content confirmation."""
        with self.bookmarks._transaction(write=True) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO reading_content_selections VALUES(?,?)",
                (self.authority, self.selection_key),
            )

    @contextmanager
    def _transaction(self, *, write, domains=()):
        with (
            self.native.targets.retain(domains)
            if self.native.targets is not None
            else nullcontext(),
            self.bookmarks._transaction(write=write) as conn,
        ):
            if not self._selected(conn):
                raise ValueError("reading_content_not_selected")
            yield conn

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid local content page")
        with self._transaction(write=False) as conn:
            return self.native.page(conn, after, limit)

    def copy_identity(self, bookmark_uuid: str) -> CaptureIdentity | None:
        with self._transaction(write=False) as conn:
            parent = self.native.parent(conn, portable_id(bookmark_uuid), portable=True)
            return (
                CaptureIdentity(self.authority, parent["local_id"]) if parent else None
            )

    def _mapping(self, conn, uid):
        return conn.execute(
            "SELECT * FROM reading_content_records WHERE authority_key=? AND portable_id=?",
            (self.authority, uid),
        ).fetchone()

    def _mapping_for_key(self, conn, key):
        return conn.execute(
            "SELECT * FROM reading_content_records WHERE authority_key=? AND local_key=?",
            (self.authority, key),
        ).fetchone()

    def _receipt(self, conn, uid, head):
        return conn.execute(
            "SELECT * FROM reading_content_receipts WHERE authority_key=? AND portable_id=? AND head=?",
            (self.authority, uid, head),
        ).fetchone()

    def _witnessed(self, conn, uid):
        return (
            conn.execute(
                "SELECT 1 FROM reading_content_rows WHERE authority_key=? AND portable_id=?",
                (self.authority, uid),
            ).fetchone()
            is not None
        )

    def _admit(self, conn, key, uid):
        kind, _, value = key.partition(":")
        column = TABLES[kind][2]
        conn.execute(
            "INSERT INTO reading_content_records(authority_key,portable_id,local_key) VALUES(?,?,?)",
            (self.authority, uid, key),
        )
        conn.execute(
            f"INSERT INTO reading_content_rows(authority_key,portable_id,{column}) VALUES(?,?,?)",  # nosec B608
            (self.authority, uid, value),
        )

    def _remember_copy_file(self, conn, uid, row):
        conn.execute(
            "UPDATE reading_content_rows SET copy_file_id=? WHERE authority_key=? AND portable_id=?",
            (row["file_id"], self.authority, uid),
        )

    def _failed_copy(self, conn, uid):
        # A reader-detected loss has a durable failure on the exact installed file.
        # Ordinary removal deletes that row and cannot reacquire a peer's bytes.
        return (
            conn.execute(
                """SELECT 1 FROM reading_content_rows w JOIN collection_capture_offline_files f
               ON f.authority_key=w.authority_key AND f.file_id=w.copy_file_id AND f.capture_id=w.copy_capture_id
               WHERE w.authority_key=? AND w.portable_id=? AND f.state='failed'
               AND f.failure_reason IN ('offline_integrity_failed','offline_missing')""",
                (self.authority, uid),
            ).fetchone()
            is not None
        )

    def _projection(self, conn, key, row, mapping):
        native = self.native.record(conn, key, row)
        record = native
        if mapping and mapping["acknowledged_json"] and mapping["native_json"]:
            baseline = json.loads(mapping["native_json"])
            if native["kind"] == "media_source":
                # The native slot lacks its own clock. Its admitted creation time
                # survives changes to the parent bookmark's creation metadata.
                native["created_at"] = baseline["created_at"]
            record = _preserve_wire(
                json.loads(mapping["acknowledged_json"]), baseline, native
            )
        try:
            return validate_content(record), native
        except ValueError:
            raise ReadingBookmarkHold("unsupported_content") from None

    def outgoing(self, local_id: str) -> dict | None:
        """Freeze a conditional write. A later native edit stays eligible after the receipt."""
        with self._transaction(
            write=True, domains=_TARGET_DOMAINS.get(local_id.partition(":")[0], ())
        ) as conn:
            mapping = self._mapping_for_key(conn, local_id)
            uid = mapping["portable_id"] if mapping else None
            row = self.native.row(conn, local_id)
            if row is None:
                # Ordinary removal is local; no request to delete the remote copy is generated.
                return None
            if mapping and (mapping["retired"] or not self._witnessed(conn, uid)):
                raise ReadingBookmarkHold("identity_conflict", portable_id=uid)
            review = conn.execute(
                """SELECT portable_id FROM reading_content_reviews WHERE authority_key=? AND local_key=?
                   AND reason IN ('independent_edits', 'identity_collision', 'approved_copy') LIMIT 1""",
                (self.authority, local_id),
            ).fetchone()
            if review:
                raise ReadingBookmarkHold("content_review", portable_id=review[0])
            if mapping and mapping["pending_id"]:
                frozen = json.loads(mapping["pending_json"])
                if (
                    "bookmark" in frozen
                    and self.native.parent(conn, frozen["bookmark"], portable=True)
                    is None
                ):
                    raise ReadingBookmarkHold("missing_bookmark", portable_id=uid)
                target = frozen.get("target")
                if target and (
                    self.native.targets is None
                    or self.native.targets.local(target["domain"], target["object"])
                    is None
                ):
                    raise ReadingBookmarkHold("missing_target", portable_id=uid)
                return dict(
                    id=uid,
                    expected_head=mapping["head"],
                    mutation_id=mapping["pending_id"],
                    record=frozen,
                )
            try:
                record, native = self._projection(conn, local_id, row, mapping)
            except ReadingBookmarkHold as hold:
                raise ReadingBookmarkHold(str(hold), portable_id=uid) from None
            if mapping and _encode(record) == mapping["acknowledged_json"]:
                return None
            if mapping is None:
                uid = str(uuid4())
                self._admit(conn, local_id, uid)
            if record["kind"] == "kept_copy":
                self._remember_copy_file(conn, uid, row)
            mutation = str(uuid4())
            conn.execute(
                """UPDATE reading_content_records SET pending_id=?,pending_json=?,pending_native_json=?
                   WHERE authority_key=? AND portable_id=?""",
                (mutation, _encode(record), _encode(native), self.authority, uid),
            )
            return dict(
                id=uid,
                expected_head=mapping["head"] if mapping else None,
                mutation_id=mutation,
                record=record,
            )

    def acknowledge(self, request: dict, head: str) -> None:
        uid, head, record = read_content_item(
            dict(id=request["id"], head=head, record=request["record"])
        )
        mutation = portable_id(request["mutation_id"])
        expected = request["expected_head"]
        digest = content_hash(record)
        with self._transaction(write=True) as conn:
            receipt = self._receipt(conn, uid, head)
            if receipt:
                if (
                    receipt["payload_hash"],
                    receipt["mutation_id"],
                    receipt["expected_head"],
                ) == (digest, mutation, expected):
                    return
                raise ReadingBookmarkHold("receipt_mismatch", portable_id=uid)
            mapping = self._mapping(conn, uid)
            if (
                not mapping
                or mapping["retired"]
                or mapping["pending_id"] != mutation
                or mapping["head"] != expected
                or mapping["pending_json"] != _encode(record)
            ):
                raise ReadingBookmarkHold("receipt_mismatch", portable_id=uid)
            conn.execute(
                "INSERT INTO reading_content_receipts VALUES(?,?,?,?,?,?)",
                (self.authority, uid, head, digest, mutation, expected),
            )
            conn.execute(
                """UPDATE reading_content_records SET head=?,acknowledged_json=pending_json,native_json=pending_native_json,
                   pending_id=NULL,pending_json=NULL,pending_native_json=NULL WHERE authority_key=? AND portable_id=?""",
                (head, self.authority, uid),
            )

    def _witness(self, conn, uid, key) -> str:
        row = self.native.row(conn, key)
        mapping = self._mapping_for_key(conn, key) if key else None
        try:
            projection = self.native.record(conn, key, row) if row else None
        except ReadingBookmarkHold as hold:
            projection = str(hold)
        snapshot = [
            projection,
            dict(row) if row else None,
            dict(mapping) if mapping else None,
            self._witnessed(conn, mapping["portable_id"]) if mapping else None,
            uid,
            key,
        ]
        return sha256(_encode(snapshot).encode()).hexdigest()

    def _review(self, conn, uid):
        return conn.execute(
            "SELECT * FROM reading_content_reviews WHERE authority_key=? AND portable_id=?",
            (self.authority, uid),
        ).fetchone()

    def _hold(self, conn, uid, head, record, key, reason):
        if reason == "identity_collision" and not self._mapping_for_key(conn, key):
            # The review's witness must also expire after deleting and recreating
            # a pre-enrollment candidate with the same ID and values.
            self._admit(conn, key, str(uuid4()))
        conn.execute(
            """INSERT INTO reading_content_reviews(authority_key,portable_id,head,record_json,local_key,witness,reason)
               VALUES(?,?,?,?,?,?,?) ON CONFLICT(authority_key,portable_id) DO UPDATE SET head=excluded.head,
               record_json=excluded.record_json,local_key=excluded.local_key,witness=excluded.witness,reason=excluded.reason""",
            (
                self.authority,
                uid,
                head,
                _encode(record),
                key,
                self._witness(conn, uid, key),
                reason,
            ),
        )
        return "needs_bytes" if reason in ("needs_bytes", "approved_copy") else "held"

    def _clear_review(self, conn, uid):
        conn.execute(
            "DELETE FROM reading_content_reviews WHERE authority_key=? AND portable_id=?",
            (self.authority, uid),
        )

    def _retire(self, conn, uid, head, mapping):
        if not mapping:
            conn.execute(
                "INSERT INTO reading_content_records(authority_key,portable_id) VALUES(?,?)",
                (self.authority, uid),
            )
        conn.execute(
            "UPDATE reading_content_records SET retired=1,head=? WHERE authority_key=? AND portable_id=?",
            (head, self.authority, uid),
        )
        conn.execute(
            "INSERT INTO reading_content_receipts VALUES(?,?,?,'retired',NULL,NULL)",
            (self.authority, uid, head),
        )
        self._clear_review(conn, uid)
        return (
            "held"
            if mapping and self.native.row(conn, mapping["local_key"])
            else "unchanged"
        )

    def apply(
        self,
        id: str,
        head: str,
        record: dict | None,
        *,
        staged_copy: CaptureOfflineCopy | None = None,
    ) -> str:
        """Install a clean child or persist its full pending definition and native witness."""
        uid, head, record = read_content_item(dict(id=id, head=head, record=record))
        domains = _TARGET_DOMAINS.get(record["kind"], ()) if record else ()
        with self._transaction(write=True, domains=domains) as conn:
            return self._apply(conn, uid, head, record, staged_copy)

    def _apply(self, conn, uid, head, record, staged_copy=None, *, choice=None):
        mapping = self._mapping(conn, uid)
        key = mapping["local_key"] if mapping else None
        receipt = self._receipt(conn, uid, head)
        digest = content_hash(record) if record is not None else "retired"
        repair = False
        if receipt:
            if receipt["payload_hash"] != digest or mapping["head"] != head:
                return "held"
            row = self.native.row(conn, key)
            if record is None:
                return "held" if row else "unchanged"
            if not self._witnessed(conn, uid) or mapping["retired"]:
                return "held"
            if row:
                return "unchanged"
            repair = (
                record["kind"] == "kept_copy"
                and not mapping["pending_id"]
                and self._failed_copy(conn, uid)
            )
            if not repair:
                return "held"
        if record is None:
            return self._retire(conn, uid, head, mapping)
        if mapping and mapping["retired"]:
            return "held"
        # Native inserts, adoption and receipt form one unit. If a dependency cannot
        # be installed, roll back any partial changes before committing the review.
        conn.execute("SAVEPOINT apply_content")
        try:
            if not key:
                key = self.native.local_key(conn, uid, record)
            row = self.native.row(conn, key)
            previous = self._mapping_for_key(conn, key)
            if not choice and record["kind"] == "kept_copy":
                approval = self._review(conn, uid)
                if (
                    approval
                    and approval["reason"] == "approved_copy"
                    and approval["head"] == head
                    and approval["record_json"] == _encode(record)
                    and approval["witness"] == self._witness(conn, uid, key)
                ):
                    choice = "home"
            if mapping and not repair:
                if not row or not self._witnessed(conn, uid):
                    raise ReadingBookmarkHold("local_removed")
                if record["kind"] != key.partition(":")[0]:
                    raise ReadingBookmarkHold("identity_conflict")
                if mapping["acknowledged_json"] and json.loads(
                    mapping["acknowledged_json"]
                ).get("bookmark") != record.get("bookmark"):
                    raise ReadingBookmarkHold("identity_conflict")
                current, _ = self._projection(conn, key, row, mapping)
                if not choice and (
                    mapping["pending_id"]
                    or _encode(current) != mapping["acknowledged_json"]
                ):
                    raise ReadingBookmarkHold("independent_edits")
            elif row:
                if previous and (
                    previous["head"]
                    or previous["retired"]
                    or not self._witnessed(conn, previous["portable_id"])
                ):
                    raise ReadingBookmarkHold("distinct_identity")
                if not choice:
                    raise ReadingBookmarkHold("identity_collision")
                if previous:
                    # An unacknowledged first-link attempt keeps its immutable local
                    # history, but no longer owns the explicitly adopted native slot.
                    conn.execute(
                        "UPDATE reading_content_records SET retired=1,local_key=NULL WHERE authority_key=? AND portable_id=?",
                        (self.authority, previous["portable_id"]),
                    )
            pending, pending_id = None, None
            if choice == "local":
                # Freeze the exact inspected local spelling against the observed home
                # head. A later edit belongs to a separate conditional mutation.
                current, native = self._projection(conn, key, row, previous)
                if _encode(current) != _encode(record):
                    pending, pending_id = _encode(current), str(uuid4())
            else:
                self.native.install(conn, key, record, staged_copy)
                native = self.native.record(conn, key, self.native.row(conn, key))
            if not mapping:
                self._admit(conn, key, uid)
            if record["kind"] == "kept_copy" and choice != "local":
                self._remember_copy_file(conn, uid, self.native.row(conn, key))
            if not repair:
                conn.execute(
                    "INSERT INTO reading_content_receipts VALUES(?,?,?,?,NULL,NULL)",
                    (self.authority, uid, head, digest),
                )
            conn.execute(
                """UPDATE reading_content_records SET head=?,acknowledged_json=?,native_json=?,
                   pending_id=?,pending_json=?,pending_native_json=? WHERE authority_key=? AND portable_id=?""",
                (
                    head,
                    _encode(record),
                    _encode(native),
                    pending_id,
                    pending,
                    _encode(native) if pending else None,
                    self.authority,
                    uid,
                ),
            )
            self._clear_review(conn, uid)
        except (
            ReadingBookmarkHold,
            CollectionsCaptureError,
            sqlite3.IntegrityError,
        ) as error:
            conn.execute("ROLLBACK TO apply_content")
            reason = (
                "identity_conflict"
                if isinstance(error, sqlite3.IntegrityError)
                else str(error)
            )
            if reason == "needs_bytes" and choice == "home":
                reason = "approved_copy"
            return self._hold(conn, uid, head, record, key, reason)
        finally:
            conn.execute("RELEASE apply_content")
        return "applied"

    def reviews(self) -> list[dict]:
        """Describe the exact held remote definition, its native candidate and the available decision."""
        with self._transaction(
            write=False, domains=("notes.note", "media.item")
        ) as conn:
            reviews = conn.execute(
                "SELECT * FROM reading_content_reviews WHERE authority_key=? ORDER BY portable_id",
                (self.authority,),
            )
            result = []
            for review in reviews:
                key, uid = review["local_key"], review["portable_id"]
                row = self.native.row(conn, key)
                local = None
                previous = self._mapping_for_key(conn, key) if row else None
                if row:
                    try:
                        local, _ = self._projection(conn, key, row, previous)
                    except ReadingBookmarkHold:
                        pass
                actionable = (
                    local is not None
                    and review["reason"] in ("independent_edits", "identity_collision")
                    and review["witness"] == self._witness(conn, uid, key)
                )
                result.append(
                    dict(
                        id=uid,
                        head=review["head"],
                        local_id=key,
                        previous_id=previous["portable_id"] if previous else None,
                        reason=review["reason"],
                        witness=review["witness"],
                        record=json.loads(review["record_json"]),
                        local=local,
                        actionable=actionable,
                    )
                )
            return result

    def resolve(self, id: str, head: str, witness: str, choice: str) -> str:
        """Adopt the inspected home or local version only while both witnesses match."""
        uid = portable_id(id)
        if choice not in ("local", "home"):
            raise ValueError("Invalid Reading List decision")
        with self._transaction(
            write=True, domains=("notes.note", "media.item")
        ) as conn:
            review = self._review(conn, uid)
            if (
                not review
                or review["reason"] not in ("independent_edits", "identity_collision")
                or review["head"] != head
                or review["witness"] != witness
                or self._witness(conn, uid, review["local_key"]) != witness
            ):
                return "held"
            return self._apply(
                conn, uid, head, json.loads(review["record_json"]), choice=choice
            )

    def retry_pending(self) -> None:
        """Reconcile locally available dependencies using the exact durable remote definitions."""
        for review in self.reviews():
            if review["reason"] in ("missing_bookmark", "missing_target"):
                self.apply(review["id"], review["head"], review["record"])
