"""Exchange a bookmark projection through one authority's native Reading List."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from uuid import UUID, uuid4

from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    bookmark_hash,
    portable_id,
    read_item,
    validate_bookmark,
)

from .collections_capture_models import CollectionsCaptureError
from .collections_capture_repository import (
    CollectionsCaptureRepository,
    _canonicalize_url,
)


def _encode(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _portable_for_local(local_id: str) -> str:
    # Native captures already have random UUIDs. Older imported IDs get a
    # fresh identity, persisted in the same transaction as the first send.
    try:
        native = UUID(local_id.removeprefix("capture-"))
    except ValueError:
        native = None
    if native is not None and local_id == f"capture-{native.hex}":
        return str(native)
    return str(uuid4())


class ReadingBookmarkOwner:
    """Keep receipts, outbound intents, and native mutations in one SQLite owner."""

    def __init__(
        self,
        repository: CollectionsCaptureRepository,
        binding: str,
        check: Callable[[], None],
    ) -> None:
        if not isinstance(binding, str) or not binding.strip():
            raise ValueError("Missing Reading List enrollment")
        self.repository = repository
        self.db = repository.db
        self.authority = repository.authority_key
        self.binding = binding
        self.check = check

    def bind(self) -> None:
        """Associate this Local capture authority with its verified home once."""
        with self.db.transaction() as conn:
            self.check()
            conn.execute(
                "INSERT INTO reading_bookmark_bindings(authority_key,binding) VALUES(?,?) "
                "ON CONFLICT(authority_key) DO NOTHING",
                (self.authority, self.binding),
            )
            self._bound(conn)
            self.check()

    def _current_binding(self, conn: sqlite3.Connection) -> str | None:
        row = conn.execute(
            "SELECT binding FROM reading_bookmark_bindings WHERE authority_key=?",
            (self.authority,),
        ).fetchone()
        return None if row is None else row[0]

    def can_bind(self) -> bool:
        """Check the selected home before enabling any data or consent on it."""
        with self.db.read_transaction() as conn:
            self.check()
            possible = self._current_binding(conn) in (None, self.binding)
            self.check()
            return possible

    def _bound(self, conn: sqlite3.Connection) -> None:
        if self._current_binding(conn) != self.binding:
            raise ValueError("reading_binding_changed")

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with self.db.transaction() if write else self.db.read_transaction() as conn:
            self.check()
            self._bound(conn)
            yield conn
            self.check()

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        """List a bounded keyset page including previously admitted purged rows."""
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid local bookmark page")
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                """SELECT capture_id FROM collection_capture_items
                   WHERE authority_key=? AND capture_id>? AND purge_state IS NULL
                   UNION SELECT local_id FROM reading_bookmark_records
                   WHERE authority_key=? AND local_id>? ORDER BY 1 LIMIT ?""",
                (self.authority, after, self.authority, after, limit),
            )
            return [row[0] for row in rows]

    def local_only_counts(self) -> dict[str, int]:
        """Count richer local data without opening any managed files."""
        with self.db.read_transaction() as conn:
            self.check()
            rows = conn.execute(
                """SELECT
                  (SELECT COUNT(*) FROM collection_capture_highlights WHERE authority_key=:owner) AS highlights,
                  (SELECT COUNT(*) FROM collection_capture_note_links WHERE authority_key=:owner) AS linked_notes,
                  (SELECT COUNT(*) FROM collection_capture_saved_searches WHERE authority_key=:owner) AS saved_searches,
                  (SELECT COUNT(*) FROM collection_capture_offline_files WHERE authority_key=:owner
                   AND state='ready') AS offline_copies,
                  (SELECT COUNT(*) FROM collection_capture_items WHERE authority_key=:owner AND purge_state IS NULL
                   AND media_item_id IS NOT NULL) AS media_provenance,
                  (SELECT COUNT(*) FROM collection_capture_items WHERE authority_key=:owner AND purge_state IS NULL
                   AND (text_content IS NOT NULL OR clean_html IS NOT NULL OR byline IS NOT NULL)) AS readable_content,
                  (SELECT COUNT(*) FROM library_collections) AS legacy_collections,
                  (SELECT COUNT(*) FROM library_collection_items) AS legacy_memberships""",
                {"owner": self.authority},
            ).fetchone()
            self.check()
            return dict(rows)

    def _native(self, conn: sqlite3.Connection, local_id: str) -> sqlite3.Row | None:
        return conn.execute(
            """SELECT submitted_url AS url,canonical_url,title,summary,freeform_note AS note,
                      status,favorite,published_at,read_at,created_at,purge_state,processing_state,revision
               FROM collection_capture_items WHERE authority_key=? AND capture_id=?""",
            (self.authority, local_id),
        ).fetchone()

    def _record(
        self,
        conn: sqlite3.Connection,
        local_id: str,
        row: sqlite3.Row,
        *,
        uid: str | None = None,
    ) -> dict:
        tags = self.repository._tags_for_ids(conn, [local_id]).get(local_id, ())
        record = dict(row)
        del record["purge_state"], record["processing_state"], record["revision"]
        record.update(tags=list(tags), favorite=bool(row["favorite"]))
        try:
            return validate_bookmark(record)
        except ValueError:
            raise ReadingBookmarkHold(
                "reading_unrepresentable", portable_id=uid
            ) from None

    def _witnessed(self, conn: sqlite3.Connection, local_id: str) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM reading_bookmark_rows WHERE authority_key=? AND local_id=?",
                (self.authority, local_id),
            ).fetchone()
            is not None
        )

    def _remember(self, conn: sqlite3.Connection, local_id: str, uid: str) -> None:
        conn.execute(
            "INSERT INTO reading_bookmark_records(authority_key,local_id,portable_id) VALUES(?,?,?)",
            (self.authority, local_id, uid),
        )

    def _witness(self, conn: sqlite3.Connection, local_id: str) -> None:
        conn.execute(
            "INSERT INTO reading_bookmark_rows(authority_key,local_id) VALUES(?,?)",
            (self.authority, local_id),
        )

    def _has_tombstone(self, conn: sqlite3.Connection, uid: str) -> bool:
        return (
            conn.execute(
                """SELECT 1 FROM reading_bookmark_receipts
               WHERE authority_key=? AND portable_id=? AND payload_hash IS NULL LIMIT 1""",
                (self.authority, uid),
            ).fetchone()
            is not None
        )

    def outgoing(self, local_id: str) -> dict | None:
        """Freeze one mutation for retry; edits after freezing become a later mutation."""
        with self._transaction(write=True) as conn:
            mapping = conn.execute(
                "SELECT * FROM reading_bookmark_records WHERE authority_key=? AND local_id=?",
                (self.authority, local_id),
            ).fetchone()
            uid = mapping["portable_id"] if mapping else None
            native = self._native(conn, local_id)
            if native is None or native["purge_state"] is not None:
                if mapping and (mapping["acknowledged_hash"] or mapping["pending_id"]):
                    raise ReadingBookmarkHold("reading_local_deleted", portable_id=uid)
                return None
            if mapping:
                if not self._witnessed(conn, local_id) or self._has_tombstone(
                    conn, uid
                ):
                    raise ReadingBookmarkHold(
                        "reading_identity_conflict", portable_id=uid
                    )
                if mapping["pending_id"]:
                    return dict(
                        id=uid,
                        expected_head=mapping["head"],
                        mutation_id=mapping["pending_id"],
                        record=json.loads(mapping["pending_json"]),
                    )
            record = self._record(conn, local_id, native, uid=uid)
            if mapping and mapping["acknowledged_hash"] == bookmark_hash(record):
                return None
            if mapping is None:
                uid = _portable_for_local(local_id)
                try:
                    self._remember(conn, local_id, uid)
                except sqlite3.IntegrityError:
                    raise ReadingBookmarkHold("reading_identity_conflict") from None
                self._witness(conn, local_id)
            mutation = str(uuid4())
            conn.execute(
                "UPDATE reading_bookmark_records SET pending_id=?,pending_json=? WHERE authority_key=? AND local_id=?",
                (mutation, _encode(record), self.authority, local_id),
            )
            return dict(
                id=uid,
                expected_head=mapping["head"] if mapping else None,
                mutation_id=mutation,
                record=record,
            )

    def _mapping(self, conn: sqlite3.Connection, uid: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM reading_bookmark_records WHERE authority_key=? AND portable_id=?",
            (self.authority, uid),
        ).fetchone()

    def _receipt(
        self, conn: sqlite3.Connection, uid: str, head: str
    ) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM reading_bookmark_receipts WHERE authority_key=? AND portable_id=? AND head=?",
            (self.authority, uid, head),
        ).fetchone()

    def _save_receipt(
        self,
        conn: sqlite3.Connection,
        uid: str,
        head: str,
        digest: str | None,
        *,
        mutation: str | None = None,
        expected: str | None = None,
    ) -> None:
        conn.execute(
            """INSERT INTO reading_bookmark_receipts
               (authority_key,portable_id,head,payload_hash,mutation_id,expected_head) VALUES(?,?,?,?,?,?)""",
            (self.authority, uid, head, digest, mutation, expected),
        )

    def acknowledge(self, request: dict, head: str) -> None:
        """Accept the exact immutable send, even if the native owner has since changed."""
        uid, head, record = read_item(
            dict(id=request["id"], head=head, record=request["record"])
        )
        mutation = portable_id(request["mutation_id"])
        expected = request["expected_head"]
        digest = bookmark_hash(record)
        with self._transaction(write=True) as conn:
            receipt = self._receipt(conn, uid, head)
            if receipt is not None:
                if (
                    receipt["payload_hash"],
                    receipt["mutation_id"],
                    receipt["expected_head"],
                ) == (digest, mutation, expected):
                    return
                raise ReadingBookmarkHold("reading_receipt_mismatch", portable_id=uid)
            mapping = self._mapping(conn, uid)
            if (
                mapping is None
                or mapping["head"] != expected
                or mapping["pending_id"] != mutation
                or mapping["pending_json"] != _encode(record)
                or self._has_tombstone(conn, uid)
            ):
                raise ReadingBookmarkHold(
                    "reading_receipt_mismatch", portable_id=uid if mapping else None
                )
            self._save_receipt(
                conn, uid, head, digest, mutation=mutation, expected=expected
            )
            conn.execute(
                """UPDATE reading_bookmark_records SET head=?,acknowledged_hash=?,pending_id=NULL,pending_json=NULL
                   WHERE authority_key=? AND portable_id=?""",
                (head, digest, self.authority, uid),
            )

    def apply(self, id: str, head: str, record: dict | None) -> str:
        """Apply one clean bookmark and its receipt atomically; hold conflicting owners."""
        uid, head, record = read_item(dict(id=id, head=head, record=record))
        try:
            with self._transaction(write=True) as conn:
                return self._apply(conn, uid, head, record)
        except (ReadingBookmarkHold, sqlite3.IntegrityError):
            return "held"

    def _apply(
        self, conn: sqlite3.Connection, uid: str, head: str, record: dict | None
    ) -> str:
        mapping = self._mapping(conn, uid)
        local_id = mapping["local_id"] if mapping else f"capture-{UUID(uid).hex}"
        native = self._native(conn, local_id)
        if record is not None and self._has_tombstone(conn, uid):
            return "held"
        digest = bookmark_hash(record) if record is not None else None
        receipt = self._receipt(conn, uid, head)
        if receipt is not None:
            if (
                receipt["payload_hash"] != digest
                or mapping["head"] != head
                or (record is None and native is not None)
                or (
                    record is not None
                    and (
                        native is None
                        or native["purge_state"] is not None
                        or not self._witnessed(conn, local_id)
                    )
                )
            ):
                return "held"
            return "unchanged"
        if record is None:
            # A remote tombstone fences every future send/replay of this identity.
            # Recording it never changes, purges, or detaches the user's capture.
            if mapping is None:
                self._remember(conn, local_id, uid)
            self._save_receipt(conn, uid, head, None)
            if native is not None or (mapping and mapping["pending_id"]):
                return "held"
        else:
            if mapping is None:
                if native is not None:
                    return "held"
                self._remember(conn, local_id, uid)
            elif (
                native is None
                or native["purge_state"] is not None
                or mapping["pending_id"]
                or not self._witnessed(conn, local_id)
                or bookmark_hash(self._record(conn, local_id, native))
                != mapping["acknowledged_hash"]
            ):
                return "held"
            if mapping is None or mapping["acknowledged_hash"] != digest:
                self._install(conn, local_id, native, record)
            if mapping is None:
                self._witness(conn, local_id)
            self._save_receipt(conn, uid, head, digest)
        conn.execute(
            "UPDATE reading_bookmark_records SET head=?,acknowledged_hash=? WHERE authority_key=? AND portable_id=?",
            (head, digest, self.authority, uid),
        )
        return "unchanged" if record is None else "applied"

    def _install(
        self,
        conn: sqlite3.Connection,
        local_id: str,
        native: sqlite3.Row | None,
        record: dict,
    ) -> None:
        # Native saves upsert by URL and can start extraction. Replicas must
        # preserve distinct identities and never acquire URL fetch authority.
        try:
            canonical, domain = _canonicalize_url(record["canonical_url"])
        except CollectionsCaptureError:
            raise ReadingBookmarkHold("reading_unrepresentable") from None
        if canonical != record["canonical_url"]:
            raise ReadingBookmarkHold("reading_unrepresentable")
        values = {
            **record,
            "authority": self.authority,
            "local_id": local_id,
            "domain": domain,
            "updated_at": self.repository._clock(),
        }
        if native is None:
            conn.execute(
                """INSERT INTO collection_capture_items
                   (authority_key,capture_id,submitted_url,canonical_url,domain,title,summary,freeform_note,status,
                    favorite,published_at,read_at,created_at,updated_at,processing_state,url_provenance)
                   VALUES(:authority,:local_id,:url,:canonical_url,:domain,:title,:summary,:note,:status,
                          :favorite,:published_at,:read_at,:created_at,:updated_at,'ready','unknown')""",
                values,
            )
        else:
            # A queued worker reads the URL when it claims the capture. Changing
            # it here would turn previously scheduled local work into a fetch
            # of a peer-supplied URL.
            if (
                native["processing_state"] in {"queued", "processing"}
                and native["url"] != record["url"]
            ):
                raise ReadingBookmarkHold("reading_extraction_in_progress")
            conn.execute(
                """UPDATE collection_capture_items SET
                     url_provenance=CASE WHEN submitted_url=:url AND canonical_url=:canonical_url
                                         THEN url_provenance ELSE 'unknown' END,
                     submitted_url=:url,canonical_url=:canonical_url,domain=:domain,title=:title,summary=:summary,
                     freeform_note=:note,status=:status,favorite=:favorite,published_at=:published_at,read_at=:read_at,
                     created_at=:created_at,updated_at=:updated_at,revision=revision+1
                   WHERE authority_key=:authority AND capture_id=:local_id""",
                values,
            )
        self.repository._replace_tags(conn, local_id, record["tags"])
        # Display spelling is shared by all local captures using a normalized tag.
        if self._record(conn, local_id, self._native(conn, local_id)) != record:
            raise ReadingBookmarkHold("reading_projection_conflict")

    def _review_candidate(self, conn, uid, record):
        mapped = self._mapping(conn, uid)
        if self._has_tombstone(conn, uid):
            return None
        if mapped is None:
            matches = conn.execute(
                """SELECT capture_id FROM collection_capture_items WHERE authority_key=?
                   AND purge_state IS NULL AND (canonical_url=? OR capture_id=?) LIMIT 2""",
                (self.authority, record["canonical_url"], f"capture-{UUID(uid).hex}"),
            ).fetchall()
            if len(matches) != 1:
                return None
            local_id = matches[0][0]
            mapped = conn.execute(
                "SELECT * FROM reading_bookmark_records WHERE authority_key=? AND local_id=?",
                (self.authority, local_id),
            ).fetchone()
            # Rebinding an independently acknowledged identity would merge two
            # distinct home objects and strand its children.
            if mapped and (
                mapped["head"] or self._has_tombstone(conn, mapped["portable_id"])
            ):
                return None
        else:
            local_id = mapped["local_id"]
        native = self._native(conn, local_id)
        if (
            native is None
            or native["purge_state"] is not None
            or (mapped and not self._witnessed(conn, local_id))
        ):
            return None
        local = self._record(conn, local_id, native)
        proof = [local_id, native["revision"], local, list(mapped) if mapped else None]
        witness = sha256(_encode(proof).encode("utf-8")).hexdigest()
        return local_id, local, mapped, witness

    def remember_review(self, uid: str, head: str, record: dict) -> None:
        """Keep both populated bookmark versions available for explicit adoption."""
        uid, head, record = read_item(dict(id=uid, head=head, record=record))
        with self._transaction(write=True) as conn:
            candidate = self._review_candidate(conn, uid, record)
            if candidate is not None:
                local_id, _, mapping, witness = candidate
                if mapping is None:
                    # A capture created during the scan has no outbound intent
                    # yet. Pin its row before presenting the adoption decision.
                    self._remember(conn, local_id, str(uuid4()))
                    self._witness(conn, local_id)
                    witness = self._review_candidate(conn, uid, record)[3]
                conn.execute(
                    """INSERT INTO reading_bookmark_reviews
                       (authority_key,portable_id,local_id,head,witness,record_json) VALUES(?,?,?,?,?,?)
                       ON CONFLICT(authority_key,portable_id) DO UPDATE SET
                       local_id=excluded.local_id,head=excluded.head,witness=excluded.witness,
                       record_json=excluded.record_json""",
                    (self.authority, uid, local_id, head, witness, _encode(record)),
                )

    def reviews(self) -> list[dict]:
        """Return actionable, witnessed bookmarks in this user's library."""
        with self._transaction(write=False) as conn:
            result = []
            for row in conn.execute(
                "SELECT * FROM reading_bookmark_reviews WHERE authority_key=? ORDER BY portable_id",
                (self.authority,),
            ):
                uid, record = row["portable_id"], json.loads(row["record_json"])
                try:
                    candidate = self._review_candidate(conn, uid, record)
                except ReadingBookmarkHold:
                    continue
                if candidate is None or candidate[3] != row["witness"]:
                    continue
                local_id, local, mapped, witness = candidate
                result.append(
                    dict(
                        id=uid,
                        head=row["head"],
                        local_id=local_id,
                        record=record,
                        local=local,
                        witness=witness,
                        reason="bookmark_collision",
                        previous_id=mapped["portable_id"] if mapped else None,
                    )
                )
            return result

    def resolve(self, uid: str, head: str, witness: str, choice: str) -> None:
        """Adopt the reviewed home identity and apply the chosen bookmark version."""
        with self._transaction(write=True) as conn:
            row = conn.execute(
                """SELECT * FROM reading_bookmark_reviews WHERE authority_key=? AND portable_id=?
                   AND head=? AND witness=?""",
                (self.authority, uid, head, witness),
            ).fetchone()
            if row is None or choice not in ("local", "home"):
                raise ReadingBookmarkHold("reading_review_changed")
            record = json.loads(row["record_json"])
            candidate = self._review_candidate(conn, uid, record)
            if (
                candidate is None
                or candidate[0] != row["local_id"]
                or candidate[3] != witness
            ):
                raise ReadingBookmarkHold("reading_review_changed")
            local_id, _, mapped, _ = candidate
            if mapped is not None and mapped["portable_id"] != uid:
                conn.execute(
                    "DELETE FROM reading_bookmark_records WHERE authority_key=? AND portable_id=?",
                    (self.authority, mapped["portable_id"]),
                )
                mapped = None
            if mapped is None:
                self._remember(conn, local_id, uid)
                self._witness(conn, local_id)
            if choice == "home":
                self._install(conn, local_id, self._native(conn, local_id), record)
            digest = bookmark_hash(record)
            receipt = self._receipt(conn, uid, head)
            if receipt is None:
                self._save_receipt(conn, uid, head, digest)
            elif receipt["payload_hash"] != digest:
                raise ReadingBookmarkHold("reading_review_changed")
            conn.execute(
                """UPDATE reading_bookmark_records SET head=?,acknowledged_hash=?,pending_id=NULL,pending_json=NULL
                   WHERE authority_key=? AND portable_id=?""",
                (head, digest, self.authority, uid),
            )
            conn.execute(
                "DELETE FROM reading_bookmark_reviews WHERE authority_key=? AND portable_id=?",
                (self.authority, uid),
            )
