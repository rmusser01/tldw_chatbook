"""Manual sync state stored atomically beside the native personal collection."""

from __future__ import annotations

from contextlib import contextmanager
import json
from uuid import uuid4

from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    fingerprint,
    validate_record,
)
from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id,
    read_item,
)

from .personal_collections import encode


def _native_revision(head: str | None) -> int | None:
    """Extract the native revision when the home supplies a versioned collection head."""
    prefix, _, digest = (head or "").partition(".sha256:")
    if (
        prefix.isascii()
        and prefix.isdigit()
        and len(prefix) <= 19
        and len(digest) == 64
    ):
        return int(prefix)
    return None


class PersonalCollectionSync:
    """One home binding per local authority and distinct consent per installation."""

    def __init__(self, library, binding, selection_key, check):
        if not all(
            isinstance(part, str) and part.strip() for part in (binding, selection_key)
        ):
            raise ValueError("Missing personal collections enrollment")
        self.library = library
        self.authority = library.authority
        self.binding = binding
        self.selection_key = selection_key
        self.check = check

    def _binding(self, conn):
        row = conn.execute(
            "SELECT binding FROM personal_collection_bindings WHERE authority_key=?",
            (self.authority,),
        ).fetchone()
        return row[0] if row else None

    def _selected(self, conn):
        return bool(
            conn.execute(
                "SELECT 1 FROM personal_collection_bindings b JOIN personal_collection_selections s USING(authority_key) "
                "WHERE b.authority_key=? AND b.binding=? AND s.selection_key=?",
                (self.authority, self.binding, self.selection_key),
            ).fetchone()
        )

    def can_bind(self) -> bool:
        """Return whether this authority is unclaimed or already bound to this home."""
        with self.library.transaction(write=False) as conn:
            self.check()
            return self._binding(conn) in (None, self.binding)

    def selected(self) -> bool:
        with self.library.transaction(write=False) as conn:
            self.check()
            return self._selected(conn)

    def select(self) -> None:
        """Bind the home and enroll only this installation in the same transaction."""
        with self.library.transaction(write=True) as conn:
            self.check()
            conn.execute(
                "INSERT INTO personal_collection_bindings VALUES(?,?) ON CONFLICT DO NOTHING",
                (self.authority, self.binding),
            )
            if self._binding(conn) != self.binding:
                raise ValueError("Personal collections are linked to another home.")
            conn.execute(
                "INSERT INTO personal_collection_selections VALUES(?,?) ON CONFLICT DO NOTHING",
                (self.authority, self.selection_key),
            )
            self.check()

    @contextmanager
    def _transaction(self, *, write):
        with self.library.transaction(write=write) as conn:
            self.check()
            if not self._selected(conn):
                raise ValueError(
                    "Personal collections are not selected for this home and installation."
                )
            yield conn
            self.check()

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid local personal collections page")
        with self._transaction(write=False) as conn:
            return [
                row[0]
                for row in conn.execute(
                    "SELECT collection_id FROM personal_collection_items WHERE authority_key=? AND collection_id>? "
                    "ORDER BY collection_id LIMIT ?",
                    (self.authority, after, limit),
                )
            ]

    def _state(self, conn, uid):
        return conn.execute(
            "SELECT * FROM personal_collection_sync WHERE authority_key=? AND collection_id=?",
            (self.authority, uid),
        ).fetchone()

    def acknowledged_head(self, uid: str) -> str | None:
        """Read the local version against which the home must prove descent."""
        with self._transaction(write=False) as conn:
            state = self._state(conn, portable_id(uid))
            return state["head"] if state else None

    def _ensure_state(self, conn, uid):
        conn.execute(
            "INSERT INTO personal_collection_sync(authority_key,collection_id) VALUES(?,?) "
            "ON CONFLICT DO NOTHING",
            (self.authority, uid),
        )

    def _receipt(self, conn, uid, head):
        return conn.execute(
            "SELECT * FROM personal_collection_receipts WHERE authority_key=? AND collection_id=? "
            "AND head=?",
            (self.authority, uid, head),
        ).fetchone()

    def _accept(
        self, conn, uid, head, record, revision, *, mutation=None, expected=None
    ):
        conn.execute(
            "INSERT INTO personal_collection_receipts VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(authority_key,collection_id,head) DO NOTHING",
            (self.authority, uid, head, fingerprint(record), mutation, expected),
        )
        conn.execute(
            "UPDATE personal_collection_sync SET head=?, acknowledged_revision=?, pending_id=NULL, "
            "pending_revision=NULL, pending_json=NULL WHERE authority_key=? AND collection_id=?",
            (head, revision, self.authority, uid),
        )
        conn.execute(
            "DELETE FROM personal_collection_reviews WHERE authority_key=? AND collection_id=?",
            (self.authority, uid),
        )

    def _stage(self, conn, uid, row):
        conn.execute(
            "UPDATE personal_collection_sync SET pending_id=?, pending_revision=?, pending_json=? "
            "WHERE authority_key=? AND collection_id=?",
            (str(uuid4()), row["revision"], row["record_json"], self.authority, uid),
        )

    def outgoing(self, id: str) -> dict | None:
        """Freeze the exact native version, including its revision, for restart-safe replay."""
        uid = portable_id(id)
        with self._transaction(write=True) as conn:
            row = self.library._row(conn, uid)
            if row is None or self._review(conn, uid):
                return None
            self._ensure_state(conn, uid)
            state = self._state(conn, uid)
            if not state["pending_id"]:
                if state["acknowledged_revision"] == row["revision"]:
                    return None
                self._stage(conn, uid, row)
                state = self._state(conn, uid)
            return dict(
                id=uid,
                expected_head=state["head"],
                mutation_id=state["pending_id"],
                record=validate_record(json.loads(state["pending_json"])),
            )

    def acknowledge(self, request: dict, head: str) -> None:
        """Accept only this exact frozen mutation and leave newer native edits pending."""
        uid, head, record = read_item(
            dict(id=request["id"], head=head, record=request["record"]),
            validate=validate_record,
        )
        if record is None:
            raise ValueError(
                "Personal collections require an archived or active record."
            )
        expected, mutation = (
            request["expected_head"],
            portable_id(request["mutation_id"]),
        )
        with self._transaction(write=True) as conn:
            receipt = self._receipt(conn, uid, head)
            state = self._state(conn, uid)
            if receipt:
                if receipt["payload_hash"] != fingerprint(record):
                    raise ReadingBookmarkHold(
                        "Personal collection receipt changed.", portable_id=uid
                    )
                if (receipt["mutation_id"], receipt["expected_head"]) == (
                    mutation,
                    expected,
                ):
                    return
                if state["head"] == head and state["pending_id"] is None:
                    return
            if not state or (
                state["pending_id"],
                state["head"],
                state["pending_json"],
            ) != (mutation, expected, encode(record)):
                raise ReadingBookmarkHold(
                    "Personal collection write no longer matches.", portable_id=uid
                )
            self._accept(
                conn,
                uid,
                head,
                record,
                state["pending_revision"],
                mutation=mutation,
                expected=expected,
            )

    def _review(self, conn, uid):
        return conn.execute(
            "SELECT * FROM personal_collection_reviews WHERE authority_key=? AND collection_id=?",
            (self.authority, uid),
        ).fetchone()

    def _hold(self, conn, uid, head, record, revision, reason):
        previous = self._review(conn, uid)
        encoded = encode(record) if record is not None else None
        if previous and previous["head"] == head and previous["record_json"] != encoded:
            raise ValueError(
                "The home returned different records for one collection revision."
            )
        conn.execute(
            "INSERT INTO personal_collection_reviews VALUES (?,?,?,?,?,?) ON CONFLICT(authority_key,collection_id) "
            "DO UPDATE SET head=excluded.head, record_json=excluded.record_json, local_revision=excluded.local_revision, "
            "reason=excluded.reason",
            (self.authority, uid, head, encoded, revision, reason),
        )
        return "held"

    def review_missing(self, observed: set[str]) -> set[str]:
        """After a complete home scan, retain previously acknowledged missing collections for review."""
        missing = set()
        with self._transaction(write=True) as conn:
            rows = conn.execute(
                "SELECT s.collection_id,i.revision FROM personal_collection_sync s "
                "JOIN personal_collection_items i USING(authority_key,collection_id) "
                "LEFT JOIN personal_collection_reviews r USING(authority_key,collection_id) "
                "WHERE s.authority_key=? AND (s.head IS NOT NULL OR r.collection_id IS NOT NULL)",
                (self.authority,),
            )
            for uid, revision in rows:
                if uid not in observed:
                    self._hold(conn, uid, None, None, revision, "missing_from_home")
                    missing.add(uid)
        return missing

    def apply(
        self,
        id: str,
        head: str,
        record: dict | None,
        *,
        lineage: tuple[str | None, bool] | None = None,
    ) -> str:
        """Install a clean version or store both versions for a witnessed decision."""
        uid, head, record = read_item(
            dict(id=id, head=head, record=record), validate=validate_record
        )
        if record is None:
            raise ValueError(
                "Personal collections require an archived or active record."
            )
        with self._transaction(write=True) as conn:
            receipt = self._receipt(conn, uid, head)
            if receipt and receipt["payload_hash"] != fingerprint(record):
                raise ValueError(
                    "The home returned different records for one collection revision."
                )
            row = self.library._row(conn, uid)
            if not row:
                if lineage and lineage[0] is not None:
                    raise ValueError("The local collection changed during the scan")
                native = self.library._insert(conn, uid, record)
                self._ensure_state(conn, uid)
            else:
                self._ensure_state(conn, uid)
                state = self._state(conn, uid)
                if lineage is not None and state["head"] != lineage[0]:
                    raise ValueError("The local collection changed during the scan")
                if state["head"] == head:
                    # A later scan can find the previously missing or divergent home restored.
                    conn.execute(
                        "DELETE FROM personal_collection_reviews WHERE authority_key=? AND collection_id=?",
                        (self.authority, uid),
                    )
                    return "unchanged"
                prior, current = _native_revision(state["head"]), _native_revision(head)
                descends = (
                    lineage is not None
                    and lineage[1]
                    and (prior is None or current is None or current > prior)
                )
                if state["head"] and (
                    not descends or prior is None or current != prior + 1
                ):
                    # Intermediate edits can change and restore a member while this device is offline.
                    conn.execute(
                        "UPDATE personal_collection_import_members SET may_link=0 WHERE authority_key=? AND "
                        "legacy_id=(SELECT legacy_id FROM personal_collection_imports WHERE authority_key=? AND collection_id=?)",
                        (self.authority, self.authority, uid),
                    )
                if state["head"] and not descends:
                    return self._hold(
                        conn, uid, head, record, row["revision"], "restored_home"
                    )
                if not state["head"]:
                    return self._hold(
                        conn, uid, head, record, row["revision"], "identity_collision"
                    )
                if (
                    state["pending_id"]
                    or state["acknowledged_revision"] != row["revision"]
                ):
                    return self._hold(
                        conn, uid, head, record, row["revision"], "independent_edits"
                    )
                native = self.library._replace(conn, uid, row["revision"], record)
            self._accept(conn, uid, head, record, native["revision"])
            return "applied"

    def _witness(self, review):
        return fingerprint(
            [
                self.binding,
                self.selection_key,
                self.authority,
                review["collection_id"],
                review["head"],
                review["local_revision"],
                review["record_json"],
            ]
        )

    def reviews(self) -> list[dict]:
        """Describe the stored home record and whether the inspected native edit is current."""
        with self._transaction(write=False) as conn:
            rows = conn.execute(
                "SELECT r.*, i.revision, i.record_json AS native_json FROM personal_collection_reviews r "
                "JOIN personal_collection_items i USING(authority_key,collection_id) "
                "WHERE r.authority_key=? ORDER BY r.collection_id",
                (self.authority,),
            )
            return [
                dict(
                    id=r["collection_id"],
                    head=r["head"],
                    record=json.loads(r["record_json"])
                    if r["record_json"] is not None
                    else None,
                    local=json.loads(r["native_json"]),
                    local_revision=r["local_revision"],
                    reason=r["reason"],
                    witness=self._witness(r),
                    actionable=r["revision"] == r["local_revision"],
                )
                for r in rows
            ]

    def resolve(self, id: str, head: str | None, witness: str, choice: str) -> str:
        """Adopt the reviewed home or queue the inspected native version conditionally."""
        uid = portable_id(id)
        if choice not in ("local", "home"):
            raise ValueError("Unknown personal collection decision")
        with self._transaction(write=True) as conn:
            review = self._review(conn, uid)
            row = self.library._row(conn, uid)
            if (
                not review
                or not row
                or review["head"] != head
                or self._witness(review) != witness
                or review["local_revision"] != row["revision"]
            ):
                return "held"
            if review["reason"] == "missing_from_home":
                if choice != "local":
                    return "held"
                conn.execute(
                    "UPDATE personal_collection_sync SET head=NULL,acknowledged_revision=NULL "
                    "WHERE authority_key=? AND collection_id=?",
                    (self.authority, uid),
                )
                conn.execute(
                    "DELETE FROM personal_collection_reviews WHERE authority_key=? AND collection_id=?",
                    (self.authority, uid),
                )
                self._stage(conn, uid, row)
                return "applied"
            record = validate_record(json.loads(review["record_json"]))
            if choice == "home":
                native = self.library._replace(conn, uid, row["revision"], record)
                self._accept(conn, uid, head, record, native["revision"])
            elif row["record_json"] == review["record_json"]:
                self._accept(conn, uid, head, record, row["revision"])
            else:
                self._accept(conn, uid, head, record, 0)
                self._stage(conn, uid, row)
            return "applied"
