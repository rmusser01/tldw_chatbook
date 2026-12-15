"""Native, revisioned personal collections in the local Library."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import sqlite3
from uuid import uuid4

from tldw_chatbook.DB.base_db import operation_owned_connection
from tldw_chatbook.DB.personal_collection_identity import (
    installation_selection,
    personal_library_namespace,
)
from tldw_chatbook.Sync_Interop.personal_collection_contract import (
    MAX_BYTES,
    validate_record,
)
from tldw_chatbook.Sync_Interop.reading_contract import portable_id

from .collections_capture_repository import CollectionsCaptureRepository


class PersonalCollectionChanged(ValueError):
    """The version or import snapshot the user saw has changed."""


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class PersonalCollections:
    """Use the same product rows for local edits, reviewed import and manual sync."""

    def __init__(
        self,
        repository: CollectionsCaptureRepository,
        *,
        targets=None,
        check: Callable | None = None,
    ) -> None:
        self.repository = repository
        self.db = repository.db
        self.capture_authority = repository.authority_key
        with (
            operation_owned_connection(self.db, read_only=True),
            self.db.connection() as conn,
        ):
            self.authority = personal_library_namespace(conn)
        self.targets = targets
        self.check = check

    @contextmanager
    def transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        with self.db.transaction() if write else self.db.read_transaction() as conn:
            if self.check:
                self.check()
            if personal_library_namespace(conn) != self.authority:
                raise PersonalCollectionChanged(
                    "The personal library identity changed. Reopen the library."
                )
            yield conn
            if self.check:
                self.check()

    def _row(self, conn, uid):
        return conn.execute(
            "SELECT collection_id, revision, record_json FROM personal_collection_items "
            "WHERE authority_key=? AND collection_id=?",
            (self.authority, uid),
        ).fetchone()

    @staticmethod
    def _envelope(row):
        return dict(
            id=row["collection_id"],
            revision=row["revision"],
            record=validate_record(json.loads(row["record_json"])),
        )

    def list_page(self, *, limit: int = 50, offset: int = 0) -> dict:
        """List a stable page of native records bounded by count and total document bytes."""
        if (
            type(limit) is not int
            or not 1 <= limit <= 100
            or type(offset) is not int
            or not 0 <= offset < 2**63
        ):
            raise ValueError("Invalid personal collections page")
        with self.transaction(write=False) as conn:
            total = conn.execute(
                "SELECT count(*) FROM personal_collection_items WHERE authority_key=?",
                (self.authority,),
            ).fetchone()[0]
            sizes = conn.execute(
                "SELECT length(CAST(record_json AS BLOB)) FROM personal_collection_items "
                "WHERE authority_key=? ORDER BY collection_id LIMIT ? OFFSET ?",
                (self.authority, limit, offset),
            )
            count, page_bytes = 0, 0
            for (size,) in sizes:
                if count and page_bytes + size > MAX_BYTES:
                    break
                count += 1
                page_bytes += size
            rows = conn.execute(
                "SELECT collection_id, revision, record_json FROM personal_collection_items "
                "WHERE authority_key=? ORDER BY collection_id LIMIT ? OFFSET ?",
                (self.authority, count, offset),
            )
            return dict(items=[self._envelope(row) for row in rows], total=total)

    def get(self, id: str) -> dict | None:
        """Open the latest editable document, including archived collections."""
        uid = portable_id(id)
        with self.transaction(write=False) as conn:
            row = self._row(conn, uid)
            return self._envelope(row) if row else None

    def _insert(self, conn, uid, record):
        conn.execute(
            "INSERT INTO personal_collection_items VALUES (?,?,1,?)",
            (self.authority, uid, encode(validate_record(record))),
        )
        return dict(id=uid, revision=1, record=record)

    def create(self, record: dict) -> dict:
        """Create a distinct collection even when a name already exists."""
        with self.transaction(write=True) as conn:
            return self._insert(conn, str(uuid4()), record)

    def _replace(self, conn, uid, revision, record):
        if type(revision) is not int or not 1 <= revision < 2**63 - 1:
            raise ValueError("Invalid personal collection revision")
        encoded = encode(validate_record(record))
        self._keep_import_choices(conn, uid, record)
        changed = conn.execute(
            "UPDATE personal_collection_items SET revision=revision+1, record_json=? "
            "WHERE authority_key=? AND collection_id=? AND revision=?",
            (encoded, self.authority, uid, revision),
        )
        if changed.rowcount != 1:
            raise PersonalCollectionChanged(
                "This collection changed. Reopen it to review the current version."
            )
        return dict(id=uid, revision=revision + 1, record=record)

    def _keep_import_choices(self, conn, uid, record):
        """An edited, removed or linked member is never eligible for automatic adoption on re-review."""
        candidates = conn.execute(
            "SELECT m.legacy_id, m.membership_id, m.member_id FROM personal_collection_import_members m "
            "JOIN personal_collection_imports i USING(authority_key,legacy_id) "
            "WHERE i.authority_key=? AND i.collection_id=? AND m.may_link=1",
            (self.authority, uid),
        ).fetchall()
        if not candidates:
            return
        before = {
            m["id"]: m
            for m in json.loads(self._row(conn, uid)["record_json"])["members"]
        }
        after = {m["id"]: m for m in record["members"]}
        conn.executemany(
            "UPDATE personal_collection_import_members SET may_link=0 WHERE authority_key=? AND legacy_id=? "
            "AND membership_id=?",
            (
                (self.authority, candidate["legacy_id"], candidate["membership_id"])
                for candidate in candidates
                if before.get(candidate["member_id"])
                != after.get(candidate["member_id"])
            ),
        )

    def replace(self, id: str, expected_revision: int, record: dict) -> dict:
        """Apply a full document edit against the native revision the editor saw."""
        uid = portable_id(id)
        with self.transaction(write=True) as conn:
            return self._replace(conn, uid, expected_revision, record)

    def for_sync(self, binding: str, selection_key: str, check: Callable):
        """Access the protocol owner for one confirmed home and installation."""
        from .personal_collection_sync import PersonalCollectionSync

        selection = installation_selection(
            self.authority, self.capture_authority, selection_key
        )
        return PersonalCollectionSync(self, binding, selection, check)

    def preview_legacy(self) -> dict:
        """Inspect a coherent, witnessed copy plan without modifying either owner."""
        from .personal_collection_import import legacy_import

        return legacy_import(self)

    def import_legacy(self, witness: str) -> dict:
        """Copy exactly the inspected snapshot, retaining all original v1 rows."""
        from .personal_collection_import import legacy_import

        if not isinstance(witness, str) or not witness:
            raise PersonalCollectionChanged(
                "Review the original collections before importing."
            )
        return legacy_import(self, witness)

    def resolve_legacy_target(self, source_type: str, source_id: str) -> dict | None:
        """Look up a local reference using the same scoped native witnesses as import."""
        if self.targets is None:
            return None
        with self.targets.retain() as targets, self.transaction(write=False) as conn:
            return targets.resolve(conn, source_type, source_id)


def personal_collections_for_app(app) -> PersonalCollections:
    """Open the local Library, optionally resolving references in its selected home."""
    from .personal_collection_targets import PersonalCollectionTargets
    from tldw_chatbook.Sync_Interop.personal_collection_control import (
        personal_collection_import_scope,
    )

    try:
        repo = app.collections_capture_repository
    except AttributeError:
        repo = None
    if repo is None:
        raise ValueError("The local personal collections library is unavailable.")

    def check():
        try:
            current_repo = app.collections_capture_repository
        except AttributeError:
            current_repo = None
        if current_repo is not repo:
            raise PersonalCollectionChanged(
                "The local library changed. Reopen personal collections."
            )

    def import_scope():
        try:
            bookmark_sync = app.reading_bookmark_sync
        except AttributeError:
            bookmark_sync = None
        if bookmark_sync is None:
            return None
        return personal_collection_import_scope(app)

    try:
        chachanotes_db = app.chachanotes_db
    except AttributeError:
        chachanotes_db = None
    try:
        media_db = app.media_db
    except AttributeError:
        media_db = None
    targets = PersonalCollectionTargets(
        repo.authority_key,
        import_scope,
        chachanotes_db,
        media_db,
    )
    return PersonalCollections(repo, targets=targets, check=check)
