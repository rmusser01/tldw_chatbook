"""Manual two-way Research Quick Note membership and metadata exchange."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import json
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id,
    read_item,
)
from tldw_chatbook.Sync_Interop.research_quick_note_contract import validate_record
from tldw_chatbook.Utils.sync_record_digest import encoded, fingerprint

from .research_quick_note_targets import QuickNoteProjection
from .research_source_sync import _Dependency, _workspace
from .workspace_sync import WorkspaceSync

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from .registry_service import LocalWorkspaceRegistryService
    from .research_chat_sync import ResearchChatSync
    from .research_source_sync import ResearchSourceSync


_EMPTY = {"v": 1, "notes": []}
_CHOICES = {"independent_edits", "restored_home"}


def _state(conn, uid):
    return conn.execute(
        "SELECT * FROM quick_note_sync_state WHERE uid=?", (uid,)
    ).fetchone()


def _receipt(conn, uid, head):
    return conn.execute(
        "SELECT * FROM quick_note_sync_receipts WHERE uid=? AND head=?", (uid, head)
    ).fetchone()


def _held(conn, uid):
    return conn.execute(
        "SELECT * FROM quick_note_sync_reviews WHERE uid=?", (uid,)
    ).fetchone()


def _install(conn, uid):
    return conn.execute(
        "SELECT * FROM quick_note_sync_installs WHERE uid=?", (uid,)
    ).fetchone()


def _hold(conn, uid, head, record, local, reason):
    text = encoded(record).decode() if record is not None else None
    previous = _held(conn, uid)
    if previous and previous["head"] == head and previous["record_json"] != text:
        raise ValueError("Quick Note relationships changed for a known revision")
    conn.execute(
        """INSERT INTO quick_note_sync_reviews VALUES(?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET
           head=excluded.head,record_json=excluded.record_json,local_witness=excluded.local_witness,
           reason=excluded.reason""",
        (uid, head, text, fingerprint(local) if local is not None else None, reason),
    )
    return "held"


def _accept(conn, uid, head, record, mutation=None, expected=None):
    conn.execute(
        "INSERT INTO quick_note_sync_receipts VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING",
        (uid, head, fingerprint(record), mutation, expected),
    )
    conn.execute(
        """INSERT INTO quick_note_sync_state(uid,head) VALUES(?,?) ON CONFLICT(uid) DO UPDATE
           SET head=excluded.head,pending_id=NULL,pending_json=NULL""",
        (uid, head),
    )
    conn.execute("DELETE FROM quick_note_sync_reviews WHERE uid=?", (uid,))


def _item(uid, head, record):
    if record is None:
        raise ValueError("Quick Note revision requires its complete relationship list")
    return read_item(dict(id=uid, head=head, record=record), validate=validate_record)


def _metadata_witness(targets, *, desired=False):
    return fingerprint(
        [
            [
                wire,
                item.local_id,
                item.other_memberships,
                item.desired if desired else item.before,
            ]
            for wire, item in sorted(targets.items())
        ]
    )


def _membership_witness(local, members, targets):
    # Removed rows are never written in Notes. Preserve concurrent metadata edits there too.
    removed = [entry for entry in local["notes"] if entry["note_id"] not in targets]
    return fingerprint([members, removed])


class ResearchQuickNoteSync:
    """Project references into WorkspaceDB and keywords into their canonical Notes owner."""

    def __init__(
        self,
        registry: LocalWorkspaceRegistryService,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
        *,
        workspace_key: str,
        notes_db: CharactersRAGDB | None,
        notes_scope: tuple[str, str, str] | None,
        source_owner: ResearchSourceSync | None = None,
        chat_owner: ResearchChatSync | None = None,
    ) -> None:
        self.workspace = WorkspaceSync(registry, binding, workspace_key, check)
        self.registry = registry
        self.db = registry.db
        self.binding = binding
        self.selection_key = selection_key
        self.check = check
        self.notes_db = notes_db
        self.notes_scope = notes_scope
        self.source_owner = source_owner
        self.chat_owner = chat_owner

    def can_bind(self) -> bool:
        return self.workspace.selected()

    def selected(self) -> bool:
        with self.db.transaction() as conn:
            self.check()
            return self.workspace._selected(conn) and bool(
                conn.execute(
                    "SELECT 1 FROM quick_note_sync_selections WHERE selection_key=?",
                    (self.selection_key,),
                ).fetchone()
            )

    def select(self) -> None:
        with self.workspace._transaction(write=True) as conn:
            conn.execute(
                "INSERT INTO quick_note_sync_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.selection_key,),
            )

    def _require_selection(self, conn):
        if (
            not self.workspace._selected(conn)
            or not conn.execute(
                "SELECT 1 FROM quick_note_sync_selections WHERE selection_key=?",
                (self.selection_key,),
            ).fetchone()
        ):
            raise ValueError(
                "Research Quick Notes are not enrolled on this installation"
            )

    @contextmanager
    def _transaction(self, *, write=False):
        with self.workspace._transaction(write=write) as conn:
            self._require_selection(conn)
            yield conn

    @contextmanager
    def _owners(self):
        if self.source_owner is None:
            with self._transaction(write=True) as conn:
                yield conn, None
        else:
            source = self.source_owner
            if source.registry is not self.registry or source.binding != self.binding:
                raise ValueError("Research source ownership changed")
            with source._owners() as (conn, media):
                self.check()
                self._require_selection(conn)
                yield conn, media
                self.check()

    def _notes(self):
        if not self.notes_db or not self.notes_scope or len(self.notes_scope) != 3:
            raise _Dependency("note_unavailable")
        if self.notes_db.get_connection().in_transaction:
            raise ValueError("Quick Note sync requires a committed Notes owner")
        return self.notes_db.transaction(immediate=True)

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid Quick Note workspace page")
        with self._transaction() as conn:
            return [
                r[0]
                for r in conn.execute(
                    """SELECT uid FROM workspace_sync_state WHERE head IS NOT NULL AND uid>?
                   UNION SELECT uid FROM quick_note_sync_state WHERE uid>? ORDER BY uid LIMIT ?""",
                    (after, after, limit),
                )
            ]

    def acknowledged_head(self, uid: str) -> str | None:
        with self._transaction() as conn:
            state = _state(conn, portable_id(uid))
            return state["head"] if state else None

    def outgoing(self, id: str) -> dict | None:
        uid = portable_id(id)
        with self._owners() as (conn, media):
            if _held(conn, uid) or _install(conn, uid):
                return None
            state = _state(conn, uid)
            head = state["head"] if state else None
            try:
                with self._notes() as notes:
                    projection = QuickNoteProjection(self, conn, notes, media, uid)
                    discarded = projection.retire_confirmed_purges(state)
                    record, _ = projection.capture()
                    if state and state["pending_id"] and not discarded:
                        record = validate_record(json.loads(state["pending_json"]))
                        projection.destinations(record)
                        return dict(
                            id=uid,
                            expected_head=head,
                            mutation_id=state["pending_id"],
                            record=record,
                        )
            except _Dependency as exc:
                raise ReadingBookmarkHold(str(exc), portable_id=uid) from None
            if (not head and record == _EMPTY) or (
                head
                and _receipt(conn, uid, head)["payload_hash"] == fingerprint(record)
            ):
                return None
            mutation = str(uuid4())
            conn.execute(
                """INSERT INTO quick_note_sync_state(uid,pending_id,pending_json) VALUES(?,?,?)
                   ON CONFLICT(uid) DO UPDATE SET pending_id=excluded.pending_id,pending_json=excluded.pending_json""",
                (uid, mutation, encoded(record).decode()),
            )
            return dict(id=uid, expected_head=head, mutation_id=mutation, record=record)

    def rejected(self, request: dict) -> None:
        with self._transaction(write=True) as conn:
            conn.execute(
                """UPDATE quick_note_sync_state SET pending_id=NULL,pending_json=NULL WHERE
                   uid=? AND head IS ? AND pending_id=? AND pending_json=?""",
                (
                    request["id"],
                    request["expected_head"],
                    request["mutation_id"],
                    encoded(validate_record(request["record"])).decode(),
                ),
            )

    def acknowledge(self, request: dict, head: str) -> None:
        uid, head, record = _item(request["id"], head, request["record"])
        mutation, expected = (
            portable_id(request["mutation_id"]),
            request["expected_head"],
        )
        with self._transaction(write=True) as conn:
            previous = _receipt(conn, uid, head)
            if previous:
                if previous["payload_hash"] != fingerprint(record):
                    raise ValueError(
                        "Quick Note acknowledgement changed for a known head"
                    )
                if (previous["mutation_id"], previous["expected_head"]) == (
                    mutation,
                    expected,
                ):
                    return
            state = _state(conn, uid)
            if (
                not state
                or (previous and head != expected)
                or (state["head"], state["pending_id"], state["pending_json"])
                != (expected, mutation, encoded(record).decode())
            ):
                raise ReadingBookmarkHold(
                    "Quick Note acknowledgement is stale", portable_id=uid
                )
            _accept(conn, uid, head, record, mutation, expected)

    def apply(
        self,
        id: str,
        head: str,
        record: dict,
        *,
        lineage: tuple[str | None, bool] | None = None,
    ) -> str:
        uid, head, record = _item(id, head, record)
        with self._owners() as (conn, media):
            staged = _install(conn, uid)
            if staged and staged["head"] == head:
                if staged["record_json"] != encoded(record).decode():
                    raise ValueError(
                        "Quick Note relationships changed for a staged revision"
                    )
                return self._finish(conn, media, staged)
            # A verified newer home revision may arrive before a prepared install finished.
            if staged and self._finish(conn, media, staged) == "applied":
                # Commit the recovered head so the next scan requests its actual ancestry.
                return _hold(conn, uid, head, record, None, "history_recheck")
            state = _state(conn, uid)
            prior = state["head"] if state else None
            if lineage and lineage[0] != prior:
                raise ReadingBookmarkHold(
                    "Quick Note history changed during scan", portable_id=uid
                )
            previous = _receipt(conn, uid, head)
            held = _held(conn, uid)
            if (previous and previous["payload_hash"] != fingerprint(record)) or (
                held
                and held["head"] == head
                and held["record_json"] != encoded(record).decode()
            ):
                raise ValueError(
                    "Quick Note relationships changed for a known revision"
                )
            local = None
            try:
                with self._notes() as notes:
                    projection = QuickNoteProjection(self, conn, notes, media, uid)
                    if projection.retire_confirmed_purges(state):
                        state = _state(conn, uid)
                    local, members = projection.capture()
                    targets = projection.destinations(record)
                    if prior == head:
                        conn.execute(
                            "DELETE FROM quick_note_sync_reviews WHERE uid=?", (uid,)
                        )
                        return "unchanged"
                    if prior and (not lineage or not lineage[1] or previous):
                        return _hold(conn, uid, head, record, local, "restored_home")
                    dirty = (
                        _receipt(conn, uid, prior)["payload_hash"] != fingerprint(local)
                        if prior
                        else local != _EMPTY and record != _EMPTY
                    )
                    if (dirty or (state and state["pending_id"])) and local != record:
                        return _hold(
                            conn, uid, head, record, local, "independent_edits"
                        )
                    if local == record or not prior and record == _EMPTY:
                        _accept(conn, uid, head, record)
                        return "applied"
                    projection.protect_other_memberships(members, targets)
                    self._prepare(conn, uid, head, record, local, members, targets)
            except _Dependency as exc:
                return _hold(conn, uid, head, record, local, str(exc))
        return self._resume(uid, head)

    def _prepare(self, conn, uid, head, record, local, members, targets):
        conn.execute(
            "INSERT INTO quick_note_sync_installs VALUES(?,?,?,?,?)",
            (
                uid,
                head,
                encoded(record).decode(),
                _membership_witness(local, members, targets),
                _metadata_witness(targets),
            ),
        )

    def _resume(self, uid, head):
        with self._owners() as (conn, media):
            staged = _install(conn, uid)
            if not staged or staged["head"] != head:
                return "unchanged" if _receipt(conn, uid, head) else "held"
            return self._finish(conn, media, staged)

    def _finish(self, conn, media, staged):
        """Commit Notes first. Replay checks both old and intended metadata after a process exit."""
        uid, head = staged["uid"], staged["head"]
        record = validate_record(json.loads(staged["record_json"]))
        local = None
        try:
            with self._notes() as notes:
                projection = QuickNoteProjection(self, conn, notes, media, uid)
                local, members = projection.capture()
                targets = projection.destinations(record)
                if staged["membership_hash"] != _membership_witness(
                    local, members, targets
                ) or _metadata_witness(targets) not in (
                    staged["metadata_hash"],
                    _metadata_witness(targets, desired=True),
                ):
                    raise _Dependency("independent_edits")
                projection.protect_other_memberships(members, targets)
                self.check()
                projection.install_keywords(targets)
                self.check()
        except _Dependency as exc:
            conn.execute("DELETE FROM quick_note_sync_installs WHERE uid=?", (uid,))
            return _hold(conn, uid, head, record, local, str(exc))
        projection.install_memberships(members, targets)
        _accept(conn, uid, head, record)
        conn.execute("DELETE FROM quick_note_sync_installs WHERE uid=?", (uid,))
        self.registry._bump_mutation_generation()
        return "applied"

    def review_missing(self, observed: set[str]) -> set[str]:
        with self._transaction(write=True) as conn:
            known = {
                r[0]
                for r in conn.execute(
                    "SELECT uid FROM quick_note_sync_state WHERE head IS NOT NULL UNION SELECT uid FROM quick_note_sync_installs"
                )
            }
            for uid in known - observed:
                conn.execute("DELETE FROM quick_note_sync_installs WHERE uid=?", (uid,))
                _hold(conn, uid, None, None, None, "missing_from_home")
            for (uid,) in conn.execute(
                "SELECT uid FROM quick_note_sync_reviews"
            ).fetchall():
                if uid not in known and uid not in observed:
                    conn.execute(
                        "DELETE FROM quick_note_sync_reviews WHERE uid=?", (uid,)
                    )
            return known - observed

    def _witness(self, row):
        return fingerprint([self.binding, self.selection_key, *tuple(row)])

    def reviews(self) -> list[dict]:
        result = []
        with self._owners() as (conn, media):
            for held in conn.execute(
                "SELECT * FROM quick_note_sync_reviews ORDER BY uid"
            ):
                uid = held["uid"]
                record = (
                    json.loads(held["record_json"]) if held["record_json"] else None
                )
                local, titles, name, actionable = None, {}, "", False
                try:
                    name = conn.execute(
                        "SELECT name FROM workspace_records WHERE workspace_id=?",
                        (_workspace(conn, uid),),
                    ).fetchone()[0]
                    with self._notes() as notes:
                        projection = QuickNoteProjection(self, conn, notes, media, uid)
                        local, _ = projection.capture()
                        for graph in (local, record):
                            if graph:
                                titles.update(
                                    {
                                        key: item.title
                                        for key, item in projection.destinations(
                                            graph
                                        ).items()
                                    }
                                )
                        actionable = (
                            held["reason"] in _CHOICES
                            and fingerprint(local) == held["local_witness"]
                        )
                except _Dependency:
                    pass
                result.append(
                    dict(
                        id=uid,
                        head=held["head"],
                        local=local,
                        record=record,
                        workspace_name=name,
                        note_titles=titles,
                        reason=held["reason"],
                        witness=self._witness(held),
                        actionable=actionable,
                    )
                )
        return result

    def resolve(self, id: str, head: str | None, witness: str, choice: str) -> str:
        uid = portable_id(id)
        if choice not in ("home", "local"):
            raise ValueError("Invalid Quick Note review choice")
        with self._owners() as (conn, media):
            held = _held(conn, uid)
            if (
                not held
                or held["head"] != head
                or held["reason"] not in _CHOICES
                or self._witness(held) != witness
                or _install(conn, uid)
            ):
                return "held"
            record = validate_record(json.loads(held["record_json"]))
            try:
                with self._notes() as notes:
                    projection = QuickNoteProjection(self, conn, notes, media, uid)
                    local, members = projection.capture()
                    targets = projection.destinations(record)
                    if fingerprint(local) != held["local_witness"]:
                        return "held"
                    if choice == "local":
                        _accept(conn, uid, head, record)
                        return "applied"
                    projection.protect_other_memberships(members, targets)
                    self._prepare(conn, uid, head, record, local, members, targets)
            except _Dependency:
                return "held"
        return self._resume(uid, head)
