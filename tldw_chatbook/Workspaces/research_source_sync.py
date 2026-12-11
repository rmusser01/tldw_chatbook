"""Manual, conditional exchange of an enrolled workspace's native Research sources."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
import json
from uuid import uuid4

from tldw_chatbook.Chat.rag_scope import (
    RagScope,
    ScopeItem,
    parse_scope,
    serialize_scope,
)
from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id,
    read_item,
)
from tldw_chatbook.Sync_Interop.research_source_contract import (
    MAX_SOURCES,
    validate_record,
)
from tldw_chatbook.Utils.sync_record_digest import encoded, fingerprint

from .models import DEFAULT_WORKSPACE_ID, WorkspaceAuthority
from .registry_service import LocalWorkspaceRegistryService, write_source_order
from .workspace_sync import WorkspaceSync


_EMPTY = {"v": 1, "sources": [], "selection": None}
_CHOICES = {"independent_edits", "restored_home"}


class _Dependency(ValueError):
    """A native reference cannot currently be represented on the other owner."""


def _state(conn, uid):
    return conn.execute(
        "SELECT * FROM research_sync_state WHERE uid=?", (uid,)
    ).fetchone()


def _receipt(conn, uid, head):
    return conn.execute(
        "SELECT * FROM research_sync_receipts WHERE uid=? AND head=?", (uid, head)
    ).fetchone()


def _review(conn, uid):
    return conn.execute(
        "SELECT * FROM research_sync_reviews WHERE uid=?", (uid,)
    ).fetchone()


def _workspace(conn, uid):
    row = conn.execute(
        """SELECT m.native_id FROM workspace_sync_ids m JOIN workspace_sync_state s
           ON s.uid=m.uid AND s.native_id=m.native_id JOIN workspace_records w ON w.workspace_id=m.native_id
           WHERE m.uid=? AND s.head IS NOT NULL AND w.authority=? AND w.workspace_id!=?
           AND NOT EXISTS (SELECT 1 FROM workspace_sync_reviews r WHERE r.uid=m.uid)""",
        (uid, WorkspaceAuthority.LOCAL_ONLY.value, DEFAULT_WORKSPACE_ID),
    ).fetchone()
    if not row:
        raise _Dependency("workspace_unavailable")
    return row[0]


def _media_targets(media, ids, *, native=False):
    if media is None:
        raise _Dependency("media_unavailable")
    # Only fixed, application-owned column names enter this predicate.
    column = "m.id" if native else "m.uuid"
    rows = media.execute(
        f"""SELECT m.id,m.uuid FROM Media m JOIN media_original_files f ON f.media_uuid=m.uuid
            JOIN media_original_receipts r ON r.media_uuid=m.uuid
            JOIN media_original_changes c ON c.seq=r.local_seq AND c.media_uuid=m.uuid AND c.state='active'
            WHERE m.deleted=0 AND m.is_trash=0 AND {column} IN (SELECT value FROM json_each(?))
            AND NOT EXISTS (SELECT 1 FROM media_original_changes d
                            WHERE d.media_uuid=m.uuid AND d.seq>r.local_seq AND d.state='purged')
            AND NOT EXISTS (SELECT 1 FROM media_original_incomplete i WHERE i.media_uuid=m.uuid)""",
        (json.dumps(ids),),
    )
    result = (
        {str(row[0]): row[1] for row in rows}
        if native
        else {row[1]: str(row[0]) for row in rows}
    )
    if result.keys() != set(ids):
        raise _Dependency("media_unavailable")
    return result


def _capture(conn, media, uid, native):
    rows = conn.execute(
        """SELECT s.*,a.uid,a.workspace_uid,a.media_uid FROM research_workspace_sources s
           LEFT JOIN research_sync_associations a USING(membership_id)
           WHERE workspace_id=? ORDER BY position,created_at,item_id,membership_id LIMIT ?""",
        (native, MAX_SOURCES + 1),
    ).fetchall()
    if len(rows) > MAX_SOURCES or any(
        r["transfer_policy"] == "local-only" for r in rows
    ):
        raise _Dependency("unsupported_local_record")
    targets = _media_targets(media, [r["item_id"] for r in rows], native=True)
    scope = conn.execute(
        "SELECT payload FROM workspace_rag_scopes WHERE workspace_id=?", (native,)
    ).fetchone()
    selected = None
    if scope:
        try:
            raw = json.loads(scope[0])
        except ValueError:
            raw = None
        parsed = parse_scope(raw)
        # Preserve local note scopes, unattached Media scopes and unknown source types.
        if (
            parsed is None
            or len(parsed.items) != len(raw["items"])
            or any(
                i.source_type != "media" or i.source_id not in targets
                for i in parsed.items
            )
        ):
            raise _Dependency("unsupported_local_scope")
        if parsed.empty_is_scoped or parsed.items:
            selected = {item.source_id for item in parsed.items}
    sources, selection, members = [], [], {}
    for row in rows:
        media_uid = targets[row["item_id"]]
        try:
            portable_id(media_uid)
        except ValueError:
            raise _Dependency("media_unavailable") from None
        association = row["uid"]
        if association is None:
            association = str(uuid4())
            conn.execute(
                "INSERT INTO research_sync_associations VALUES(?,?,?,?)",
                (association, uid, media_uid, row["membership_id"]),
            )
        elif (row["workspace_uid"], row["media_uid"]) != (uid, media_uid):
            raise _Dependency("association_changed")
        sources.append({"id": association, "media_id": media_uid})
        members[association] = row["membership_id"]
        if selected is not None and row["item_id"] in selected:
            selection.append(association)
    return {
        "v": 1,
        "sources": sources,
        "selection": None if selected is None else selection,
    }, members


def _destinations(conn, media, uid, record):
    targets = _media_targets(media, [s["media_id"] for s in record["sources"]])
    references = {s["id"]: s["media_id"] for s in record["sources"]}
    for assoc, workspace, media_uid in conn.execute(
        """SELECT uid,workspace_uid,media_uid FROM research_sync_associations
           WHERE uid IN (SELECT value FROM json_each(?))""",
        (json.dumps(list(references)),),
    ):
        if (workspace, media_uid) != (uid, references[assoc]):
            raise _Dependency("association_changed")
    return {assoc: targets[media_uid] for assoc, media_uid in references.items()}


def _item(uid, head, record):
    result = read_item(
        {"id": uid, "head": head, "record": record}, validate=validate_record
    )
    if record is None:
        raise ValueError("Research revisions require a complete source record")
    return result


def _accept(conn, uid, head, record, *, mutation=None, expected=None):
    conn.execute(
        "INSERT INTO research_sync_receipts VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING",
        (uid, head, fingerprint(record), mutation, expected),
    )
    conn.execute(
        """INSERT INTO research_sync_state(uid,head) VALUES(?,?) ON CONFLICT(uid)
                  DO UPDATE SET head=excluded.head,pending_id=NULL,pending_json=NULL""",
        (uid, head),
    )
    conn.execute("DELETE FROM research_sync_reviews WHERE uid=?", (uid,))


def _hold(conn, uid, head, record, local, reason):
    payload = encoded(record).decode() if record is not None else None
    held = _review(conn, uid)
    if held and held["head"] == head and held["record_json"] != payload:
        raise ValueError("Research source record changed for a known revision")
    conn.execute(
        """INSERT INTO research_sync_reviews VALUES(?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET
                 head=excluded.head,record_json=excluded.record_json,local_witness=excluded.local_witness,reason=excluded.reason""",
        (uid, head, payload, fingerprint(local) if local is not None else None, reason),
    )
    return "held"


class ResearchSourceSync:
    """Bind source associations to an acknowledged workspace and independently selected Media."""

    def __init__(
        self,
        registry: LocalWorkspaceRegistryService,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
        *,
        workspace_key: str,
        media_db,
        media_scope: str | None,
    ):
        self.workspace = WorkspaceSync(registry, binding, workspace_key, check)
        self.registry = registry
        self.db = registry.db
        self.binding = binding
        self.selection_key = selection_key
        self.check = check
        self.media_db = media_db
        self.media_scope = media_scope

    def can_bind(self) -> bool:
        return self.workspace.selected()

    def selected(self) -> bool:
        with self.db.transaction() as conn:
            self.check()
            return self.workspace._selected(conn) and bool(
                conn.execute(
                    "SELECT 1 FROM research_sync_selections WHERE selection_key=?",
                    (self.selection_key,),
                ).fetchone()
            )

    def select(self) -> None:
        with self.workspace._transaction(write=True) as conn:
            conn.execute(
                "INSERT INTO research_sync_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.selection_key,),
            )

    @contextmanager
    def _transaction(self, *, write=False):
        with self.workspace._transaction(write=write) as conn:
            if not conn.execute(
                "SELECT 1 FROM research_sync_selections WHERE selection_key=?",
                (self.selection_key,),
            ).fetchone():
                raise ValueError(
                    "Research sources are not enrolled on this installation"
                )
            yield conn

    @contextmanager
    def _owners(self):
        # Fence Media trash, purge and replacement until the dependent Workspace write commits.
        media_transaction = (
            self.media_db.transaction(immediate=True)
            if self.media_db is not None and self.media_scope
            else nullcontext(None)
        )
        with media_transaction as media:
            if (
                media is not None
                and not media.execute(
                    "SELECT 1 FROM media_original_home WHERE singleton=1 AND scope=?",
                    (self.media_scope,),
                ).fetchone()
            ):
                media = None
            with self._transaction(write=True) as conn:
                yield conn, media

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid source workspace page")
        with self._transaction() as conn:
            return [
                r[0]
                for r in conn.execute(
                    """SELECT uid FROM workspace_sync_state WHERE head IS NOT NULL AND uid>?
                   UNION SELECT uid FROM research_sync_state WHERE uid>? ORDER BY uid LIMIT ?""",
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
            if _review(conn, uid):
                return None
            state = _state(conn, uid)
            head = state["head"] if state else None
            try:
                native = _workspace(conn, uid)
                record, _ = _capture(conn, media, uid, native)
                if state and state["pending_id"]:
                    record = validate_record(json.loads(state["pending_json"]))
                    _destinations(conn, media, uid, record)
                    return dict(
                        id=uid,
                        expected_head=head,
                        mutation_id=state["pending_id"],
                        record=record,
                    )
            except _Dependency as exc:
                raise ReadingBookmarkHold(str(exc), portable_id=uid) from None
            if not head and record == _EMPTY:
                return None
            if head and _receipt(conn, uid, head)["payload_hash"] == fingerprint(
                record
            ):
                return None
            mutation = str(uuid4())
            conn.execute(
                """INSERT INTO research_sync_state(uid,pending_id,pending_json) VALUES(?,?,?)
                         ON CONFLICT(uid) DO UPDATE SET pending_id=excluded.pending_id,pending_json=excluded.pending_json""",
                (uid, mutation, encoded(record).decode()),
            )
            return dict(id=uid, expected_head=head, mutation_id=mutation, record=record)

    def rejected(self, request: dict) -> None:
        with self._transaction(write=True) as conn:
            conn.execute(
                """UPDATE research_sync_state SET pending_id=NULL,pending_json=NULL
                         WHERE uid=? AND head IS ? AND pending_id=? AND pending_json=?""",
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
            receipt = _receipt(conn, uid, head)
            if receipt:
                if receipt["payload_hash"] != fingerprint(record):
                    raise ValueError(
                        "Source acknowledgement disagrees with its receipt"
                    )
                if (receipt["mutation_id"], receipt["expected_head"]) == (
                    mutation,
                    expected,
                ):
                    return
                if head != expected:
                    raise ReadingBookmarkHold(
                        "Source acknowledgement is stale", portable_id=uid
                    )
            state = _state(conn, uid)
            if not state or (
                state["pending_id"],
                state["head"],
                state["pending_json"],
            ) != (mutation, expected, encoded(record).decode()):
                raise ReadingBookmarkHold(
                    "Source acknowledgement is stale", portable_id=uid
                )
            _accept(conn, uid, head, record, mutation=mutation, expected=expected)

    def _install(self, conn, uid, native, record, members, targets):
        now = self.registry._now_factory()
        for assoc in members.keys() - targets.keys():
            conn.execute(
                "DELETE FROM workspace_memberships WHERE membership_id=?",
                (members[assoc],),
            )
        order = []
        for source in record["sources"]:
            assoc = source["id"]
            member = members.get(assoc)
            if member is None:
                member = self.registry._id_factory()
                conn.execute(
                    """INSERT INTO workspace_memberships(membership_id,workspace_id,item_type,
                             item_id,role,transfer_policy,created_at) VALUES(?,?,'media',?,'source','reference',?)""",
                    (member, native, targets[assoc], now),
                )
                conn.execute(
                    """INSERT INTO research_sync_associations VALUES(?,?,?,?) ON CONFLICT(uid)
                             DO UPDATE SET membership_id=excluded.membership_id""",
                    (assoc, uid, source["media_id"], member),
                )
            order.append(member)
        write_source_order(conn, native, order)
        if record["selection"] is None:
            conn.execute(
                "DELETE FROM workspace_rag_scopes WHERE workspace_id=?", (native,)
            )
        else:
            scope = RagScope(
                tuple(ScopeItem("media", targets[a]) for a in record["selection"]),
                now,
                True,
            )
            conn.execute(
                """INSERT INTO workspace_rag_scopes(workspace_id,payload,updated_at)
                         VALUES(?,?,?) ON CONFLICT(workspace_id) DO UPDATE SET
                         payload=excluded.payload,updated_at=excluded.updated_at""",
                (native, json.dumps(serialize_scope(scope)), now),
            )

    def apply(self, id: str, head: str, record: dict, *, lineage=None) -> str:
        uid, head, record = _item(id, head, record)
        with self._owners() as (conn, media):
            state = _state(conn, uid)
            prior = state["head"] if state else None
            if lineage and lineage[0] != prior:
                raise ReadingBookmarkHold(
                    "Source history changed during scan", portable_id=uid
                )
            receipt = _receipt(conn, uid, head)
            if receipt and receipt["payload_hash"] != fingerprint(record):
                raise ValueError("Home returned different sources for one revision")
            held = _review(conn, uid)
            if (
                held
                and held["head"] == head
                and held["record_json"] != encoded(record).decode()
            ):
                raise ValueError("Home returned different sources for one revision")
            local = None
            try:
                native = _workspace(conn, uid)
                local, members = _capture(conn, media, uid, native)
                targets = _destinations(conn, media, uid, record)
            except _Dependency as exc:
                return _hold(conn, uid, head, record, local, str(exc))
            if prior == head:
                conn.execute("DELETE FROM research_sync_reviews WHERE uid=?", (uid,))
                return "unchanged"
            if prior and (not lineage or not lineage[1] or receipt):
                return _hold(conn, uid, head, record, local, "restored_home")
            if prior:
                dirty = _receipt(conn, uid, prior)["payload_hash"] != fingerprint(local)
            else:
                dirty = local != _EMPTY and record != _EMPTY
            if (dirty or (state and state["pending_id"])) and local != record:
                return _hold(conn, uid, head, record, local, "independent_edits")
            if local != record and (prior or record != _EMPTY):
                self._install(conn, uid, native, record, members, targets)
            _accept(conn, uid, head, record)
        self.registry._bump_mutation_generation()
        return "applied"

    def review_missing(self, observed: set[str]) -> set[str]:
        with self._transaction(write=True) as conn:
            known = {
                r[0]
                for r in conn.execute(
                    "SELECT uid FROM research_sync_state WHERE head IS NOT NULL"
                )
            }
            missing = known - observed
            for uid in missing:
                _hold(conn, uid, None, None, None, "missing_from_home")
            for r in conn.execute("SELECT uid FROM research_sync_reviews").fetchall():
                if r[0] not in known and r[0] not in observed:
                    conn.execute(
                        "DELETE FROM research_sync_reviews WHERE uid=?", (r[0],)
                    )
            return missing

    def _witness(self, held):
        return fingerprint([self.binding, self.selection_key, *tuple(held)])

    def reviews(self) -> list[dict]:
        with self._owners() as (conn, media):
            result = []
            for held in conn.execute(
                "SELECT * FROM research_sync_reviews ORDER BY uid"
            ).fetchall():
                uid = held["uid"]
                local = None
                record = (
                    json.loads(held["record_json"]) if held["record_json"] else None
                )
                workspace_name = None
                media_titles = {}
                try:
                    native = _workspace(conn, uid)
                    workspace_name = conn.execute(
                        "SELECT name FROM workspace_records WHERE workspace_id=?",
                        (native,),
                    ).fetchone()[0]
                    local, _ = _capture(conn, media, uid, native)
                    if record is not None:
                        _destinations(conn, media, uid, record)
                    # Display labels are local to this review and come only from admitted targets.
                    ids = {
                        s["media_id"]
                        for graph in (local, record)
                        if graph
                        for s in graph["sources"]
                    }
                    media_titles = dict(
                        media.execute(
                            "SELECT uuid,title FROM Media WHERE uuid IN (SELECT value FROM json_each(?))",
                            (json.dumps(sorted(ids)),),
                        )
                    )
                    current = held["local_witness"] == fingerprint(local)
                except _Dependency:
                    current = False
                result.append(
                    dict(
                        id=uid,
                        head=held["head"],
                        record=record,
                        local=local,
                        workspace_name=workspace_name,
                        media_titles=media_titles,
                        witness=self._witness(held),
                        reason=held["reason"],
                        actionable=current and held["reason"] in _CHOICES,
                    )
                )
            return result

    def resolve(self, id: str, head: str | None, witness: str, choice: str) -> str:
        uid = portable_id(id)
        if choice not in {"home", "local"}:
            raise ValueError("Invalid source review choice")
        with self._owners() as (conn, media):
            held = _review(conn, uid)
            if (
                not held
                or held["head"] != head
                or held["reason"] not in _CHOICES
                or self._witness(held) != witness
            ):
                return "held"
            record = validate_record(json.loads(held["record_json"]))
            try:
                native = _workspace(conn, uid)
                local, members = _capture(conn, media, uid, native)
                targets = _destinations(conn, media, uid, record)
            except _Dependency:
                return "held"
            if fingerprint(local) != held["local_witness"]:
                return "held"
            if choice == "home":
                self._install(conn, uid, native, record, members, targets)
            _accept(conn, uid, head, record)
        self.registry._bump_mutation_generation()
        return "applied"
