"""Native named workspace identity, conditional changes and durable conflict review."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import json
from uuid import uuid4

from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id,
    read_item,
)
from tldw_chatbook.Sync_Interop.workspace_contract import fingerprint, validate_record
from tldw_chatbook.Utils.sync_record_digest import encoded

from .models import (
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    WorkspaceAuthority,
    WorkspaceSyncStatus,
)
from .registry_lifecycle import (
    archive_in_transaction,
    conflicting_name_owner,
    restore_in_transaction,
)
from .registry_service import LocalWorkspaceRegistryService, _workspace_from_row


_REVIEW_CHOICES = frozenset(
    {"independent_edits", "identity_collision", "restored_home", "missing_local"}
)


def _document(row):
    return dict(
        v=1,
        name=row["name"],
        description=row["description"],
        archived=bool(row["archived"]),
    )


def _item(uid, head, record):
    uid, head, record = read_item(
        {"id": uid, "head": head, "record": record}, validate=validate_record
    )
    if record is None:
        raise ValueError("A workspace revision requires its full record")
    return uid, head, record


def _native(conn, uid):
    return conn.execute(
        """SELECT w.*, m.revision FROM workspace_sync_ids m
           JOIN workspace_records w ON w.workspace_id=m.native_id WHERE m.uid=?""",
        (uid,),
    ).fetchone()


def _eligible(row):
    return (
        row["workspace_id"] != DEFAULT_WORKSPACE_ID
        and row["authority"] == WorkspaceAuthority.LOCAL_ONLY.value
    )


def _state(conn, uid):
    return conn.execute(
        "SELECT * FROM workspace_sync_state WHERE uid=?", (uid,)
    ).fetchone()


def _receipt(conn, uid, head):
    return conn.execute(
        "SELECT * FROM workspace_sync_receipts WHERE uid=? AND head=?", (uid, head)
    ).fetchone()


def _review(conn, uid):
    return conn.execute(
        "SELECT * FROM workspace_sync_reviews WHERE uid=?", (uid,)
    ).fetchone()


def _local_witness(row):
    if row is None:
        return None
    return fingerprint(
        [row["workspace_id"], row["revision"], row["authority"], _document(row)]
    )


def _name_collision(conn, native, record):
    name = record["name"]
    if record["archived"]:
        if not native or not native["active"]:
            return None
        if conn.execute(
            "SELECT 1 FROM workspace_records WHERE workspace_id=? AND archived=0",
            (DEFAULT_WORKSPACE_ID,),
        ).fetchone():
            return None
        # Archiving the active workspace also creates or restores the safe fallback.
        name = DEFAULT_WORKSPACE_NAME
    own_id = native["workspace_id"] if native else None
    collision = conflicting_name_owner(conn, name, own_id)
    if collision is None:
        return None
    return conn.execute(
        """SELECT w.*, m.revision FROM workspace_records w
           LEFT JOIN workspace_sync_ids m ON w.workspace_id=m.native_id WHERE w.workspace_id=?""",
        (collision,),
    ).fetchone()


def _hold(conn, uid, head, record, row, reason):
    payload = encoded(record).decode() if record is not None else None
    previous = _review(conn, uid)
    if previous and previous["head"] == head and previous["record_json"] != payload:
        raise ValueError("The home returned different workspaces for one revision")
    conn.execute(
        """INSERT INTO workspace_sync_reviews VALUES(?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET
           head=excluded.head,record_json=excluded.record_json,local_witness=excluded.local_witness,reason=excluded.reason""",
        (uid, head, payload, _local_witness(row), reason),
    )
    return "held"


def _accept(conn, uid, head, record, native_id, *, mutation=None, expected=None):
    conn.execute(
        "INSERT INTO workspace_sync_receipts VALUES(?,?,?,?,?) ON CONFLICT(uid,head) DO NOTHING",
        (uid, head, fingerprint(record), mutation, expected),
    )
    conn.execute(
        """INSERT INTO workspace_sync_state(uid,native_id,head) VALUES(?,?,?)
           ON CONFLICT(uid) DO UPDATE SET native_id=excluded.native_id,head=excluded.head,
             pending_id=NULL,pending_json=NULL""",
        (uid, native_id, head),
    )
    conn.execute("DELETE FROM workspace_sync_reviews WHERE uid=?", (uid,))


class WorkspaceSync:
    """Exchange personal named workspace metadata through its SQLite registry."""

    def __init__(
        self,
        registry: LocalWorkspaceRegistryService,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
    ) -> None:
        if not all(
            isinstance(key, str) and key.strip() for key in (binding, selection_key)
        ):
            raise ValueError("Missing workspace enrollment")
        self.registry = registry
        self.db = registry.db
        self.binding = binding
        self.selection_key = selection_key
        self.check = check

    def _selected(self, conn):
        return bool(
            conn.execute(
                "SELECT 1 FROM workspace_sync_home JOIN workspace_sync_selections ON selection_key=? WHERE binding=?",
                (self.selection_key, self.binding),
            ).fetchone()
        )

    def can_bind(self) -> bool:
        """Report whether this database is available for the selected home."""
        with self.db.transaction() as conn:
            self.check()
            row = conn.execute("SELECT binding FROM workspace_sync_home").fetchone()
            return row is None or row[0] == self.binding

    def selected(self) -> bool:
        """Check consent for this physical library and installation."""
        with self.db.transaction() as conn:
            self.check()
            return self._selected(conn)

    def select(self) -> None:
        """Bind the native database once and enroll this installation."""
        with self.db.transaction(immediate=True) as conn:
            self.check()
            conn.execute(
                "INSERT INTO workspace_sync_home VALUES(1,?) ON CONFLICT DO NOTHING",
                (self.binding,),
            )
            if (
                conn.execute("SELECT binding FROM workspace_sync_home").fetchone()[0]
                != self.binding
            ):
                raise ValueError("These workspaces are linked to another home")
            conn.execute(
                "INSERT INTO workspace_sync_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.selection_key,),
            )
            self.check()

    @contextmanager
    def _transaction(self, *, write=False):
        with self.db.transaction(immediate=write) as conn:
            self.check()
            if not self._selected(conn):
                raise ValueError("Workspaces are not enrolled on this installation")
            yield conn
            self.check()

    def _map_native_workspaces(self) -> None:
        """Keep assigned IDs through restarts and release the native write lock between pages."""
        after = ""
        while True:
            with self._transaction(write=True) as conn:
                rows = conn.execute(
                    """SELECT workspace_id FROM workspace_records w WHERE workspace_id>?
                       AND workspace_id!=? AND authority=? AND NOT EXISTS
                       (SELECT 1 FROM workspace_sync_ids m WHERE m.native_id=w.workspace_id)
                       ORDER BY workspace_id LIMIT 100""",
                    (after, DEFAULT_WORKSPACE_ID, WorkspaceAuthority.LOCAL_ONLY.value),
                ).fetchall()
                conn.executemany(
                    "INSERT INTO workspace_sync_ids(native_id,uid) VALUES(?,?)",
                    ((row[0], str(uuid4())) for row in rows),
                )
            if len(rows) < 100:
                return
            after = rows[-1][0]

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        """Survey both old and newly created native rows at the beginning of each scan."""
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid local workspace page")
        if not after:
            self._map_native_workspaces()
        with self._transaction() as conn:
            return [
                row[0]
                for row in conn.execute(
                    """SELECT uid FROM workspace_sync_ids WHERE uid>?
                   UNION SELECT uid FROM workspace_sync_state WHERE uid>? AND pending_id IS NOT NULL
                   ORDER BY uid LIMIT ?""",
                    (after, after, limit),
                )
            ]

    def acknowledged_head(self, uid: str) -> str | None:
        """Return the revision against which the home must prove descent."""
        with self._transaction() as conn:
            state = _state(conn, portable_id(uid))
            return state["head"] if state else None

    def outgoing(self, id: str) -> dict | None:
        """Freeze the exact request until the home definitively accepts or rejects it."""
        uid = portable_id(id)
        with self._transaction(write=True) as conn:
            state = _state(conn, uid)
            row = _native(conn, uid)
            if _review(conn, uid):
                return None
            if row is not None and (
                not _eligible(row)
                or state
                and state["native_id"] != row["workspace_id"]
            ):
                raise ReadingBookmarkHold(
                    "The workspace owner changed", portable_id=uid
                )
            if state is None or state["pending_id"] is None:
                if row is None:
                    return None
                try:
                    record = validate_record(_document(row))
                except ValueError:
                    raise ReadingBookmarkHold(
                        "The workspace has unsupported fields", portable_id=uid
                    ) from None
                if state and state["head"] is not None:
                    ack = _receipt(conn, uid, state["head"])
                    if ack is None:
                        raise ValueError(
                            "The acknowledged workspace is missing its receipt"
                        )
                    if ack["payload_hash"] == fingerprint(record):
                        return None
                conn.execute(
                    """INSERT INTO workspace_sync_state(uid,native_id,pending_id,pending_json) VALUES(?,?,?,?)
                       ON CONFLICT(uid) DO UPDATE SET pending_id=excluded.pending_id,pending_json=excluded.pending_json""",
                    (uid, row["workspace_id"], str(uuid4()), encoded(record).decode()),
                )
                state = _state(conn, uid)
            return dict(
                id=uid,
                expected_head=state["head"],
                mutation_id=state["pending_id"],
                record=validate_record(json.loads(state["pending_json"])),
            )

    def rejected(self, request: dict) -> None:
        """Release only the exact request definitively rejected by the home."""
        with self._transaction(write=True) as conn:
            conn.execute(
                """UPDATE workspace_sync_state SET pending_id=NULL,pending_json=NULL
                   WHERE uid=? AND pending_id=? AND head IS ? AND pending_json=?""",
                (
                    portable_id(request["id"]),
                    portable_id(request["mutation_id"]),
                    request["expected_head"],
                    encoded(validate_record(request["record"])).decode(),
                ),
            )

    def acknowledge(self, request: dict, head: str) -> None:
        """Record a matching reply while retaining any later native edits."""
        uid, head, record = _item(request["id"], head, request["record"])
        mutation, expected = (
            portable_id(request["mutation_id"]),
            request["expected_head"],
        )
        with self._transaction(write=True) as conn:
            ack = _receipt(conn, uid, head)
            if ack:
                if ack["payload_hash"] != fingerprint(record):
                    raise ReadingBookmarkHold(
                        "Workspace acknowledgement conflicts with its receipt",
                        portable_id=uid,
                    )
                if (ack["mutation_id"], ack["expected_head"]) == (mutation, expected):
                    return
                if head != expected:
                    raise ReadingBookmarkHold(
                        "Unexpected workspace acknowledgement", portable_id=uid
                    )
            state = _state(conn, uid)
            if not state or (
                state["pending_id"],
                state["head"],
                state["pending_json"],
            ) != (mutation, expected, encoded(record).decode()):
                raise ReadingBookmarkHold(
                    "Workspace acknowledgement does not match the staged change",
                    portable_id=uid,
                )
            _accept(
                conn,
                uid,
                head,
                record,
                state["native_id"],
                mutation=mutation,
                expected=expected,
            )

    @contextmanager
    def _materialization(self):
        effects = []
        with self._transaction(write=True) as conn:
            yield conn, effects
        for bindings, activated_default in effects:
            self.registry._workspace_change_committed(bindings, activated_default)

    def _install(self, conn, uid, head, record, row, effects):
        now = self.registry._now_factory()
        bindings, activated_default = (), False
        if row is None:
            native_id = f"workspace-local-{uuid4()}"
            conn.execute(
                """INSERT INTO workspace_records(workspace_id,name,description,authority,sync_status,
                       archived,assistant_defaults_explicit_none,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,1,?,?)""",
                (
                    native_id,
                    record["name"],
                    record["description"],
                    WorkspaceAuthority.LOCAL_ONLY.value,
                    WorkspaceSyncStatus.NOT_CONFIGURED.value,
                    int(record["archived"]),
                    now,
                    now,
                ),
            )
            conn.execute(
                "INSERT INTO workspace_sync_ids(native_id,uid) VALUES(?,?)",
                (native_id, uid),
            )
            effects.append((bindings, activated_default))
        else:
            native_id = row["workspace_id"]
            if _document(row) != record:
                native = _workspace_from_row(row)
                if record["archived"] and not native.archived:
                    bindings = archive_in_transaction(conn, native, now)
                    activated_default = native.active
                elif native.archived and not record["archived"]:
                    restore_in_transaction(conn, native, record["name"], now)
                conn.execute(
                    "UPDATE workspace_records SET name=?,description=?,updated_at=? WHERE workspace_id=?",
                    (record["name"], record["description"], now, native_id),
                )
                effects.append((bindings, activated_default))
        _accept(conn, uid, head, record, native_id)
        return "applied"

    def apply(
        self,
        id: str,
        head: str,
        record: dict | None,
        *,
        lineage: tuple[str | None, bool] | None = None,
    ) -> str:
        """Apply a conditional successor, keeping both versions on divergence."""
        uid, head, record = _item(id, head, record)
        with self._materialization() as (conn, effects):
            state = _state(conn, uid)
            prior = state["head"] if state else None
            if lineage is not None and lineage[0] != prior:
                raise ReadingBookmarkHold(
                    "The workspace changed during this scan", portable_id=uid
                )
            ack = _receipt(conn, uid, head)
            if ack and ack["payload_hash"] != fingerprint(record):
                raise ValueError(
                    "The home returned different workspaces for one revision"
                )
            row = _native(conn, uid)
            if row is None and state:
                return _hold(conn, uid, head, record, row, "missing_local")
            if row and not _eligible(row):
                return _hold(conn, uid, head, record, row, "local_authority_changed")
            if row:
                try:
                    validate_record(_document(row))
                except ValueError:
                    return _hold(
                        conn, uid, head, record, row, "unsupported_local_record"
                    )
            if row and state and state["native_id"] != row["workspace_id"]:
                return _hold(conn, uid, head, record, row, "identity_collision")
            if prior == head:
                if not ack:
                    raise ValueError(
                        "The acknowledged workspace is missing its receipt"
                    )
                conn.execute("DELETE FROM workspace_sync_reviews WHERE uid=?", (uid,))
                return "unchanged"
            other = _name_collision(conn, row, record)
            if other:
                return _hold(conn, uid, head, record, other, "name_collision")
            if prior is not None:
                if not lineage or not lineage[1] or ack:
                    return _hold(conn, uid, head, record, row, "restored_home")
                previous = _receipt(conn, uid, prior)
                if previous is None:
                    raise ValueError(
                        "The acknowledged workspace is missing its receipt"
                    )
                if state["pending_id"] or previous["payload_hash"] != fingerprint(
                    _document(row)
                ):
                    return _hold(conn, uid, head, record, row, "independent_edits")
            elif row is not None:
                return _hold(conn, uid, head, record, row, "identity_collision")
            return self._install(conn, uid, head, record, row, effects)

    def review_missing(self, observed: set[str]) -> set[str]:
        """Keep previously observed home identities absent, including unresolved adoptions."""
        with self._transaction(write=True) as conn:
            known = {
                r[0]
                for r in conn.execute(
                    """SELECT uid FROM workspace_sync_state WHERE head IS NOT NULL
                       UNION SELECT v.uid FROM workspace_sync_reviews v JOIN workspace_sync_ids m USING(uid)"""
                )
            }
            missing = known - observed
            for uid in missing:
                _hold(conn, uid, None, None, _native(conn, uid), "missing_from_home")
            held = {
                r[0] for r in conn.execute("SELECT uid FROM workspace_sync_reviews")
            }
            conn.executemany(
                "DELETE FROM workspace_sync_reviews WHERE uid=?",
                ((uid,) for uid in held - known - observed),
            )
            return missing

    def _witness(self, held):
        return fingerprint([self.binding, self.selection_key, *tuple(held)])

    def reviews(self) -> list[dict]:
        """Read both versions and bind possible decisions to the current native witness."""
        with self._transaction() as conn:
            result = []
            for held in conn.execute(
                "SELECT * FROM workspace_sync_reviews ORDER BY uid"
            ):
                uid = held["uid"]
                record = (
                    json.loads(held["record_json"])
                    if held["record_json"] is not None
                    else None
                )
                row = _native(conn, uid)
                if held["reason"] == "name_collision":
                    row = _name_collision(conn, row, record)
                actionable = held["reason"] in _REVIEW_CHOICES
                result.append(
                    dict(
                        id=uid,
                        head=held["head"],
                        record=record,
                        local=_document(row)
                        if row and held["reason"] != "unsupported_local_record"
                        else None,
                        local_revision=row["revision"] if row else None,
                        reason=held["reason"],
                        witness=self._witness(held),
                        actionable=actionable
                        and _local_witness(row) == held["local_witness"],
                    )
                )
            return result

    def resolve(self, id: str, head: str | None, witness: str, choice: str) -> str:
        """Only the displayed local revision and matching home head can be chosen."""
        uid = portable_id(id)
        if choice not in ("local", "home"):
            raise ValueError("Unknown workspace review choice")
        with self._materialization() as (conn, effects):
            held = _review(conn, uid)
            row = _native(conn, uid)
            if (
                not held
                or held["head"] != head
                or self._witness(held) != witness
                or held["reason"] not in _REVIEW_CHOICES
                or _local_witness(row) != held["local_witness"]
                or row
                and not _eligible(row)
            ):
                return "held"
            record = validate_record(json.loads(held["record_json"]))
            if _name_collision(conn, row, record):
                return "held"
            if choice == "home":
                return self._install(conn, uid, head, record, row, effects)
            if row is None:
                return "held"
            _accept(conn, uid, head, record, row["workspace_id"])
            return "applied"
