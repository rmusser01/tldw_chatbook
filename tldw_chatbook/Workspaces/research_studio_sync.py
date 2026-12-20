"""Exchange one saved Studio output per conditional history (ADR-413 and ADR-384)."""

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
from tldw_chatbook.Sync_Interop.research_studio_contract import (
    encoded,
    fingerprint,
    originals,
    supports_history,
    validate_record,
)
from tldw_chatbook.Sync_Interop.research_studio_files import verify_file

from .registry_service import LocalWorkspaceRegistryService
from .research_source_sync import _Dependency, _workspace
from .research_studio import (
    _file_bytes,
    _mark_file,
    _prune_files,
    _saved_states,
    _write,
)
from .research_studio_sources import translate_versions
from .workspace_sync import WorkspaceSync


_CHOICES = {"independent_edits", "restored_home"}


def _item(uid, head, record, files):
    if record is None:
        raise ValueError("Studio removals require an explicit tombstone")
    return read_item(
        dict(id=uid, head=head, record=record),
        validate=lambda value: validate_record(value, files=files),
    )


def _is_file(conn, uid):
    return bool(
        conn.execute(
            "SELECT 1 FROM research_studio_file_ids WHERE uid=?", (uid,)
        ).fetchone()
    )


def _verify_download(uid, record, files):
    artifact = record["artifact"]
    if not artifact or "file" not in artifact:
        if files is not None:
            raise ValueError("Unexpected Studio file")
        return
    try:
        descriptors = originals(artifact, record.get("history", []))
        if isinstance(files, dict):
            if files.keys() != {d["sha256"] for d in descriptors}:
                raise ValueError("Incomplete Studio timeline")
            for descriptor in descriptors:
                verify_file(
                    artifact["artifact_type"], descriptor, files[descriptor["sha256"]]
                )
        else:
            if len(descriptors) != 1:
                raise ValueError("Missing historical files")
            verify_file(artifact["artifact_type"], artifact["file"], files)
    except ValueError:
        raise ReadingBookmarkHold(
            "Studio file unavailable or changed", portable_id=uid
        ) from None


def _state(conn, uid):
    return conn.execute(
        "SELECT * FROM studio_sync_state WHERE uid=?", (uid,)
    ).fetchone()


def _receipt(conn, uid, head):
    return conn.execute(
        "SELECT * FROM studio_sync_receipts WHERE uid=? AND head=?", (uid, head)
    ).fetchone()


def _held(conn, uid):
    return conn.execute(
        "SELECT * FROM studio_sync_reviews WHERE uid=?", (uid,)
    ).fetchone()


def _target(conn, uid, state, workspace=None):
    """An acknowledged parent and the original native output must still agree."""
    row = conn.execute(
        """SELECT a.*,m.uid AS workspace_uid FROM research_studio_artifacts a
           LEFT JOIN workspace_sync_ids m ON m.native_id=a.workspace_id WHERE a.uid=?""",
        (uid,),
    ).fetchone()
    if not row and (state or workspace is None):
        raise _Dependency("missing_local")
    if workspace is None:
        workspace = row["workspace_uid"]
    native = _workspace(conn, workspace)
    if row and (row["workspace_id"] != native or row["workspace_uid"] != workspace):
        raise _Dependency("workspace_changed")
    if state and (
        state["workspace_uid"] != workspace or state["native_id"] != row["id"]
    ):
        raise _Dependency("identity_collision")
    return native, row


def _capture(conn, row):
    if row is None:
        return None
    workspace = row["workspace_uid"]
    artifact = None
    try:
        history = []
        if row["artifact_json"] is not None:
            current, prior = _saved_states(row)
            artifact, *history = translate_versions(
                conn, workspace, [current, *prior], to_wire=True
            )
        file_record = _is_file(conn, row["uid"])
        return validate_record(
            dict(
                v=2 if file_record else 1,
                workspace_id=workspace,
                deleted=artifact is None,
                artifact=artifact,
                **({"history": history} if history else {}),
            ),
            files=file_record,
        )
    except ValueError:
        raise _Dependency("source_unavailable") from None


def _decode(conn, record):
    if record["deleted"]:
        return None
    try:
        artifact, *history = translate_versions(
            conn,
            record["workspace_id"],
            [record["artifact"], *record.get("history", [])],
            to_wire=False,
        )
        if history:
            artifact["history"] = history
        return artifact
    except ValueError:
        raise _Dependency("source_unavailable") from None


def _accept(conn, uid, head, record, native_id, *, mutation=None, expected=None):
    conn.execute(
        """INSERT INTO studio_sync_receipts VALUES(?,?,?,?,?)
           ON CONFLICT(uid,head) DO NOTHING""",
        (uid, head, fingerprint(record), mutation, expected),
    )
    conn.execute(
        """INSERT INTO studio_sync_state(uid,native_id,workspace_uid,head) VALUES(?,?,?,?)
           ON CONFLICT(uid) DO UPDATE SET head=excluded.head,pending_id=NULL,pending_json=NULL""",
        (uid, native_id, record["workspace_id"], head),
    )
    conn.execute("DELETE FROM studio_sync_reviews WHERE uid=?", (uid,))
    if record["v"] == 2:
        _prune_files(conn, uid)
    return "applied"


def _local_witness(row, local):
    return fingerprint([row["id"], row["version"], local]) if row else None


def _hold(conn, uid, head, record, reason, *, row=None, local=None):
    conn.execute(
        """INSERT INTO studio_sync_reviews VALUES(?,?,?,?,?)
           ON CONFLICT(uid) DO UPDATE SET head=excluded.head,record_json=excluded.record_json,
           local_witness=excluded.local_witness,reason=excluded.reason""",
        (
            uid,
            head,
            encoded(record).decode() if record else None,
            _local_witness(row, local),
            reason,
        ),
    )
    return "held"


class ResearchStudioSync:
    """Bind Studio consent, pending writes, native changes and receipts to WorkspaceDB."""

    def __init__(
        self,
        registry: LocalWorkspaceRegistryService,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
        *,
        workspace_key: str,
        files_key: str | None = None,
    ) -> None:
        if not isinstance(selection_key, str) or not selection_key.strip():
            raise ValueError("Missing Studio enrollment")
        if files_key is not None and (
            not isinstance(files_key, str)
            or not files_key.strip()
            or files_key == selection_key
        ):
            raise ValueError("Invalid Studio file enrollment")
        self.files_key = files_key
        self.workspace = WorkspaceSync(registry, binding, workspace_key, check)
        self.registry, self.db = registry, registry.db
        self.binding, self.selection_key, self.check = binding, selection_key, check

    @property
    def files(self) -> bool:
        """Whether this operation also requests the separate file selection."""
        return self.files_key is not None

    def can_bind(self) -> bool:
        """Require the same home and installation to be enrolled for workspaces."""
        if not self.workspace.selected():
            return False
        with self.db.transaction() as conn:
            return not self.files or self._enrolled(conn, self.selection_key)

    @staticmethod
    def _enrolled(conn, key):
        return bool(
            conn.execute(
                "SELECT 1 FROM studio_sync_selections WHERE selection_key=?",
                (key,),
            ).fetchone()
        )

    def _selected(self, conn):
        return self._enrolled(conn, self.selection_key) and (
            not self.files or self._enrolled(conn, self.files_key)
        )

    def selected(self) -> bool:
        """Check both parent and Studio consent in the current library."""
        with self.db.transaction() as conn:
            self.check()
            return self.workspace._selected(conn) and self._selected(conn)

    def select(self) -> None:
        """Enable exchange for this installation and home."""
        with self.workspace._transaction(write=True) as conn:
            if self.files and not self._enrolled(conn, self.selection_key):
                raise ValueError("Research Studio must be enrolled before files")
            conn.execute(
                "INSERT INTO studio_sync_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.files_key or self.selection_key,),
            )

    @contextmanager
    def _transaction(self, *, write=False):
        with self.workspace._transaction(write=write) as conn:
            if not self._selected(conn):
                raise ValueError("Research Studio is not enrolled")
            yield conn

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        """Include every linked history and newly saved live output."""
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid Studio page")
        with self._transaction() as conn:
            return [
                r[0]
                for r in conn.execute(
                    """SELECT uid FROM research_studio_artifacts WHERE uid>? AND artifact_json IS NOT NULL
                       AND (? OR uid NOT IN (SELECT uid FROM research_studio_file_ids))
                       UNION SELECT uid FROM studio_sync_state WHERE uid>?
                       AND (? OR uid NOT IN (SELECT uid FROM research_studio_file_ids))
                       ORDER BY uid LIMIT ?""",
                    (after, self.files, after, self.files, limit),
                )
            ]

    def acknowledged_head(self, uid: str) -> str | None:
        """Read the basis for the home ancestry check."""
        with self._transaction() as conn:
            uid = portable_id(uid)
            if not self.files and _is_file(conn, uid):
                return None
            state = _state(conn, uid)
            return state["head"] if state else None

    def outgoing(self, id: str) -> dict | None:
        """Replay an immutable pending write or stage the next local change."""
        uid = portable_id(id)
        with self._transaction(write=True) as conn:
            if not self.files and _is_file(conn, uid):
                return None
            held = _held(conn, uid)
            state = _state(conn, uid)
            if held and not (
                held["reason"] == "pending_upload" and state and state["pending_id"]
            ):
                return None
            head = state["head"] if state else None
            try:
                _, row = _target(conn, uid, state)
                if state and state["pending_id"]:
                    record = validate_record(
                        json.loads(state["pending_json"]), files=self.files
                    )
                    if record["workspace_id"] != row["workspace_uid"]:
                        raise _Dependency("workspace_changed")
                    _decode(conn, record)
                    return dict(
                        id=uid,
                        expected_head=head,
                        mutation_id=state["pending_id"],
                        record=record,
                    )
                record = _capture(conn, row)
            except _Dependency as exc:
                raise ReadingBookmarkHold(str(exc), portable_id=uid) from None
            if not head and record["deleted"]:
                return None
            if head:
                previous = _receipt(conn, uid, head)
                if not previous:
                    raise ValueError("Missing Studio receipt")
                if previous["payload_hash"] == fingerprint(record):
                    return None
            if record["v"] == 2 and not record["deleted"]:
                # A broken original must not pin a mutation that can never be retried.
                try:
                    for descriptor in originals(
                        record["artifact"], record.get("history", [])
                    ):
                        _file_bytes(
                            conn, uid, {**record["artifact"], "file": descriptor}
                        )
                except ValueError:
                    raise ReadingBookmarkHold(
                        "Studio file upload unavailable", portable_id=uid
                    ) from None
            mutation = str(uuid4())
            conn.execute(
                """INSERT INTO studio_sync_state(uid,native_id,workspace_uid,pending_id,pending_json)
                   VALUES(?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET
                   pending_id=excluded.pending_id,pending_json=excluded.pending_json""",
                (
                    uid,
                    row["id"],
                    row["workspace_uid"],
                    mutation,
                    encoded(record).decode(),
                ),
            )
            return dict(id=uid, expected_head=head, mutation_id=mutation, record=record)

    def outgoing_files(self, request: dict, *, digest: str | None = None) -> bytes:
        """Read the exact staged original only under its current workspace consent."""
        uid = portable_id(request["id"])
        with self._transaction() as conn:
            record = validate_record(request["record"], files=self.files)
            state = _state(conn, uid)
            if (
                record["v"] != 2
                or record["deleted"]
                or not state
                or not state["pending_id"]
                or (state["head"], state["pending_id"], state["pending_json"])
                != (
                    request["expected_head"],
                    request["mutation_id"],
                    encoded(record).decode(),
                )
            ):
                raise ReadingBookmarkHold("Studio file upload changed", portable_id=uid)
            try:
                _target(conn, uid, state, record["workspace_id"])
                _decode(conn, record)
                artifact = record["artifact"]
                if digest is None:
                    return _file_bytes(conn, uid, artifact)
                for descriptor in originals(artifact, record.get("history", [])):
                    if descriptor["sha256"] == digest:
                        return _file_bytes(conn, uid, {**artifact, "file": descriptor})
                raise ValueError("File outside the staged Studio history")
            except ValueError:
                raise ReadingBookmarkHold(
                    "Studio file upload unavailable", portable_id=uid
                ) from None

    def rejected(self, request: dict) -> None:
        """Unstage only the exact request the selected home declined."""
        with self._transaction(write=True) as conn:
            record = validate_record(request["record"], files=self.files)
            uid = portable_id(request["id"])
            result = conn.execute(
                """UPDATE studio_sync_state SET pending_id=NULL,pending_json=NULL
                   WHERE uid=? AND head IS ? AND pending_id=? AND pending_json=?""",
                (
                    uid,
                    request["expected_head"],
                    portable_id(request["mutation_id"]),
                    encoded(record).decode(),
                ),
            )
            if result.rowcount and record["v"] == 2:
                _prune_files(conn, uid)

    def acknowledge(self, request: dict, head: str) -> None:
        """Commit a matching receipt without overwriting edits made during transfer."""
        uid, head, record = _item(request["id"], head, request["record"], self.files)
        mutation, expected = (
            portable_id(request["mutation_id"]),
            request["expected_head"],
        )
        with self._transaction(write=True) as conn:
            ack = _receipt(conn, uid, head)
            if ack:
                if ack["payload_hash"] != fingerprint(record):
                    raise ValueError("Studio acknowledgement changed")
                if (ack["mutation_id"], ack["expected_head"]) == (mutation, expected):
                    return
            state = _state(conn, uid)
            if (
                not state
                or (ack and head != expected)
                or (state["head"], state["pending_id"], state["pending_json"])
                != (expected, mutation, encoded(record).decode())
            ):
                raise ReadingBookmarkHold(
                    "Stale Studio acknowledgement", portable_id=uid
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

    def apply(
        self,
        id: str,
        head: str,
        record: dict,
        *,
        lineage: tuple[str | None, bool] | None = None,
        files: bytes | dict[str, bytes] | None = None,
    ) -> str:
        """Install one verified successor and its receipt, or retain it for review."""
        uid, head, record = _item(id, head, record, self.files)
        with self._transaction(write=True) as conn:
            file_record = _is_file(conn, uid)
            if file_record and record["v"] != 2:
                raise ReadingBookmarkHold("Studio identity changed", portable_id=uid)
            state = _state(conn, uid)
            prior = state["head"] if state else None
            if lineage and lineage[0] != prior:
                raise ReadingBookmarkHold("Studio history changed", portable_id=uid)
            receipt, held = _receipt(conn, uid, head), _held(conn, uid)
            if record["v"] == 2 and not file_record:
                if (
                    state
                    or held
                    or conn.execute(
                        "SELECT 1 FROM research_studio_artifacts WHERE uid=?", (uid,)
                    ).fetchone()
                ):
                    raise ReadingBookmarkHold(
                        "Studio identity changed", portable_id=uid
                    )
                # A held source or a first-seen tombstone also needs a durable
                # privacy boundary even if no live artifact has ever existed.
                _mark_file(conn, uid)
            if (receipt and receipt["payload_hash"] != fingerprint(record)) or (
                held
                and held["head"] == head
                and held["record_json"] != encoded(record).decode()
            ):
                raise ValueError("Studio revision changed")
            if prior != head or files is not None:
                _verify_download(uid, record, files)
            # A source edit can block a lost-reply retry while the home scan
            # still returns the accepted output. Settle the exact staged write
            # before classifying a successor as an independent edit.
            if state and state["pending_id"]:
                return _hold(conn, uid, head, record, "pending_upload")
            try:
                native, row = _target(conn, uid, state, record["workspace_id"])
                if row and not prior:
                    return _hold(conn, uid, head, record, "identity_collision")
                local = _capture(conn, row)
                artifact = _decode(conn, record)
            except _Dependency as exc:
                return _hold(conn, uid, head, record, str(exc))
            if prior:
                previous = _receipt(conn, uid, prior)
                if not previous:
                    raise ValueError("Missing Studio receipt")
                if prior == head:
                    conn.execute("DELETE FROM studio_sync_reviews WHERE uid=?", (uid,))
                    return "unchanged"
                if artifact and (
                    artifact["artifact_type"] != row["artifact_type"]
                    or (
                        not local["deleted"]
                        and supports_history(artifact)
                        != supports_history(local["artifact"])
                    )
                ):
                    return _hold(conn, uid, head, record, "identity_collision")
                dirty = previous["payload_hash"] != fingerprint(local)
                if local["deleted"] and not dirty and not record["deleted"]:
                    return _hold(conn, uid, head, record, "removed")
                if not lineage or not lineage[1] or receipt:
                    return _hold(
                        conn, uid, head, record, "restored_home", row=row, local=local
                    )
                if dirty:
                    return _hold(
                        conn,
                        uid,
                        head,
                        record,
                        "independent_edits",
                        row=row,
                        local=local,
                    )
            if local != record:
                row = _write(
                    conn,
                    native,
                    uid,
                    artifact,
                    self.registry._now_factory(),
                    row,
                    file_bytes=files,
                )
            return _accept(conn, uid, head, record, row["id"])

    def review_missing(self, observed: set[str]) -> set[str]:
        """An absent history supplies no permission to publish a replacement."""
        with self._transaction(write=True) as conn:
            known = {
                r[0]
                for r in conn.execute(
                    """SELECT uid FROM studio_sync_state WHERE head IS NOT NULL
                       AND (? OR uid NOT IN (SELECT uid FROM research_studio_file_ids))
                       UNION SELECT uid FROM studio_sync_reviews
                       WHERE ? OR uid NOT IN (SELECT uid FROM research_studio_file_ids)""",
                    (self.files, self.files),
                )
            }
            missing = known - observed
            for uid in missing:
                _hold(conn, uid, None, None, "missing_from_home")
            return missing

    def _witness(self, held):
        return fingerprint(
            [self.binding, self.selection_key, self.files_key, *tuple(held)]
        )

    def _review_target(self, conn, held, record):
        """Recheck local version, parent and every source before honoring a choice."""
        if not record:
            return None, None, None
        uid = held["uid"]
        state = _state(conn, uid)
        try:
            _, row = _target(conn, uid, state, record["workspace_id"])
            local = _capture(conn, row)
            artifact = _decode(conn, record)
        except _Dependency:
            return None, None, None
        if (
            not state
            or state["pending_id"]
            or held["reason"] not in _CHOICES
            or _local_witness(row, local) != held["local_witness"]
        ):
            return None, local, None
        return row, local, artifact

    def reviews(self) -> list[dict]:
        """Compare both saved versions and mark stale decisions as unavailable."""
        with self._transaction() as conn:
            result = []
            for held in conn.execute(
                """SELECT * FROM studio_sync_reviews
                   WHERE ? OR uid NOT IN (SELECT uid FROM research_studio_file_ids)
                   ORDER BY uid""",
                (self.files,),
            ):
                record = (
                    json.loads(held["record_json"]) if held["record_json"] else None
                )
                row, local, _ = self._review_target(conn, held, record)
                result.append(
                    dict(
                        id=held["uid"],
                        head=held["head"],
                        record=record,
                        local=local,
                        reason=held["reason"],
                        witness=self._witness(held),
                        actionable=row is not None,
                    )
                )
            return result

    def resolve(
        self,
        id: str,
        head: str | None,
        witness: str,
        choice: str,
        *,
        files: bytes | dict[str, bytes] | None = None,
    ) -> str:
        """Take the held home version or base the next local upload on that head."""
        uid = portable_id(id)
        if choice not in ("home", "local"):
            raise ValueError("Unknown Studio review choice")
        with self._transaction(write=True) as conn:
            if not self.files and _is_file(conn, uid):
                return "held"
            held = _held(conn, uid)
            if (
                not held
                or not head
                or held["head"] != head
                or self._witness(held) != witness
            ):
                return "held"
            record = validate_record(json.loads(held["record_json"]), files=self.files)
            row, local, artifact = self._review_target(conn, held, record)
            if not row:
                return "held"
            if choice == "home" or files is not None:
                _verify_download(uid, record, files)
            if choice == "local" and record["deleted"] and not local["deleted"]:
                # Home removal retires the identity. Keep the edit as a new output
                # and accept the original tombstone in this same transaction.
                copy = json.loads(row["artifact_json"])
                _write(
                    conn,
                    row["workspace_id"],
                    str(uuid4()),
                    copy,
                    self.registry._now_factory(),
                    None,
                    file_bytes={
                        descriptor["sha256"]: _file_bytes(
                            conn, uid, {**copy, "file": descriptor}
                        )
                        for descriptor in originals(copy, copy.get("history", []))
                    }
                    if "file" in copy
                    else None,
                )
            if (choice == "home" or record["deleted"]) and local != record:
                _write(
                    conn,
                    row["workspace_id"],
                    uid,
                    artifact,
                    self.registry._now_factory(),
                    row,
                    file_bytes=files,
                )
            return _accept(conn, uid, head, record, row["id"])
