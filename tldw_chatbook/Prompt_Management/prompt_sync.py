"""The saved Prompt Library's manual two-way sync owner."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import json
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.DB.prompt_replica_rows import (
    capture_source,
    encode,
    install_record,
    materialization_issue,
    native_row,
    portable_source,
)
from tldw_chatbook.Sync_Interop.prompt_contract import fingerprint, validate_record
from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id,
    read_item,
)

if TYPE_CHECKING:
    from tldw_chatbook.DB.Prompts_DB import PromptsDatabase


def _item(uid, head, record):
    uid, head, record = read_item(
        {"id": uid, "head": head, "record": record}, validate=validate_record
    )
    if record is None:
        raise ValueError("A prompt revision needs its full active or trashed record")
    return uid, head, record


def _state(conn, uid):
    return conn.execute(
        "SELECT * FROM prompt_sync_state WHERE prompt_uuid=?", (uid,)
    ).fetchone()


def _receipt(conn, uid, head):
    return conn.execute(
        "SELECT * FROM prompt_sync_receipts WHERE prompt_uuid=? AND head=?", (uid, head)
    ).fetchone()


def _review(conn, uid):
    return conn.execute(
        "SELECT * FROM prompt_sync_reviews WHERE prompt_uuid=?", (uid,)
    ).fetchone()


def _clear_review(conn, uid):
    conn.execute("DELETE FROM prompt_sync_reviews WHERE prompt_uuid=?", (uid,))


def _hold(conn, uid, head, record, source, reason):
    encoded = encode(record) if record is not None else None
    previous = _review(conn, uid)
    if previous and previous["head"] == head and previous["record_json"] != encoded:
        raise ValueError("The home returned different prompts for one revision")
    conn.execute(
        "INSERT INTO prompt_sync_reviews VALUES(?,?,?,?,?) ON CONFLICT(prompt_uuid) DO UPDATE SET "
        "head=excluded.head, record_json=excluded.record_json, local_source_id=excluded.local_source_id, reason=excluded.reason",
        (uid, head, encoded, source["source_id"] if source else None, reason),
    )
    return "held"


def _accept(
    conn, uid, head, record, source_id, native_id, *, mutation=None, expected=None
):
    conn.execute(
        "INSERT INTO prompt_sync_receipts VALUES(?,?,?,?,?) ON CONFLICT(prompt_uuid,head) DO NOTHING",
        (uid, head, fingerprint(record), mutation, expected),
    )
    conn.execute(
        "INSERT INTO prompt_sync_state(prompt_uuid,head,accepted_source_id,native_id) VALUES(?,?,?,?) "
        "ON CONFLICT(prompt_uuid) DO UPDATE SET head=excluded.head,native_id=excluded.native_id,accepted_source_id=excluded.accepted_source_id, "
        "pending_id=NULL,pending_source_id=NULL,pending_json=NULL",
        (uid, head, source_id, native_id),
    )
    _clear_review(conn, uid)


class PromptSync:
    """Bind one physical Prompt Library to one home, with consent per installation."""

    def __init__(
        self,
        db: PromptsDatabase,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
    ) -> None:
        if not all(
            isinstance(key, str) and key.strip() for key in (binding, selection_key)
        ):
            raise ValueError("Missing prompt enrollment")
        self.db = db
        self.binding = binding
        self.selection_key = selection_key
        self.check = check

    def _selected(self, conn):
        return bool(
            conn.execute(
                "SELECT 1 FROM prompt_sync_home JOIN prompt_sync_selections ON selection_key=? WHERE binding=?",
                (self.selection_key, self.binding),
            ).fetchone()
        )

    def can_bind(self) -> bool:
        """Report whether this physical library can enroll with the authenticated home."""
        with self.db.transaction() as conn:
            self.check()
            row = conn.execute("SELECT binding FROM prompt_sync_home").fetchone()
            return row is None or row[0] == self.binding

    def selected(self) -> bool:
        """Read the selection for this home and installation."""
        with self.db.transaction() as conn:
            self.check()
            return self._selected(conn)

    def select(self) -> None:
        """Commit device consent after confirming the library is bound to this home."""
        self.db._require_prompt_mutation_transaction_ownership()
        with self.db.transaction(immediate=True) as conn:
            self.check()
            conn.execute(
                "INSERT INTO prompt_sync_home VALUES(1,?) ON CONFLICT DO NOTHING",
                (self.binding,),
            )
            if (
                conn.execute("SELECT binding FROM prompt_sync_home").fetchone()[0]
                != self.binding
            ):
                raise ValueError("This Prompt Library is linked to another home")
            conn.execute(
                "INSERT INTO prompt_sync_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.selection_key,),
            )
            self.check()

    @contextmanager
    def _transaction(self, *, write=False):
        if write:
            self.db._require_prompt_mutation_transaction_ownership()
        with self.db.transaction(immediate=write) as conn:
            self.check()
            if not self._selected(conn):
                raise ValueError("Prompts are not enrolled on this installation")
            yield conn
            self.check()

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid local Prompt Library page")
        with self._transaction() as conn:
            return [
                row[0]
                for row in conn.execute(
                    "SELECT uuid FROM Prompts WHERE artifact_type IN ('prompt','recipe') AND uuid>? ORDER BY uuid LIMIT ?",
                    (after, limit),
                )
            ]

    def unchanged_page(
        self, items: list[tuple[str, str | None, dict | None]]
    ) -> set[str]:
        """Identify accepted snapshots. A missing head denotes the local inventory."""
        unchanged = set()
        with self._transaction() as conn:
            for uid, head, record in items:
                try:
                    portable_id(uid)
                except ValueError:
                    continue  # outgoing() reports unsupported local identities.
                row = conn.execute(
                    "SELECT p.*, s.record_json AS accepted_json, r.head AS accepted_head, "
                    "r.payload_hash AS accepted_hash FROM Prompts p "
                    "JOIN prompt_sync_state a ON a.prompt_uuid=p.uuid AND a.native_id=p.id "
                    "JOIN prompt_sync_sources s ON s.prompt_uuid=p.uuid AND s.native_id=p.id "
                    "AND s.native_version=p.version AND s.source_id=a.accepted_source_id "
                    "JOIN prompt_sync_receipts r ON r.prompt_uuid=p.uuid AND r.head=a.head "
                    "WHERE p.uuid=? AND a.pending_id IS NULL AND s.record_json IS NOT NULL "
                    "AND NOT EXISTS (SELECT 1 FROM prompt_sync_reviews WHERE prompt_uuid=p.uuid)",
                    (uid,),
                ).fetchone()
                if row is None or (
                    head is not None
                    and (
                        head != row["accepted_head"]
                        or record is None
                        or fingerprint(record) != row["accepted_hash"]
                    )
                ):
                    continue
                current = portable_source(conn, row)
                if (
                    current is not None
                    and encode(current) == row["accepted_json"]
                    and fingerprint(current) == row["accepted_hash"]
                ):
                    unchanged.add(uid)
        return unchanged

    def acknowledged_head(self, uid: str) -> str | None:
        with self._transaction() as conn:
            state = _state(conn, portable_id(uid))
            return state["head"] if state else None

    def outgoing(self, id: str) -> dict | None:
        """Claim the exact native snapshot until its conditional request is settled."""
        try:
            uid = portable_id(id)
        except ValueError:
            raise ReadingBookmarkHold(
                "The local prompt has an unsupported identity"
            ) from None
        with self._transaction(write=True) as conn:
            source = capture_source(conn, native_row(conn, uid))
            if source is None or _review(conn, uid):
                return None
            conn.execute(
                "INSERT INTO prompt_sync_state(prompt_uuid,native_id) VALUES(?,?) ON CONFLICT DO NOTHING",
                (uid, source["native_id"]),
            )
            state = _state(conn, uid)
            if state["native_id"] != source["native_id"]:
                raise ReadingBookmarkHold(
                    "The native prompt identity changed", portable_id=uid
                )
            if state["pending_id"] is None:
                if source["record_json"] is None:
                    raise ReadingBookmarkHold(
                        "The native artifact cannot be shared", portable_id=uid
                    )
                if state["accepted_source_id"] == source["source_id"]:
                    return None
                if state["head"] is not None:
                    receipt = _receipt(conn, uid, state["head"])
                    if receipt is None:
                        raise ValueError(
                            "The acknowledged prompt is missing its receipt"
                        )
                    if receipt["payload_hash"] == fingerprint(
                        json.loads(source["record_json"])
                    ):
                        # A native save or revert can create a new version of identical content.
                        conn.execute(
                            "UPDATE prompt_sync_state SET accepted_source_id=? WHERE prompt_uuid=?",
                            (source["source_id"], uid),
                        )
                        return None
                conn.execute(
                    "UPDATE prompt_sync_state SET pending_id=?,pending_source_id=?,pending_json=? WHERE prompt_uuid=?",
                    (str(uuid4()), source["source_id"], source["record_json"], uid),
                )
                state = _state(conn, uid)
            return dict(
                id=uid,
                expected_head=state["head"],
                mutation_id=state["pending_id"],
                record=validate_record(json.loads(state["pending_json"])),
            )

    def rejected(self, request: dict) -> None:
        """Release this freeze only after the selected home definitively refused it."""
        with self._transaction(write=True) as conn:
            conn.execute(
                "UPDATE prompt_sync_state SET pending_id=NULL,pending_source_id=NULL,pending_json=NULL "
                "WHERE prompt_uuid=? AND pending_id=? AND head IS ? AND pending_json=?",
                (
                    portable_id(request["id"]),
                    portable_id(request["mutation_id"]),
                    request["expected_head"],
                    encode(request["record"]),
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
                    raise ReadingBookmarkHold(
                        "Prompt acknowledgement does not match its receipt",
                        portable_id=uid,
                    )
                if (receipt["mutation_id"], receipt["expected_head"]) == (
                    mutation,
                    expected,
                ):
                    return
                # A pre-existing identical write can receive its unchanged base as the home reply.
                # The exact pending mutation, base and body must still match below.
                if head != expected:
                    raise ReadingBookmarkHold(
                        "Prompt acknowledgement does not match its receipt",
                        portable_id=uid,
                    )
            state = _state(conn, uid)
            if not state or (
                state["pending_id"],
                state["head"],
                state["pending_json"],
            ) != (mutation, expected, encode(record)):
                raise ReadingBookmarkHold(
                    "Prompt acknowledgement does not match the staged edit",
                    portable_id=uid,
                )
            _accept(
                conn,
                uid,
                head,
                record,
                state["pending_source_id"],
                state["native_id"],
                mutation=mutation,
                expected=expected,
            )

    def _install(self, conn, uid, head, record, row, source):
        encoded = encode(record)
        if source is None or source["record_json"] != encoded:
            install_record(self.db, conn, uid, row, record)
            source = capture_source(conn, native_row(conn, uid))
            if source is None or source["record_json"] != encoded:
                raise ValueError(
                    "The native Prompt Library did not preserve the received record"
                )
        _accept(conn, uid, head, record, source["source_id"], source["native_id"])
        return "applied"

    def apply(
        self,
        id: str,
        head: str,
        record: dict | None,
        *,
        lineage: tuple[str | None, bool] | None = None,
    ) -> str:
        """Install a proven successor, or durably retain the home revision for review."""
        uid, head, record = _item(id, head, record)
        with self._transaction(write=True) as conn:
            state = _state(conn, uid)
            prior = state["head"] if state else None
            if lineage is not None and lineage[0] != prior:
                raise ReadingBookmarkHold(
                    "The local prompt changed during the scan", portable_id=uid
                )
            receipt = _receipt(conn, uid, head)
            if receipt and receipt["payload_hash"] != fingerprint(record):
                raise ValueError("The home returned different prompts for one revision")
            row = native_row(conn, uid)
            source = capture_source(conn, row)
            if row is None and prior is not None:
                return _hold(conn, uid, head, record, source, "missing_local")
            if row is not None and source is None:
                return _hold(conn, uid, head, record, source, "unsupported_local_kind")
            if source is not None and source["record_json"] is None:
                return _hold(
                    conn, uid, head, record, source, "unsupported_local_record"
                )
            if (
                source is not None
                and state
                and state["native_id"] != source["native_id"]
            ):
                return _hold(conn, uid, head, record, source, "identity_collision")
            if prior == head:
                if receipt is None:
                    raise ValueError("The acknowledged prompt is missing its receipt")
                _clear_review(conn, uid)
                return "unchanged"
            reason = materialization_issue(conn, uid, row, record)
            if reason is None:
                if prior and (not lineage or not lineage[1] or receipt):
                    reason = "restored_home"
                elif source is not None and prior is None:
                    reason = "identity_collision"
                elif source is not None and (
                    state["pending_id"]
                    or source["source_id"] != state["accepted_source_id"]
                ):
                    reason = "independent_edits"
            if reason:
                return _hold(conn, uid, head, record, source, reason)
            return self._install(conn, uid, head, record, row, source)

    def review_missing(self, observed: set[str]) -> set[str]:
        """A complete home inventory must account for each previously accepted identity."""
        missing = set()
        with self._transaction(write=True) as conn:
            for row in conn.execute(
                "SELECT prompt_uuid FROM prompt_sync_state WHERE head IS NOT NULL UNION "
                "SELECT r.prompt_uuid FROM prompt_sync_reviews r JOIN Prompts p ON p.uuid=r.prompt_uuid"
            ):
                uid = row[0]
                if uid not in observed:
                    source = capture_source(conn, native_row(conn, uid))
                    _hold(conn, uid, None, None, source, "missing_from_home")
                    missing.add(uid)
            for row in conn.execute("SELECT prompt_uuid FROM prompt_sync_reviews"):
                uid = row[0]
                if uid not in observed and uid not in missing:
                    _clear_review(conn, uid)
        return missing

    def _witness(self, review):
        return fingerprint(
            [
                self.binding,
                self.selection_key,
                review["prompt_uuid"],
                review["head"],
                review["local_source_id"],
                review["record_json"],
                review["reason"],
            ]
        )

    def reviews(self) -> list[dict]:
        with self._transaction(write=True) as conn:
            results = []
            for held in conn.execute(
                "SELECT * FROM prompt_sync_reviews ORDER BY prompt_uuid"
            ):
                uid = held["prompt_uuid"]
                source = capture_source(conn, native_row(conn, uid))
                record = (
                    json.loads(held["record_json"])
                    if held["record_json"] is not None
                    else None
                )
                if held["reason"] == "name_collision" and source is None:
                    other = conn.execute(
                        "SELECT * FROM Prompts WHERE name=? AND uuid<>?",
                        (record["name"], uid),
                    ).fetchone()
                    source = capture_source(conn, other)
                local = (
                    json.loads(source["record_json"])
                    if source and source["record_json"] is not None
                    else None
                )
                actionable = (source["source_id"] if source else None) == held[
                    "local_source_id"
                ] and (
                    held["reason"]
                    in (
                        "identity_collision",
                        "independent_edits",
                        "restored_home",
                        "missing_local",
                    )
                    or held["reason"] == "missing_from_home"
                    and local is not None
                )
                results.append(
                    dict(
                        id=uid,
                        head=held["head"],
                        record=record,
                        local=local,
                        local_revision=source["native_version"] if source else None,
                        reason=held["reason"],
                        witness=self._witness(held),
                        actionable=actionable,
                    )
                )
            return results

    def resolve(self, id: str, head: str | None, witness: str, choice: str) -> str:
        uid = portable_id(id)
        if choice not in ("home", "local"):
            raise ValueError("Unknown prompt conflict decision")
        with self._transaction(write=True) as conn:
            held = _review(conn, uid)
            row = native_row(conn, uid)
            source = capture_source(conn, row)
            source_id = source["source_id"] if source else None
            if (
                not held
                or held["head"] != head
                or self._witness(held) != witness
                or held["local_source_id"] != source_id
                or held["reason"]
                in (
                    "name_collision",
                    "keyword_spelling",
                    "unsupported_local_kind",
                    "unsupported_local_record",
                )
            ):
                return "held"
            if held["reason"] == "missing_from_home":
                if choice != "local" or not source or source["record_json"] is None:
                    return "held"
                conn.execute(
                    "UPDATE prompt_sync_state SET native_id=?,head=NULL,accepted_source_id=NULL,pending_id=NULL,"
                    "pending_source_id=NULL,pending_json=NULL WHERE prompt_uuid=?",
                    (source["native_id"], uid),
                )
                _clear_review(conn, uid)
                return "applied"
            record = validate_record(json.loads(held["record_json"]))
            if materialization_issue(conn, uid, row, record):
                return "held"
            if choice == "home":
                return self._install(conn, uid, head, record, row, source)
            if not source or source["record_json"] is None:
                return "held"
            accepted = (
                source_id if source["record_json"] == held["record_json"] else None
            )
            _accept(conn, uid, head, record, accepted, source["native_id"])
            return "applied"
