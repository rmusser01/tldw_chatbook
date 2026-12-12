"""Restartable inventory and ordinary local-change custody for one physical Notes source."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import json
import sqlite3
from typing import TYPE_CHECKING

from tldw_chatbook.Backup_Recovery.activation import execution_scope
from tldw_chatbook.DB.notes_sync_capture import (
    capture_first_link_change as capture_first_link_change,
    note_sync_contents,
    purge_first_link_change as purge_first_link_change,
    register_first_link_writer as register_first_link_writer,
)
from tldw_chatbook.Sync_Interop.validation import is_valid_notes_note_payload

if TYPE_CHECKING:
    from tldw_chatbook.Notes.notes_publication import NotesPublication


class NotesFirstLinkCheckpointChanged(ValueError):
    """Another first-link worker committed this checkpoint first."""


@dataclass(frozen=True)
class NotesFirstLinkState:
    """Owner-scoped positions in the filtered remote stream and local ID inventory."""

    binding_id: int
    server_profile_id: str = field(repr=False)
    authenticated_principal_id: str = field(repr=False)
    dataset_id: str = field(repr=False)
    device_id: str = field(repr=False)
    source_dev: int = field(repr=False)
    source_ino: int = field(repr=False)
    enrollment_revision: str = field(repr=False)
    server_owner_user_id: str | None = field(repr=False)
    adapter_filter: str
    phase: str
    capture_after: str | None = field(repr=False)
    frontier: int | None
    remote_cursor: int
    local_through: str | None = field(repr=False)
    local_after: str | None = field(repr=False)
    local_hold: str | None
    catch_up_frontier: int | None
    inventory_offset: int | None
    inventory_projected: int
    inventory_trashed: int
    checkpoint_revision: int
    review_object_id: str | None = field(repr=False)


def first_link_purged(
    cursor: sqlite3.Cursor, scope: tuple[str, str, str], local_note_id: str
) -> bool:
    """Check a scoped, content-free local purge before reusing an incoming identity."""
    return (
        cursor.execute(
            """SELECT 1 FROM note_sync_first_link_purges JOIN note_sync_publish_bindings USING(binding_id)
           WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND local_note_id=?""",
            (*scope, local_note_id),
        ).fetchone()
        is not None
    )


class _InventoryHold(Exception):
    """Roll back this one row while committing the page's earlier durable work."""


class NotesFirstLinkStore:
    """Advance one enrollment only through authorized, compare-and-set product commits."""

    def __init__(
        self, writer: NotesPublication, *, check_scope: Callable[[], None] | None = None
    ) -> None:
        self.writer = writer
        self.check_scope = check_scope

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Cursor]:
        writer = self.writer
        with execution_scope(
            ("config", "runtime.sync_state", "db.chachanotes.primary"), writer.path
        ) as allowed:
            if not allowed:
                raise PermissionError("Notes first-link source is unavailable")
            # SQLite's ordinary writer can create a missing database when it reopens.
            if writer._source_identity() != writer.identity:
                raise PermissionError("Notes first-link source changed")
            if writer.db.get_connection().in_transaction:
                raise RuntimeError("Notes first link requires its own commit boundary")
            with writer.db.transaction(immediate=True) as cursor:
                with writer.capture_source():
                    writer._check_owner(cursor)
                    if self.check_scope is not None:
                        self.check_scope()
                    yield cursor
                    writer._check_owner(cursor)
                    if self.check_scope is not None:
                        self.check_scope()

    def _read(self, cursor: sqlite3.Cursor) -> NotesFirstLinkState | None:
        row = cursor.execute(
            """SELECT f.*, b.server_profile_id,b.authenticated_principal_id,b.dataset_id,b.device_id,b.source_dev,b.source_ino
               FROM note_sync_first_links f JOIN note_sync_publish_bindings b USING(binding_id)
               WHERE binding_id=?""",
            (self.writer.binding_id,),
        ).fetchone()
        return NotesFirstLinkState(**dict(row)) if row is not None else None

    def get(self) -> NotesFirstLinkState | None:
        """Read the checkpoint of this exact active source and account."""
        with self._transaction() as cursor:
            return self._read(cursor)

    def start(self, enrollment_revision: str) -> NotesFirstLinkState:
        """Pin a stable initial local keyset and begin capturing later mutations before enumeration."""
        if not isinstance(enrollment_revision, str) or not enrollment_revision.strip():
            raise ValueError(
                "A Notes first link requires a current enrollment revision"
            )
        with self._transaction() as cursor:
            prior = self._read(cursor)
            if prior is not None:
                if prior.enrollment_revision != enrollment_revision:
                    raise PermissionError("Notes first-link enrollment changed")
                return prior
            other = cursor.execute(
                "SELECT binding_id FROM note_sync_first_links LIMIT 1"
            ).fetchone()
            if other:
                authorized = (
                    self.writer.db._CURRENT_SCHEMA_VERSION >= 95
                    and cursor.execute(
                        """SELECT 1 FROM note_sync_purge_scopes WHERE server_profile_id=?
                       AND authenticated_principal_id=? AND dataset_id=? AND verified_dev=?
                       AND verified_ino=? AND verified_device_id=? AND rebind_from=?""",
                        (
                            *self.writer.replica.scope,
                            *self.writer.identity,
                            self.writer.device_id,
                            other[0],
                        ),
                    ).fetchone()
                )
                if not authorized:
                    raise PermissionError(
                        "Notes first link belongs to another enrolled source"
                    )
                if cursor.execute(
                    """SELECT 1 FROM note_sync_publish_intents WHERE binding_id=?
                                   UNION ALL SELECT 1 FROM note_sync_first_link_changes WHERE binding_id=?
                                   UNION ALL SELECT 1 FROM note_sync_collision_reviews WHERE binding_id=?
                                   AND choice IS NULL LIMIT 1""",
                    (other[0],) * 3,
                ).fetchone():
                    raise PermissionError(
                        "Restored Notes have retained edits requiring review"
                    )
            cursor.execute(
                """INSERT INTO note_sync_first_links(binding_id,enrollment_revision,adapter_filter,phase,local_through)
                   VALUES(?,?,'notes.note:v1','capture',(SELECT max(id) FROM notes))""",
                (self.writer.binding_id, enrollment_revision),
            )
            if other:
                # Rebind only after the home deletion authority has reconciled the copied source.
                # Accepted per-object lineage survives; an old device's open requests never move.
                for statement in (
                    "UPDATE note_sync_first_link_purges SET binding_id=? WHERE binding_id=?",
                    "UPDATE note_sync_publish_objects SET binding_id=? WHERE binding_id=?",
                ):
                    cursor.execute(statement, (self.writer.binding_id, other[0]))
                cursor.execute(
                    "DELETE FROM note_sync_collision_reviews WHERE binding_id=?",
                    (other[0],),
                )
                cursor.execute(
                    "DELETE FROM note_sync_first_links WHERE binding_id=?", (other[0],)
                )
                cursor.execute(
                    """UPDATE note_sync_purge_scopes SET rebind_from=NULL WHERE rebind_from=?
                                  AND verified_device_id=?""",
                    (other[0], self.writer.device_id),
                )
            return self._read(cursor)

    def _expect(self, cursor: sqlite3.Cursor, expected: NotesFirstLinkState) -> None:
        if expected is None or self._read(cursor) != expected:
            raise NotesFirstLinkCheckpointChanged("Notes first-link checkpoint changed")

    def bind_server_owner(
        self, expected: NotesFirstLinkState, server_owner_user_id: str
    ) -> NotesFirstLinkState:
        """Pin the authenticated server account once, before the first capture page is accepted."""
        if (
            not isinstance(server_owner_user_id, str)
            or not server_owner_user_id.strip()
        ):
            raise PermissionError("Notes first link requires a verified server owner")
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if expected.server_owner_user_id == server_owner_user_id:
                return expected
            if (
                expected.server_owner_user_id is not None
                or expected.phase != "capture"
                or expected.frontier is not None
                or expected.capture_after is not None
            ):
                raise PermissionError("Notes first-link server owner changed")
            return self._save(
                cursor,
                expected,
                replace(expected, server_owner_user_id=server_owner_user_id),
            )

    @staticmethod
    def _save(
        cursor: sqlite3.Cursor,
        previous: NotesFirstLinkState,
        state: NotesFirstLinkState,
        *,
        progressed: bool = False,
    ) -> NotesFirstLinkState:
        if state == previous and not progressed:
            return state
        state = replace(state, checkpoint_revision=previous.checkpoint_revision + 1)
        cursor.execute(
            """UPDATE note_sync_first_links SET phase=?,capture_after=?,frontier=?,remote_cursor=?,
               local_after=?,local_hold=?,catch_up_frontier=?,inventory_offset=?,review_object_id=?,
               inventory_projected=?,inventory_trashed=?,checkpoint_revision=?,server_owner_user_id=? WHERE binding_id=?""",
            (
                state.phase,
                state.capture_after,
                state.frontier,
                state.remote_cursor,
                state.local_after,
                state.local_hold,
                state.catch_up_frontier,
                state.inventory_offset,
                state.review_object_id,
                state.inventory_projected,
                state.inventory_trashed,
                state.checkpoint_revision,
                state.server_owner_user_id,
                state.binding_id,
            ),
        )
        return state

    def retarget_after_purge(
        self, expected: NotesFirstLinkState, *, live: int, retired: int
    ) -> NotesFirstLinkState | None:
        """Retire an unreachable scan target only after this owner acknowledged a deletion."""
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if retired < max(
                expected.frontier or 0,
                expected.remote_cursor,
                expected.catch_up_frontier or 0,
            ):
                return None
            verified = cursor.execute(
                """SELECT 1 FROM note_sync_purge_scopes s
                   JOIN note_sync_purges p ON p.scope_id=s.scope_id AND p.barrier_sequence=s.watermark
                   JOIN note_sync_purge_acks a ON a.scope_id=p.scope_id AND a.purge_id=p.purge_id
                   WHERE s.server_profile_id=? AND s.authenticated_principal_id=? AND s.dataset_id=?
                     AND s.owner_id=? AND s.verified_device_id=? AND a.binding_id=?
                     AND NOT EXISTS (SELECT 1 FROM note_sync_replica_receipts r
                       WHERE r.server_profile_id=s.server_profile_id AND r.authenticated_principal_id=s.authenticated_principal_id
                         AND r.dataset_id=s.dataset_id AND r.server_cursor>?)""",
                (
                    *self.writer.replica.scope,
                    expected.server_owner_user_id,
                    expected.device_id,
                    expected.binding_id,
                    live,
                ),
            ).fetchone()
            if not verified:
                return None
            # An observed target can disappear before delivery. Keep the delivered
            # cursor and never make the retired ordinal itself a new pull target.
            through = max(live, expected.remote_cursor)
            return self._save(
                cursor,
                expected,
                replace(
                    expected,
                    frontier=min(expected.frontier, through)
                    if expected.frontier is not None
                    else None,
                    catch_up_frontier=min(expected.catch_up_frontier, through)
                    if expected.catch_up_frontier is not None
                    else None,
                ),
            )

    def checkpoint(
        self, expected: NotesFirstLinkState, **changes
    ) -> NotesFirstLinkState:
        """Persist an authenticated page or frontier if its predecessor is still current."""
        if changes.keys() - {
            "phase",
            "capture_after",
            "frontier",
            "remote_cursor",
            "catch_up_frontier",
            "inventory_offset",
            "inventory_projected",
            "inventory_trashed",
            "review_object_id",
        }:
            raise ValueError("Unknown Notes first-link checkpoint field")
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if expected.server_owner_user_id is None:
                raise PermissionError(
                    "Notes first link requires a verified server owner"
                )
            updated = replace(expected, local_hold=None, **changes)
            transitions = {
                "capture": {"capture", "remote"},
                "remote": {"remote", "local"},
                "publish": {"catch_up"},
                "catch_up": {"catch_up", "recapture"},
                "recapture": {"recapture", "catch_up"},
            }
            if updated.phase not in transitions.get(expected.phase, ()):
                raise ValueError("Invalid Notes first-link phase transition")
            for number in (
                updated.frontier,
                updated.catch_up_frontier,
                updated.inventory_offset,
                updated.remote_cursor,
                updated.inventory_projected,
                updated.inventory_trashed,
            ):
                if number is not None and (type(number) is not int or number < 0):
                    raise ValueError("Invalid Notes first-link cursor")
            if (
                updated.remote_cursor is None
                or updated.remote_cursor < expected.remote_cursor
                or updated.frontier is None
                and updated.phase != "capture"
                or expected.frontier is not None
                and (updated.frontier is None or updated.frontier < expected.frontier)
                or expected.phase != "capture"
                and updated.frontier != expected.frontier
                or updated.phase == "remote"
                and updated.remote_cursor > updated.frontier
                or updated.phase == "local"
                and updated.remote_cursor != updated.frontier
                or updated.catch_up_frontier is not None
                and updated.catch_up_frontier < updated.remote_cursor
                or updated.inventory_projected is None
                or updated.inventory_trashed is None
                or updated.inventory_trashed > updated.inventory_projected
                or updated.review_object_id is not None
                and (
                    updated.phase not in {"remote", "catch_up"}
                    or not isinstance(updated.review_object_id, str)
                    or not updated.review_object_id
                )
            ):
                raise ValueError("Invalid Notes first-link frontier")
            return self._save(cursor, expected, updated)

    def _issue(self, cursor: sqlite3.Cursor, payload: dict) -> str | None:
        if not is_valid_notes_note_payload(payload):
            return "unsupported_note_payload"
        owner = self.writer.replica
        if owner.note_link_mapping_required(
            cursor, payload["content"], from_server=False
        ):
            return "note_link_mapping_required"
        conversation, message = (
            payload.get("conversation_id"),
            payload.get("message_id"),
        )
        if (conversation is not None or message is not None) and (
            owner.dependencies_present is None
            or not owner.dependencies_present(
                cursor, owner.scope, conversation, message
            )
        ):
            return "missing_note_dependency"
        return None

    def _stage_note(self, cursor: sqlite3.Cursor, local_id: str) -> None:
        writer = self.writer
        note = cursor.execute("SELECT * FROM notes WHERE id=?", (local_id,)).fetchone()
        head = writer._accepted_head(cursor, local_id)
        obj = writer._claimed_object(cursor, local_id)
        if writer.first_link_purged(cursor, local_id) or (
            obj is not None and obj["purged"]
        ):
            raise _InventoryHold("note_local_purge_pending")
        if (
            note is None
            or (head is not None and writer._head_scope(head) != writer.replica.scope)
            or (obj is not None and obj["binding_id"] != writer.binding_id)
        ):
            raise _InventoryHold("note_owner_mismatch")
        if (head is not None or obj is not None) and not writer._witness(
            cursor, local_id
        ):
            raise _InventoryHold("note_owner_diverged")
        if not writer.db.is_note_dispatchable(local_id, cursor=cursor):
            raise _InventoryHold("note_organization_pending")
        tail = cursor.execute(
            """SELECT local_version,operation FROM note_sync_publish_intents WHERE binding_id=?
               AND local_note_id=? ORDER BY local_version DESC LIMIT 1""",
            (writer.binding_id, local_id),
        ).fetchone()
        last = (
            tail["local_version"]
            if tail
            else head["synced_local_version"]
            if head
            else 0
        )
        deleted = (
            tail["operation"] == "trash" if tail else bool(head and head["deleted"])
        )
        if obj is not None and not last:
            raise _InventoryHold("note_owner_diverged")
        if not last and writer._wire_claimed(cursor, local_id):
            raise _InventoryHold("note_identity_collision")

        def append(version: int, operation: str, payload: dict) -> None:
            nonlocal last, deleted, obj
            if operation != "trash":
                issue = self._issue(cursor, payload)
                if issue:
                    raise _InventoryHold(issue)
            if obj is None:
                writer._reserve(
                    cursor,
                    local_id,
                    head["object_id"] if head is not None else local_id,
                )
                obj = writer._claimed_object(cursor, local_id)
            writer._append_snapshot(cursor, local_id, version, operation, payload)
            last, deleted = version, operation == "trash"

        baseline_issue = None
        changes = cursor.connection.execute(
            """SELECT * FROM note_sync_first_link_changes WHERE binding_id=? AND local_note_id=?
               ORDER BY local_version""",
            (writer.binding_id, local_id),
        )
        for change in changes:
            version, operation = change["local_version"], change["operation"]
            if operation == "unverified":
                raise _InventoryHold("note_source_unverified")
            if version <= last:
                continue
            payload = json.loads(change["payload_json"])
            if not last:
                if change["deleted"]:
                    if operation == "baseline":
                        baseline_issue = "note_retained_trash_requires_review"
                        continue
                    raise _InventoryHold(
                        baseline_issue or "note_retained_trash_requires_review"
                    )
                issue = self._issue(cursor, payload)
                if issue and (
                    operation == "baseline"
                    or operation in {"create", "edit"}
                    and issue == "unsupported_note_payload"
                ):
                    # Library creates a blank draft. Its first supported Save can
                    # establish this object's remote identity at that local version.
                    baseline_issue = issue
                    continue
                append(version, "create", payload)
                continue
            if (
                operation not in {"edit", "trash", "restore"}
                or version != last + 1
                or deleted != (operation == "restore")
            ):
                raise _InventoryHold("note_owner_diverged")
            append(version, operation, payload)

        if not last:
            if baseline_issue:
                raise _InventoryHold(baseline_issue)
            if note["deleted"]:
                raise _InventoryHold("note_retained_trash_requires_review")
            append(note["version"], "create", note_sync_contents(note))
        if last != note["version"] or deleted != bool(note["deleted"]):
            raise _InventoryHold("note_owner_diverged")
        writer.finish_review_capture(cursor, local_id)

    def scan_local_page(
        self, expected: NotesFirstLinkState, limit: int
    ) -> NotesFirstLinkState:
        """Stage a bounded page and its cursor atomically. Revisit deferred edits behind the keyset."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid Notes inventory page size")
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if expected.phase != "local":
                raise ValueError("Notes remote inventory must drain first")
            state = replace(expected, local_hold=None)
            rows = cursor.execute(
                """SELECT id FROM notes WHERE id BETWEEN ? AND ? AND (? IS NULL OR id <> ?)
                   ORDER BY id LIMIT ?""",
                (
                    state.local_after or "",
                    state.local_through,
                    state.local_after,
                    state.local_after,
                    limit + 1,
                ),
            ).fetchall()
            processed = 0

            def stage(local_id: str) -> str | None:
                cursor.execute("SAVEPOINT notes_inventory_row")
                try:
                    self._stage_note(cursor, local_id)
                except _InventoryHold as hold:
                    cursor.execute("ROLLBACK TO notes_inventory_row")
                    return str(hold)
                finally:
                    cursor.execute("RELEASE notes_inventory_row")
                return None

            for (local_id,) in rows[:limit]:
                if hold := stage(local_id):
                    return self._save(
                        cursor,
                        expected,
                        replace(state, local_hold=hold),
                        progressed=bool(processed),
                    )
                state = replace(state, local_after=local_id)
                processed += 1
            if len(rows) > limit:
                return self._save(cursor, expected, state, progressed=True)
            remaining = limit - processed
            deferred = cursor.execute(
                """SELECT DISTINCT local_note_id FROM note_sync_first_link_changes
                   WHERE binding_id=? ORDER BY local_note_id LIMIT ?""",
                (state.binding_id, remaining + 1),
            ).fetchall()
            for (local_id,) in deferred[:remaining]:
                if hold := stage(local_id):
                    return self._save(
                        cursor,
                        expected,
                        replace(state, local_hold=hold),
                        progressed=bool(processed),
                    )
                processed += 1
            if len(deferred) <= remaining:
                state = replace(state, phase="publish")
            return self._save(cursor, expected, state, progressed=bool(processed))

    @staticmethod
    def _pending_phase(cursor: sqlite3.Cursor, binding_id: int) -> str | None:
        if cursor.execute(
            "SELECT 1 FROM note_sync_first_link_changes WHERE binding_id=? LIMIT 1",
            (binding_id,),
        ).fetchone():
            return "local"
        if cursor.execute(
            "SELECT 1 FROM note_sync_publish_intents WHERE binding_id=? LIMIT 1",
            (binding_id,),
        ).fetchone():
            return "publish"
        return None

    @staticmethod
    def _restart_local_or_remote(
        state: NotesFirstLinkState, phase: str, hold: str | None = None
    ) -> NotesFirstLinkState:
        return replace(
            state,
            phase=phase,
            catch_up_frontier=None,
            inventory_offset=0,
            inventory_projected=0,
            inventory_trashed=0,
            local_hold=hold,
        )

    def resume_completed(
        self, expected: NotesFirstLinkState, *, recheck: bool
    ) -> NotesFirstLinkState:
        """Reopen a previous completion for a changed remote observation or pending local work."""
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if expected.phase != "complete":
                raise ValueError("Notes first link was not complete")
            phase = (
                "catch_up"
                if recheck
                else self._pending_phase(cursor, expected.binding_id)
            )
            if phase is None:
                return expected
            return self._save(
                cursor, expected, self._restart_local_or_remote(expected, phase)
            )

    def finish_catch_up(self, expected: NotesFirstLinkState) -> NotesFirstLinkState:
        """Seal the checked remote frontier only if no local work arrived before this commit."""
        with self._transaction() as cursor:
            self._expect(cursor, expected)
            if (
                expected.phase != "catch_up"
                or expected.catch_up_frontier != expected.remote_cursor
                or expected.inventory_offset is not None
            ):
                raise ValueError("Notes catch-up frontier has not been verified")
            phase = self._pending_phase(cursor, expected.binding_id)
            if phase is None:
                # An accepted, never-materialized tombstone has no physical row
                # on either side. Every other head must still own its exact row.
                counts = cursor.execute(
                    """SELECT count(*) FILTER (WHERE h.synced_local_version>0),
                              count(*) FILTER (WHERE h.synced_local_version>0 AND h.deleted),
                              count(*) FILTER (WHERE CASE WHEN h.synced_local_version=0 THEN n.id IS NOT NULL
                                   ELSE n.id IS NULL OR r.local_note_id IS NULL
                                    OR n.version<>h.synced_local_version OR n.deleted<>h.deleted END),
                              coalesce(max(h.server_cursor),0)
                       FROM note_sync_replica_heads h LEFT JOIN notes n ON n.id=h.local_note_id
                       LEFT JOIN note_sync_replica_rows r ON r.local_note_id=h.local_note_id
                       WHERE h.server_profile_id=? AND h.authenticated_principal_id=? AND h.dataset_id=?""",
                    self.writer.replica.scope,
                ).fetchone()
                if (
                    tuple(counts)[:3]
                    == (expected.inventory_projected, expected.inventory_trashed, 0)
                    and counts[3] <= expected.remote_cursor
                ):
                    return self._save(
                        cursor,
                        expected,
                        replace(expected, phase="complete", local_hold=None),
                    )
                phase = "catch_up"
            hold = "notes_inventory_mismatch" if phase == "catch_up" else None
            return self._save(
                cursor, expected, self._restart_local_or_remote(expected, phase, hold)
            )
