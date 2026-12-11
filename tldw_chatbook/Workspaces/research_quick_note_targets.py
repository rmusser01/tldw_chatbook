"""Translate a Research membership only through the live, admitted native owners."""

from __future__ import annotations

from dataclasses import dataclass
import json

from tldw_chatbook.Notes.notes_first_link_store import first_link_purged
from tldw_chatbook.Notes.notes_purge_store import wire_fence
from tldw_chatbook.Research_Workspace.quick_notes import (
    ResearchNoteSaveRequest,
    encode_note_keywords,
    split_note_keywords,
)
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Sync_Interop.research_quick_note_contract import (
    MAX_NOTES,
    validate_record,
)
from tldw_chatbook.Utils.sync_record_digest import fingerprint

from . import research_source_sync as sources


@dataclass
class Destination:
    local_id: str
    title: str
    before: list[str]
    desired: list[str]
    other_memberships: list[str]


def _encoded(tags, messages, source_ids):
    request = ResearchNoteSaveRequest(
        title="",
        content="",
        tags=tuple(tags),
        message_ids=tuple(messages),
        source_ids=tuple(source_ids),
    )
    return sorted(encode_note_keywords(request))


class QuickNoteProjection:
    def __init__(self, owner, conn, notes, media, uid):
        self.owner = owner
        self.conn = conn
        self.notes = notes
        self.media = media
        self.uid = uid
        self.workspace = sources._workspace(conn, uid)
        if conn.execute(
            "SELECT 1 FROM research_quick_note_receipts WHERE workspace_id=? LIMIT 1",
            (self.workspace,),
        ).fetchone():
            raise sources._Dependency("quick_note_operation_pending")
        self._source_members = None

    def _sources(self):
        if self._source_members is None:
            if self.media is None:
                raise sources._Dependency("source_unavailable")
            state = sources._state(self.conn, self.uid)
            if (
                not state
                or not state["head"]
                or state["pending_id"]
                or sources._review(self.conn, self.uid)
            ):
                raise sources._Dependency("source_unavailable")
            if self.conn.execute(
                """SELECT 1 FROM research_workspace_sources m LEFT JOIN research_sync_associations a
                   USING(membership_id) WHERE m.workspace_id=? AND a.uid IS NULL LIMIT 1""",
                (self.workspace,),
            ).fetchone():
                raise sources._Dependency("source_unavailable")
            graph, members = sources._capture(
                self.conn, self.media, self.uid, self.workspace
            )
            receipt = sources._receipt(self.conn, self.uid, state["head"])
            if not receipt or receipt["payload_hash"] != fingerprint(graph):
                raise sources._Dependency("source_unavailable")
            self._source_members = members
        return self._source_members

    def _source_ids(self, ids, *, from_home):
        if not ids:
            return []
        members = self._sources()
        lookup = (
            members if from_home else {native: uid for uid, native in members.items()}
        )
        if set(ids) - lookup.keys():
            raise sources._Dependency("source_unavailable")
        return sorted(lookup[key] for key in ids)

    def _messages(self, ids):
        if not ids:
            return []
        chat = self.owner.chat_owner
        if (
            chat is None
            or chat.registry is not self.owner.registry
            or chat.binding != self.owner.binding
            or chat.chat_db is not self.owner.notes_db
        ):
            raise sources._Dependency("message_unavailable")
        try:
            # Chat and Notes share the same owner. Verify in the open transaction.
            for message in ids:
                chat.require_message(
                    self.workspace, message, conn=self.conn, chat=self.notes
                )
        except ReadingBookmarkHold:
            raise sources._Dependency("message_unavailable") from None
        return sorted(ids)

    def _note(self, key, *, from_home):
        field = "h.object_id" if from_home else "n.id"
        row = self.notes.execute(
            f"""SELECT h.object_id,n.id,n.title FROM note_sync_replica_heads h
                JOIN notes n ON n.id=h.local_note_id JOIN note_sync_replica_rows w ON w.local_note_id=n.id
                JOIN note_sync_replica_receipts r USING(server_profile_id,authenticated_principal_id,dataset_id,
                                                         object_id,object_revision,server_cursor)
                WHERE h.server_profile_id=? AND h.authenticated_principal_id=? AND h.dataset_id=? AND {field}=?
                  AND h.deleted=0 AND n.deleted=0 AND h.synced_local_version=n.version""",  # nosec B608
            (*self.owner.notes_scope, key),
        ).fetchone()
        if (
            not row
            or wire_fence(self.notes, self.owner.notes_scope, row[0])
            or first_link_purged(self.notes, self.owner.notes_scope, row[1])
            or self.conn.execute(
                "SELECT 1 FROM research_quick_note_receipts WHERE canonical_note_id=? LIMIT 1",
                (row[1],),
            ).fetchone()
        ):
            raise sources._Dependency("note_unavailable")
        return row

    def _keywords(self, local_id):
        return sorted(
            r[0]
            for r in self.notes.execute(
                """SELECT k.keyword FROM note_keywords l JOIN keywords k ON l.keyword_id=k.id
               WHERE l.note_id=? AND k.deleted=0 LIMIT 171""",
                (local_id,),
            )
        )

    def retire_confirmed_purges(self, state):
        """Forget a relationship only when this Notes home permanently retired its original identity."""
        members = self.conn.execute(
            """SELECT item_id FROM workspace_memberships WHERE workspace_id=? AND item_type='note'
               AND role='note' AND transfer_policy<>'local-only' LIMIT ?""",
            (self.workspace, MAX_NOTES + 1),
        ).fetchall()
        if len(members) > MAX_NOTES:
            raise sources._Dependency("unsupported_local_record")
        terminal = self.notes.execute(
            """SELECT p.local_note_id FROM note_sync_purge_items p JOIN note_sync_purge_scopes s USING(scope_id)
               WHERE s.server_profile_id=? AND s.authenticated_principal_id=? AND s.dataset_id=?
                 AND p.local_note_id IN (SELECT value FROM json_each(?))
                 AND NOT EXISTS (SELECT 1 FROM notes n WHERE n.id=p.local_note_id)""",
            (*self.owner.notes_scope, json.dumps([r[0] for r in members])),
        ).fetchall()
        if terminal:
            self.conn.execute(
                """DELETE FROM workspace_memberships WHERE workspace_id=? AND item_type='note' AND role='note'
                   AND transfer_policy<>'local-only' AND item_id IN (SELECT value FROM json_each(?))""",
                (self.workspace, json.dumps([r[0] for r in terminal])),
            )
            self.owner.registry._bump_mutation_generation()
        if state and state["pending_id"]:
            staged = validate_record(json.loads(state["pending_json"]))
            if any(
                wire_fence(self.notes, self.owner.notes_scope, e["note_id"]) == "purged"
                for e in staged["notes"]
            ):
                self.conn.execute(
                    "UPDATE quick_note_sync_state SET pending_json=NULL,pending_id=NULL WHERE uid=?",
                    (self.uid,),
                )
                return True
        return False

    def capture(self):
        members = {}
        rows = self.conn.execute(
            """SELECT membership_id,item_id,transfer_policy FROM workspace_memberships
               WHERE workspace_id=? AND item_type='note' AND role='note' ORDER BY item_id LIMIT ?""",
            (self.workspace, MAX_NOTES + 1),
        ).fetchall()
        if len(rows) > MAX_NOTES or any(r[2] == "local-only" for r in rows):
            raise sources._Dependency("unsupported_local_record")
        entries = []
        for member, local_id, _ in rows:
            wire_id = self._note(local_id, from_home=False)[0]
            raw = self._keywords(local_id)
            tags, messages, source_ids = split_note_keywords(raw)
            try:
                if raw != _encoded(tags, messages, source_ids):
                    raise ValueError("Unrepresentable native metadata")
            except ValueError:
                raise sources._Dependency("unsupported_local_record") from None
            members[wire_id] = member
            entries.append(
                dict(
                    note_id=wire_id,
                    tags=sorted(tags),
                    messages=self._messages(messages),
                    sources=self._source_ids(source_ids, from_home=False),
                )
            )
        try:
            record = validate_record(
                {"v": 1, "notes": sorted(entries, key=lambda e: e["note_id"])}
            )
        except ValueError:
            raise sources._Dependency("unsupported_local_record") from None
        return record, members

    def destinations(self, record):
        targets = {}
        for entry in record["notes"]:
            wire_id = entry["note_id"]
            _, local_id, title = self._note(wire_id, from_home=True)
            desired = _encoded(
                entry["tags"],
                self._messages(entry["messages"]),
                self._source_ids(entry["sources"], from_home=True),
            )
            # COLLATE NOCASE vocabulary cannot faithfully project a differently cased existing keyword.
            active = dict(
                self.notes.execute(
                    "SELECT keyword,deleted FROM keywords WHERE keyword IN (SELECT value FROM json_each(?))",
                    (json.dumps(desired),),
                )
            )
            if len({key.lower() for key in desired}) != len(desired) or any(
                k not in desired or deleted for k, deleted in active.items()
            ):
                raise sources._Dependency("keyword_unavailable")
            others = [
                r[0]
                for r in self.conn.execute(
                    """SELECT membership_id FROM workspace_memberships WHERE item_type='note' AND role='note'
                   AND item_id=? AND workspace_id<>? ORDER BY membership_id""",
                    (local_id, self.workspace),
                )
            ]
            targets[wire_id] = Destination(
                local_id, title, self._keywords(local_id), desired, others
            )
        return targets

    def protect_other_memberships(self, members, targets):
        """Global tags may move only with a clean baseline in every affected workspace."""
        checked = set()
        for wire_id, item in targets.items():
            if item.before == item.desired:
                continue
            if wire_id not in members and (item.before or item.other_memberships):
                raise sources._Dependency("shared_note_metadata")
            if not item.other_memberships:
                continue
            # Local source IDs belong to just one workspace. Never project a
            # provenance edit into a canonical keyword set shared with a sibling.
            if (
                split_note_keywords(item.before)[1:]
                != split_note_keywords(item.desired)[1:]
            ):
                raise sources._Dependency("shared_note_metadata")
            for member in item.other_memberships:
                row = self.conn.execute(
                    """SELECT w.uid,r.payload_hash FROM workspace_memberships m
                       JOIN workspace_sync_ids w ON w.native_id=m.workspace_id
                       JOIN quick_note_sync_state s ON s.uid=w.uid
                       JOIN quick_note_sync_receipts r ON r.uid=s.uid AND r.head=s.head
                       WHERE m.membership_id=? AND s.pending_id IS NULL
                         AND NOT EXISTS (SELECT 1 FROM quick_note_sync_reviews h WHERE h.uid=w.uid)
                         AND NOT EXISTS (SELECT 1 FROM quick_note_sync_installs i WHERE i.uid=w.uid)""",
                    (member,),
                ).fetchone()
                if not row:
                    raise sources._Dependency("shared_note_metadata")
                sibling, baseline = row
                if sibling in checked:
                    continue
                peer = QuickNoteProjection(
                    self.owner, self.conn, self.notes, self.media, sibling
                )
                peer_graph, _ = peer.capture()
                if fingerprint(peer_graph) != baseline:
                    raise sources._Dependency("shared_note_metadata")
                checked.add(sibling)

    def install_keywords(self, targets):
        db = self.owner.notes_db
        for target in targets.values():
            if target.before == target.desired:
                continue
            old = dict(
                self.notes.execute(
                    """SELECT k.keyword,k.id FROM note_keywords l JOIN keywords k ON k.id=l.keyword_id
                   WHERE l.note_id=? AND k.deleted=0""",
                    (target.local_id,),
                )
            )
            for key in old.keys() - set(target.desired):
                db.unlink_note_from_keyword(
                    target.local_id, old[key], cursor=self.notes
                )
            for key in set(target.desired) - old.keys():
                row = self.notes.execute(
                    "SELECT id FROM keywords WHERE keyword=?", (key,)
                ).fetchone()
                key_id = row[0] if row else db.add_keyword(key, cursor=self.notes)
                db.link_note_to_keyword(target.local_id, key_id, cursor=self.notes)
            if self._keywords(target.local_id) != target.desired:
                raise ValueError("Quick Note metadata changed during its projection")
            # A native editor loaded before the keyword update must encounter its normal
            # optimistic conflict. The accepted canonical title/body revision still describes
            # exactly this row, so advance its local witness in the same Notes transaction.
            self.notes.execute(
                "UPDATE notes SET version=version+1,last_modified=? WHERE id=?",
                (self.owner.registry._now_factory(), target.local_id),
            )
            self.notes.execute(
                """UPDATE note_sync_replica_heads SET synced_local_version=synced_local_version+1
                   WHERE server_profile_id=? AND authenticated_principal_id=? AND dataset_id=? AND local_note_id=?""",
                (*self.owner.notes_scope, target.local_id),
            )

    def install_memberships(self, members, targets):
        for wire_id in members.keys() - targets.keys():
            self.conn.execute(
                "DELETE FROM workspace_memberships WHERE membership_id=? AND workspace_id=?",
                (members[wire_id], self.workspace),
            )
        for wire_id in targets.keys() - members.keys():
            target = targets[wire_id]
            self.conn.execute(
                """INSERT INTO workspace_memberships(membership_id,workspace_id,item_type,item_id,role,
                   transfer_policy,title,created_at) VALUES(?,?,'note',?,'note','reference',?,?)""",
                (
                    self.owner.registry._id_factory(),
                    self.workspace,
                    target.local_id,
                    target.title,
                    self.owner.registry._now_factory(),
                ),
            )
