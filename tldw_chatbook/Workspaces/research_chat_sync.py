"""Exchange one acknowledged workspace's native conversation graph at a time."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from graphlib import TopologicalSorter
import json
from typing import TYPE_CHECKING
from uuid import uuid4

from tldw_chatbook.Chat.message_metadata import is_delegated_message_json
from tldw_chatbook.Sync_Interop.chat_attachments import MAX_TOTAL_BYTES
from tldw_chatbook.Sync_Interop.chat_capture import (
    _root_fork,
    portable_parent_id,
    sender_role,
)
from tldw_chatbook.Sync_Interop.reading_contract import (
    ReadingBookmarkHold,
    portable_id as checked_uuid,
    read_item,
)
from tldw_chatbook.Sync_Interop.research_chat_contract import (
    MAX_BYTES,
    MAX_MESSAGES,
    encoded,
    fingerprint,
    portable_id,
    timestamp,
    validate_record,
    version,
)

from . import research_chat_details as sidecars
from .research_source_sync import _Dependency, _workspace
from .workspace_sync import WorkspaceSync

if TYPE_CHECKING:
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from .registry_service import LocalWorkspaceRegistryService


_CHOICES = {"independent_edits", "restored_home"}


def _state(chat, uid):
    return chat.execute(
        "SELECT * FROM research_chat_state WHERE uid=?", (uid,)
    ).fetchone()


def _receipt(chat, uid, head):
    return chat.execute(
        "SELECT * FROM research_chat_receipts WHERE uid=? AND head=?", (uid, head)
    ).fetchone()


def _held(chat, uid):
    return chat.execute(
        "SELECT * FROM research_chat_reviews WHERE uid=?", (uid,)
    ).fetchone()


def _item(uid, head, record, details):
    uid, head, record = read_item(
        dict(id=uid, head=head, record=record),
        validate=partial(validate_record, details=details),
    )
    if record is None or portable_id(record["id"]) != uid:
        raise ValueError("Research Chat requires the addressed conversation")
    return uid, head, record


def _hold(chat, uid, head, record, local, reason):
    text = encoded(record).decode() if record is not None else None
    held = _held(chat, uid)
    if held and held["head"] == head and held["record_json"] != text:
        raise ValueError("Research Chat revision changed")
    chat.execute(
        """INSERT INTO research_chat_reviews VALUES(?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET
           head=excluded.head,record_json=excluded.record_json,local_witness=excluded.local_witness,
           reason=excluded.reason""",
        (uid, head, text, fingerprint(local) if local is not None else None, reason),
    )
    return "held"


def _identities(record):
    """Remember graph identities without duplicating the conversation text."""
    return {
        "created": record["created_at"],
        "messages": {
            m["id"]: fingerprint([m["parent_message_id"], m["sender"], m["timestamp"]])
            for m in record["messages"]
        },
    }


def _preserves_history(state, record):
    if not state or not state["head"]:
        return True
    known = json.loads(state["identities_json"])
    if known["created"] != record["created_at"]:
        return False
    return (
        record["deleted"]
        or known["messages"].items() <= _identities(record)["messages"].items()
    )


def _accept(chat, uid, head, record, native, *, mutation=None, expected=None):
    chat.execute(
        "INSERT INTO research_chat_receipts VALUES(?,?,?,?,?) ON CONFLICT(uid,head) DO NOTHING",
        (uid, head, fingerprint(record), mutation, expected),
    )
    chat.execute("DELETE FROM research_chat_pending_files WHERE uid=?", (uid,))
    identities = encoded(_identities(record)).decode()
    if record["deleted"]:
        previous = _state(chat, uid)
        if previous and previous["identities_json"]:
            identities = previous["identities_json"]
    chat.execute(
        """INSERT INTO research_chat_state(uid,conversation_id,workspace_uid,native_workspace,head,identities_json)
           VALUES(?,?,?,?,?,?) ON CONFLICT(uid) DO UPDATE SET head=excluded.head,
           identities_json=excluded.identities_json,pending_id=NULL,pending_json=NULL""",
        (uid, record["id"], record["workspace_id"], native, head, identities),
    )
    chat.execute("DELETE FROM research_chat_reviews WHERE uid=?", (uid,))


def _scope(conn, chat, conversation, workspace, state):
    native = _workspace(conn, workspace)
    if state and (
        state["conversation_id"],
        state["workspace_uid"],
        state["native_workspace"],
    ) != (conversation, workspace, native):
        raise _Dependency("workspace_changed")
    if conn.execute(
        """SELECT 1 FROM workspace_memberships WHERE item_type='conversation' AND item_id=?
           AND workspace_id=? AND transfer_policy='local-only' LIMIT 1""",
        (conversation, native),
    ).fetchone():
        raise _Dependency("local_only")
    if chat.execute(
        """SELECT 1 FROM chat_sync_heads WHERE domain='chat.conversation' AND object_id=?
           UNION ALL SELECT 1 FROM chat_sync_undo_receipts WHERE conversation_id=?
           UNION ALL SELECT 1 FROM chat_sync_intents WHERE domain='chat.conversation'
             AND object_id=? AND request_json IS NOT NULL LIMIT 1""",
        (conversation, conversation, conversation),
    ).fetchone():
        raise _Dependency("conversation_unavailable")
    return native


def _messages(conn, chat, conversation, workspace, details, files):
    # Check scope and consent before opening file slots. Never flatten a private
    # trace, an unfinished turn or an unsupported variant into a text-only reply.
    rows = chat.execute(
        """SELECT m.id,m.conversation_id,m.parent_message_id,m.sender,m.role,m.content,
             CAST(m.timestamp AS TEXT) AS sent,m.deleted,m.metadata_json,
             (m.image_data IS NOT NULL OR m.image_mime_type IS NOT NULL
              OR m.attachment_display_name IS NOT NULL
              OR EXISTS(SELECT 1 FROM message_attachments WHERE message_id=m.id)) AS has_files,
             (m.role='tool' OR m.provider_continuation_json IS NOT NULL
              OR EXISTS(SELECT 1 FROM research_chat_message_details WHERE message_id=m.id)) AS has_details,
             (m.assistant_generation_state IS NOT NULL AND m.assistant_generation_state!='complete'
              OR m.thinking_blocks_json IS NOT NULL
              OR m.variant_of IS NOT NULL OR m.total_variants!=1 OR m.variant_number!=1
              OR NOT m.is_selected_variant OR m.feedback IS NOT NULL
              OR EXISTS(SELECT 1 FROM message_generation_metadata WHERE message_id=m.id)
              OR EXISTS(SELECT 1 FROM rag_message_trace_owners WHERE message_id=m.id AND state='active')
              OR EXISTS(SELECT 1 FROM chat_sync_heads WHERE domain='chat.message' AND object_id=m.id)
              OR EXISTS(SELECT 1 FROM chat_sync_intents WHERE domain='chat.message'
                        AND object_id=m.id AND request_json IS NOT NULL)
             ) AS unsupported
           FROM messages m WHERE m.conversation_id=? LIMIT ?""",
        (conversation, MAX_MESSAGES + 1),
    )
    result = []
    size = 0
    remaining = MAX_TOTAL_BYTES
    with_cursor = chat.connection.cursor()
    try:
        for row in rows:
            if is_delegated_message_json(row["metadata_json"]):
                continue
            if row["unsupported"] or row["role"] != sender_role(row["sender"]):
                raise _Dependency("unsupported_local_record")
            if (row["has_details"] or row["has_files"]) and not details:
                raise _Dependency("unsupported_local_record")
            _root_fork(with_cursor, row)
            content = "" if row["deleted"] else row["content"]
            size += len(content or "")
            if len(result) >= MAX_MESSAGES or size > MAX_BYTES:
                raise _Dependency("unsupported_local_record")
            result.append(
                dict(
                    id=row["id"],
                    parent_message_id=portable_parent_id(with_cursor, row),
                    sender=row["sender"],
                    content=content,
                    timestamp=timestamp(row["sent"]),
                    deleted=bool(row["deleted"]),
                )
            )
            if (
                details
                and not row["deleted"]
                and (row["has_details"] or row["has_files"])
            ):
                remaining = sidecars.capture_details(
                    conn, with_cursor, workspace, row, result[-1], files, remaining
                )
                size += len(
                    encoded(
                        {
                            k: v
                            for k, v in result[-1].items()
                            if k in ("attachments", "tools", "citations")
                        }
                    )
                )
                if (
                    size > MAX_BYTES
                    or row["role"] == "tool"
                    and "tools" not in result[-1]
                ):
                    raise _Dependency("unsupported_local_record")
    finally:
        with_cursor.close()
    return sorted(result, key=lambda m: (m["timestamp"], m["id"]))


def _capture(conn, chat, conversation, native, workspace, *, details, files=None):
    row = chat.execute(
        """SELECT id,workspace_id,scope_type,runtime_backend,discovery_owner,discovery_entity_id,
             root_id,parent_conversation_id,forked_from_message_id,title,state,deleted,
             CAST(created_at AS TEXT) AS created FROM conversations WHERE id=?""",
        (conversation,),
    ).fetchone()
    if not row:
        return None
    if (
        row["workspace_id"] != native
        or row["scope_type"] != "workspace"
        or row["runtime_backend"] != "local"
        or row["discovery_owner"] != "general_chat"
        or row["discovery_entity_id"]
        or row["root_id"] != conversation
        or row["parent_conversation_id"]
        or row["forked_from_message_id"]
        or chat.execute(
            "SELECT 1 FROM canvas_documents WHERE conversation_id=? AND deleted=0 LIMIT 1",
            (conversation,),
        ).fetchone()
    ):
        raise _Dependency("unsupported_local_record")
    deleted = bool(row["deleted"])
    try:
        messages = (
            []
            if deleted
            else _messages(conn, chat, conversation, workspace, details, files)
        )
        return validate_record(
            dict(
                v=version(messages),
                id=conversation,
                workspace_id=workspace,
                title=None if deleted else row["title"],
                state=None if deleted else row["state"] or "in-progress",
                created_at=timestamp(row["created"]),
                deleted=deleted,
                messages=messages,
            ),
            details=details,
        )
    except ValueError:
        raise _Dependency("unsupported_local_record") from None


def _compatible(chat, record, local):
    """A new revision may edit text but cannot relocate or erase an established identity."""
    incoming = {m["id"]: m for m in record["messages"]}
    if chat.execute(
        """SELECT 1 FROM messages WHERE conversation_id<>? AND id IN
           (SELECT value FROM json_each(?)) LIMIT 1""",
        (record["id"], json.dumps(list(incoming))),
    ).fetchone():
        return False
    if local is None:
        return True
    if (
        local["created_at"] != record["created_at"]
        or local["workspace_id"] != record["workspace_id"]
    ):
        return False
    if record["deleted"]:
        return True
    for previous in local["messages"]:
        message = incoming.get(previous["id"])
        if not message or any(
            previous[k] != message[k]
            for k in ("parent_message_id", "sender", "timestamp")
        ):
            return False
    return True


class ResearchChatSync:
    """Bind enrollment, pending requests, native rows and receipts to the same Chat database."""

    def __init__(
        self,
        registry: LocalWorkspaceRegistryService,
        binding: str,
        selection_key: str,
        check: Callable[[], None],
        *,
        workspace_key: str,
        chat_db: CharactersRAGDB | None,
        details_key: str | None = None,
    ) -> None:
        self.workspace = WorkspaceSync(registry, binding, workspace_key, check)
        self.registry, self.db = registry, registry.db
        self.binding, self.selection_key = binding, selection_key
        self.check, self.chat_db = check, chat_db
        self.details_key = details_key

    @property
    def details(self) -> bool:
        return self.details_key is not None

    def _selected(self, conn, chat):
        if (
            self.details
            and not chat.execute(
                "SELECT 1 FROM research_chat_selections WHERE selection_key=?",
                (self.details_key,),
            ).fetchone()
        ):
            return False
        return self.workspace._selected(conn) and bool(
            chat.execute(
                """SELECT 1 FROM research_chat_home JOIN research_chat_selections
               ON selection_key=? WHERE binding=?""",
                (self.selection_key, self.binding),
            ).fetchone()
        )

    def can_bind(self) -> bool:
        if self.chat_db is None or not self.workspace.selected():
            return False
        with self.chat_db.transaction() as chat:
            if (
                self.details
                and not chat.execute(
                    "SELECT 1 FROM research_chat_selections WHERE selection_key=?",
                    (self.selection_key,),
                ).fetchone()
            ):
                return False
            row = chat.execute("SELECT binding FROM research_chat_home").fetchone()
            return row is None or row[0] == self.binding

    def selected(self) -> bool:
        if self.chat_db is None:
            return False
        with self.db.transaction() as conn, self.chat_db.transaction() as chat:
            self.check()
            return self._selected(conn, chat)

    def select(self) -> None:
        if self.chat_db is None or not self.selection_key:
            raise ValueError("Research Chat needs an admitted Chat library")
        with (
            self.workspace._transaction(write=True) as conn,
            self.chat_db.transaction(immediate=True) as chat,
        ):
            chat.execute(
                "INSERT INTO research_chat_home VALUES(1,?) ON CONFLICT DO NOTHING",
                (self.binding,),
            )
            chat.execute(
                "INSERT INTO research_chat_selections VALUES(?) ON CONFLICT DO NOTHING",
                (self.details_key if self.details else self.selection_key,),
            )
            if not self._selected(conn, chat):
                raise ValueError("Research Chat is bound to a different home")
            self.check()

    @contextmanager
    def _owners(self, *, write=False):
        if self.chat_db is None or self.chat_db.get_connection().in_transaction:
            raise ValueError("Research Chat requires a committed Chat owner")
        with (
            self.workspace._transaction(write=write) as conn,
            self.chat_db.transaction(immediate=write) as chat,
        ):
            if not self._selected(conn, chat):
                raise ValueError("Research Chat is not enrolled")
            yield conn, chat
            self.check()

    def require_message(
        self, workspace_id: str, message_id: str, *, conn=None, chat=None
    ) -> str:
        """Resolve a live, acknowledged reference using the caller's registry then Chat locks."""
        try:
            if conn is None and chat is None:
                with self._owners() as (ws, cursor):
                    return self.require_message(
                        workspace_id, message_id, conn=ws, chat=cursor
                    )
            self.check()
            if (
                self.chat_db is None
                or chat.connection is not self.chat_db.get_connection()
                or not self._selected(conn, chat)
            ):
                raise _Dependency("message_unavailable")
            row = chat.execute(
                """SELECT conversation_id FROM messages WHERE id=? AND deleted=0""",
                (message_id,),
            ).fetchone()
            if row:
                uid = portable_id(row[0])
                state = _state(chat, uid)
                if (
                    state
                    and state["head"]
                    and not state["pending_id"]
                    and not _held(chat, uid)
                ):
                    native = _scope(conn, chat, row[0], state["workspace_uid"], state)
                    receipt = _receipt(chat, uid, state["head"])
                    if native == workspace_id and receipt:
                        local = _capture(
                            conn,
                            chat,
                            row[0],
                            native,
                            state["workspace_uid"],
                            details=self.details,
                        )
                        if (
                            local
                            and not local["deleted"]
                            and fingerprint(local) == receipt["payload_hash"]
                        ):
                            return message_id
        except ValueError:
            pass
        raise ReadingBookmarkHold("Research Chat message is unavailable")

    def _map_threads(self):
        after = ""
        while True:
            with self._owners(write=True) as (conn, chat):
                rows = chat.execute(
                    """SELECT id,workspace_id FROM conversations c WHERE id>? AND scope_type='workspace'
                       AND runtime_backend='local' AND discovery_owner='general_chat' AND deleted=0
                       AND NOT EXISTS (SELECT 1 FROM research_chat_state WHERE conversation_id=c.id)
                       ORDER BY id LIMIT 100""",
                    (after,),
                ).fetchall()
                for conversation, native in rows:
                    target = conn.execute(
                        "SELECT uid FROM workspace_sync_ids WHERE native_id=?",
                        (native,),
                    ).fetchone()
                    if not target:
                        continue
                    try:
                        uid = portable_id(conversation)
                    except ValueError:
                        continue
                    chat.execute(
                        """INSERT INTO research_chat_state(uid,conversation_id,workspace_uid,native_workspace)
                                    VALUES(?,?,?,?)""",
                        (uid, conversation, target[0], native),
                    )
            if len(rows) < 100:
                return
            after = rows[-1][0]

    def local_page(self, after: str, limit: int = 100) -> list[str]:
        if (
            not isinstance(after, str)
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Invalid Research Chat page")
        if not after:
            self._map_threads()
        with self._owners() as (_, chat):
            return [
                r[0]
                for r in chat.execute(
                    "SELECT uid FROM research_chat_state WHERE uid>? ORDER BY uid LIMIT ?",
                    (after, limit),
                )
            ]

    def acknowledged_head(self, uid: str) -> str | None:
        with self._owners() as (_, chat):
            state = _state(chat, checked_uuid(uid))
            return state["head"] if state else None

    def outgoing(self, id: str) -> dict | None:
        uid = checked_uuid(id)
        with self._owners(write=True) as (conn, chat):
            state = _state(chat, uid)
            if not state or _held(chat, uid):
                return None
            try:
                native = _scope(
                    conn, chat, state["conversation_id"], state["workspace_uid"], state
                )
                files = {}
                local = _capture(
                    conn,
                    chat,
                    state["conversation_id"],
                    native,
                    state["workspace_uid"],
                    details=self.details,
                    files=files,
                )
                if not local:
                    raise _Dependency("missing_local")
            except _Dependency as exc:
                raise ReadingBookmarkHold(
                    "Research Chat is unavailable", portable_id=uid
                ) from exc
            if not state["pending_id"]:
                if state["head"]:
                    ack = _receipt(chat, uid, state["head"])
                    if not ack:
                        raise ValueError("Missing Research Chat receipt")
                    if ack["payload_hash"] == fingerprint(local):
                        return None
                    if not _preserves_history(state, local):
                        raise ReadingBookmarkHold(
                            "Research Chat message identity changed", portable_id=uid
                        )
                elif local["deleted"]:
                    return None
                chat.execute(
                    "UPDATE research_chat_state SET pending_id=?,pending_json=? WHERE uid=?",
                    (str(uuid4()), encoded(local).decode(), uid),
                )
                sidecars.stage_files(chat, uid, files)
                state = _state(chat, uid)
            try:
                record = validate_record(
                    json.loads(state["pending_json"]), details=self.details
                )
                if record["v"] == 2:
                    sidecars.check_citation_targets(conn, record)
            except ValueError as exc:
                raise ReadingBookmarkHold(
                    "Research Chat dependencies changed", portable_id=uid
                ) from exc
            if (
                portable_id(record["id"]) != uid
                or record["workspace_id"] != state["workspace_uid"]
            ):
                raise ValueError("Research Chat request identity changed")
            return dict(
                id=uid,
                expected_head=state["head"],
                mutation_id=state["pending_id"],
                record=record,
            )

    def outgoing_files(self, request: dict) -> dict[str, tuple[bytes, ...]]:
        """Read only this device's admitted immutable mutation."""
        with self._owners() as (conn, chat):
            state = _state(chat, request["id"])
            if (
                not self.details
                or not state
                or state["head"] != request["expected_head"]
                or state["pending_id"] != request["mutation_id"]
                or state["pending_json"] != encoded(request["record"]).decode()
            ):
                raise ReadingBookmarkHold(
                    "Research Chat upload changed", portable_id=request["id"]
                )
            _scope(conn, chat, state["conversation_id"], state["workspace_uid"], state)
            return sidecars.staged_files(chat, request)

    def rejected(self, request: dict) -> None:
        with self._owners(write=True) as (_, chat):
            chat.execute(
                """UPDATE research_chat_state SET pending_id=NULL,pending_json=NULL
                            WHERE uid=? AND pending_id=? AND head IS ? AND pending_json=?""",
                (
                    checked_uuid(request["id"]),
                    checked_uuid(request["mutation_id"]),
                    request["expected_head"],
                    encoded(
                        validate_record(request["record"], details=self.details)
                    ).decode(),
                ),
            )
            if chat.rowcount:
                chat.execute(
                    "DELETE FROM research_chat_pending_files WHERE uid=?",
                    (request["id"],),
                )

    def acknowledge(self, request: dict, head: str) -> None:
        uid, head, record = _item(request["id"], head, request["record"], self.details)
        mutation, expected = (
            checked_uuid(request["mutation_id"]),
            request["expected_head"],
        )
        with self._owners(write=True) as (_, chat):
            ack = _receipt(chat, uid, head)
            if ack:
                if ack["payload_hash"] != fingerprint(record):
                    raise ValueError("Research Chat acknowledgement changed")
                if (ack["mutation_id"], ack["expected_head"]) == (mutation, expected):
                    return
            state = _state(chat, uid)
            if (
                not state
                or (ack and head != expected)
                or (state["head"], state["pending_id"], state["pending_json"])
                != (expected, mutation, encoded(record).decode())
            ):
                raise ReadingBookmarkHold(
                    "Stale Research Chat acknowledgement", portable_id=uid
                )
            _accept(
                chat,
                uid,
                head,
                record,
                state["native_workspace"],
                mutation=mutation,
                expected=expected,
            )

    def _project(self, conn, native, local):
        key = (native, local["id"])
        if local["deleted"]:
            changed = conn.execute(
                """DELETE FROM workspace_memberships WHERE workspace_id=? AND item_type='conversation'
                   AND item_id=? AND role='workspace-thread'""",
                key,
            ).rowcount
        else:
            changed = conn.execute(
                """INSERT INTO workspace_memberships
                   (membership_id,workspace_id,item_type,item_id,role,transfer_policy,title,created_at)
                   VALUES(?,?,'conversation',?,'workspace-thread','reference',?,?)
                   ON CONFLICT(workspace_id,item_type,item_id,role) DO UPDATE SET title=excluded.title
                   WHERE title<>excluded.title""",
                (
                    self.registry._id_factory(),
                    *key,
                    local["title"] or "Workspace conversation",
                    self.registry._now_factory(),
                ),
            ).rowcount
        if changed:
            self.registry._bump_mutation_generation()

    def _install_messages(self, chat, conversation, messages, local, files):
        previous = {m["id"]: m for m in local["messages"]} if local else {}
        by_id = {m["id"]: m for m in messages}
        parents = {
            k: [m["parent_message_id"]] if m["parent_message_id"] else []
            for k, m in by_id.items()
        }
        existing = {
            r["id"]: r
            for r in chat.execute(
                "SELECT id,content,version,deleted,parent_message_id FROM messages WHERE conversation_id=?",
                (conversation,),
            )
        }
        root = any(m["parent_message_id"] is None for m in existing.values())
        for key in TopologicalSorter(parents).static_order():
            current, message = existing.get(key), by_id[key]
            primary, extra = sidecars.native_data(message, files)
            if current is None:
                data = {
                    k: v
                    for k, v in message.items()
                    if k not in ("attachments", "tools", "citations")
                }
                data.update(conversation_id=conversation, **primary)
                if not message["parent_message_id"]:
                    if root:
                        data["metadata_json"] = '{"root_fork":true}'
                    root = True
                if not message["content"]:
                    data.setdefault("metadata_json", "{}")
                self.chat_db.add_message_with_semantic_sidecars(data, attachments=extra)
                version = 1
            else:
                version = current["version"]
                if current["deleted"]:
                    if message["deleted"]:
                        continue
                    self.chat_db.restore_message_subtree([(key, version)])
                    version += 1
                if not message["deleted"]:
                    updates = {}
                    if current["content"] != message["content"]:
                        updates["content"] = message["content"]
                    prior = previous.get(key, {})
                    replace_files = (
                        current["deleted"]
                        or not prior
                        or prior.get("attachments") != message.get("attachments")
                    )
                    if replace_files:
                        updates.update(primary)
                    if updates:
                        self.chat_db.update_message(
                            key,
                            updates,
                            version,
                            preserve_descendants=True,
                        )
                    if replace_files:
                        self.chat_db.set_message_attachments(key, extra)
            if message["deleted"]:
                self.chat_db.soft_delete_message(key, version)
            elif self.details:
                sidecars.save_details(chat, message)

    def _install(self, conn, chat, uid, head, record, native, local, files):
        conversation = record["id"]
        # Ordinary Chat uses the same database and independently journals global writes.
        projecting = chat.execute(
            "UPDATE chat_sync_binding SET projecting=1 WHERE projecting=0"
        ).rowcount
        if not local:
            self.chat_db.add_conversation(
                dict(
                    id=conversation,
                    title=record["title"],
                    state=record["state"],
                    scope_type="workspace",
                    workspace_id=native,
                )
            )
            chat.execute(
                "UPDATE conversations SET created_at=? WHERE id=?",
                (record["created_at"], conversation),
            )
        if record["deleted"]:
            version = chat.execute(
                "SELECT version FROM conversations WHERE id=?", (conversation,)
            ).fetchone()[0]
            self.chat_db.soft_delete_conversation(conversation, version)
        else:
            if local and (
                local["deleted"]
                or local["title"] != record["title"]
                or local["state"] != record["state"]
            ):
                chat.execute(
                    """UPDATE conversations SET title=?,state=?,deleted=0,version=version+1,last_modified=? WHERE id=?""",
                    (
                        record["title"],
                        record["state"],
                        self.chat_db._get_current_utc_timestamp_iso(),
                        conversation,
                    ),
                )
            self._install_messages(
                chat, conversation, record["messages"], local, files or {}
            )
        if projecting:
            chat.execute("UPDATE chat_sync_binding SET projecting=0")
        if (
            _capture(
                conn,
                chat,
                conversation,
                native,
                record["workspace_id"],
                details=self.details,
            )
            != record
        ):
            raise ReadingBookmarkHold(
                "Research Chat projection changed", portable_id=uid
            )
        _accept(chat, uid, head, record, native)
        self._project(conn, native, record)
        return "applied"

    def apply(
        self,
        id: str,
        head: str,
        record: dict,
        *,
        lineage: tuple[str | None, bool] | None = None,
        files: dict[str, tuple[bytes, ...]] | None = None,
    ) -> str:
        """Apply a proven successor and its receipt atomically, or retain both histories for review."""
        uid, head, record = _item(id, head, record, self.details)
        with self._owners(write=True) as (conn, chat):
            state = _state(chat, uid)
            prior = state["head"] if state else None
            if lineage and lineage[0] != prior:
                raise ReadingBookmarkHold(
                    "Research Chat history changed", portable_id=uid
                )
            ack, held = _receipt(chat, uid, head), _held(chat, uid)
            if (ack and ack["payload_hash"] != fingerprint(record)) or (
                held
                and held["head"] == head
                and held["record_json"] != encoded(record).decode()
            ):
                raise ValueError("Research Chat revision changed")
            if any(
                sender_role(m["sender"]) == "tool"
                and "tools" not in m
                and not m["deleted"]
                for m in record["messages"]
            ):
                return _hold(chat, uid, head, record, None, "unsupported_home_record")
            try:
                native = _scope(conn, chat, record["id"], record["workspace_id"], state)
                if self.details:
                    sidecars.check_targets(conn, chat, record)
                local = _capture(
                    conn,
                    chat,
                    record["id"],
                    native,
                    record["workspace_id"],
                    details=self.details,
                )
            except _Dependency as exc:
                return _hold(chat, uid, head, record, None, str(exc))
            if state and not local:
                return _hold(chat, uid, head, record, None, "missing_local")
            if prior == head:
                if not ack:
                    raise ValueError("Missing Research Chat receipt")
                chat.execute("DELETE FROM research_chat_reviews WHERE uid=?", (uid,))
                self._project(conn, native, local)
                return "unchanged"
            if prior is None and local:
                return _hold(chat, uid, head, record, local, "identity_collision")
            if not _preserves_history(state, record) or not _compatible(
                chat, record, local
            ):
                return _hold(chat, uid, head, record, local, "identity_collision")
            if prior:
                if not lineage or not lineage[1] or ack:
                    return _hold(chat, uid, head, record, local, "restored_home")
                previous = _receipt(chat, uid, prior)
                if not previous:
                    raise ValueError("Missing Research Chat receipt")
                if (
                    state["pending_id"]
                    or fingerprint(local) != previous["payload_hash"]
                ):
                    return _hold(chat, uid, head, record, local, "independent_edits")
            return self._install(conn, chat, uid, head, record, native, local, files)

    def review_missing(self, observed: set[str]) -> set[str]:
        with self._owners(write=True) as (_, chat):
            known = {
                r[0]
                for r in chat.execute(
                    """SELECT uid FROM research_chat_state WHERE head IS NOT NULL
                   UNION SELECT uid FROM research_chat_reviews"""
                )
            }
            missing = known - observed
            for uid in missing:
                _hold(chat, uid, None, None, None, "missing_from_home")
            return missing

    def _witness(self, held):
        return fingerprint([self.binding, self.selection_key, *tuple(held)])

    def _review_target(self, conn, chat, held, record):
        if not record:
            return None, None
        state = _state(chat, held["uid"])
        try:
            native = _scope(conn, chat, record["id"], record["workspace_id"], state)
            if self.details:
                sidecars.check_targets(conn, chat, record)
            local = _capture(
                conn,
                chat,
                record["id"],
                native,
                record["workspace_id"],
                details=self.details,
            )
        except _Dependency:
            return None, None
        if (
            not local
            or not state
            or state["pending_id"]
            or held["reason"] not in _CHOICES
            or fingerprint(local) != held["local_witness"]
            or not _compatible(chat, record, local)
        ):
            return None, local
        return native, local

    def reviews(self) -> list[dict]:
        with self._owners() as (conn, chat):
            result = []
            for held in chat.execute(
                "SELECT * FROM research_chat_reviews ORDER BY uid"
            ).fetchall():
                record = (
                    json.loads(held["record_json"]) if held["record_json"] else None
                )
                if record and record["v"] == 2 and not self.details:
                    continue
                native, local = self._review_target(conn, chat, held, record)
                result.append(
                    dict(
                        id=held["uid"],
                        head=held["head"],
                        record=record,
                        local=local,
                        reason=held["reason"],
                        witness=self._witness(held),
                        actionable=native is not None,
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
        files: dict[str, tuple[bytes, ...]] | None = None,
    ) -> str:
        uid = checked_uuid(id)
        if choice not in ("home", "local"):
            raise ValueError("Unknown Research Chat choice")
        with self._owners(write=True) as (conn, chat):
            held = _held(chat, uid)
            if (
                not held
                or not head
                or held["head"] != head
                or self._witness(held) != witness
            ):
                return "held"
            record = validate_record(
                json.loads(held["record_json"]), details=self.details
            )
            native, local = self._review_target(conn, chat, held, record)
            if not native:
                return "held"
            if choice == "home":
                return self._install(
                    conn, chat, uid, head, record, native, local, files
                )
            _accept(chat, uid, head, record, native)
            return "applied"
