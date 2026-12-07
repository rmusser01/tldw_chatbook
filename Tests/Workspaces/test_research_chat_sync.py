"""Workspace Chat exchanges native threads independently from global Chat."""

from contextlib import contextmanager
import sqlite3
from unittest.mock import patch
from uuid import uuid4

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService


@contextmanager
def device(path, workspace, *, enroll=True):
    from tldw_chatbook.Workspaces.research_chat_sync import ResearchChatSync

    wsdb = WorkspaceDB(path / "workspaces.sqlite")
    chat = CharactersRAGDB(path / "chat.sqlite", "local")
    registry = LocalWorkspaceRegistryService(wsdb)
    sync = ResearchChatSync(
        registry,
        "home",
        "chat-install",
        lambda: None,
        workspace_key="workspaces",
        chat_db=chat,
    )
    try:
        if enroll:
            sync.workspace.select()
            sync.workspace.apply(
                workspace,
                "workspace-head",
                dict(v=1, name="Research", description="", archived=False),
            )
            sync.select()
        yield sync, registry.list_workspaces()[0].workspace_id
    finally:
        wsdb.close()
        chat.close_connection()


def graph(workspace):
    return dict(
        v=1,
        id="thread",
        workspace_id=workspace,
        title="Research",
        state="in-progress",
        created_at="2026-12-11T19:45:01.000000+00:00",
        deleted=False,
        messages=[
            dict(
                id="first",
                parent_message_id=None,
                sender="user",
                content="First",
                timestamp="2026-12-11T19:45:02.000000+00:00",
                deleted=False,
            ),
            dict(
                id="second",
                parent_message_id="first",
                sender="assistant",
                content="Reply",
                timestamp="2026-12-11T19:45:03.000000+00:00",
                deleted=False,
            ),
        ],
    )


def test_migrate_existing_library_without_enrolling(tmp_path):
    with patch.object(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 98):
        chat = CharactersRAGDB(tmp_path / "chat.sqlite", "local")
        try:
            chat.add_conversation(dict(id="prior", title="Existing"))
        finally:
            chat.close_connection()
    chat = CharactersRAGDB(tmp_path / "chat.sqlite", "local")
    try:
        assert (
            chat._get_db_version(chat.get_connection())
            == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        )
        assert chat.get_conversation_by_id("prior")["title"] == "Existing"
        assert (
            not chat.get_connection()
            .execute("SELECT * FROM research_chat_home")
            .fetchall()
        )
    finally:
        chat.close_connection()


def test_apply_is_atomic_replays_and_repairs_membership(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        conn = sync.chat_db.get_connection()
        conn.execute("""CREATE TRIGGER interrupt BEFORE INSERT ON research_chat_receipts
                     BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            sync.apply(uid, "h1", graph(workspace))
        assert not sync.chat_db.get_conversation_by_id("thread")
        conn.execute("DROP TRIGGER interrupt")
        assert sync.apply(uid, "h1", graph(workspace)) == "applied"
        assert sync.require_message(native, "second") == "second"
        assert sync.chat_db.get_conversation_by_id("thread")["workspace_id"] == native
        assert sync.outgoing(uid) is None
        assert [
            m.item_id for m in sync.registry.list_workspace_conversations(native)
        ] == ["thread"]
        with sync.db.transaction() as ws:
            ws.execute("DELETE FROM workspace_memberships")
        assert sync.apply(uid, "h1", graph(workspace)) == "unchanged"
        assert sync.registry.list_workspace_conversations(native)[0].item_id == "thread"
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message("wrong", "second")
        edit = graph(workspace)
        edit["messages"][1].update(deleted=True, content="")
        assert sync.apply(uid, "h2", edit, lineage=("h1", True)) == "applied"
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "second")
        assert sync.outgoing(uid) is None


def test_capture_restart_later_edits_and_stale_review(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        db.add_conversation(dict(id="global", title="Global"))
        db.add_conversation(
            dict(
                id="thread", title="Scoped", scope_type="workspace", workspace_id=native
            )
        )
        db.add_message(
            dict(id="first", conversation_id="thread", sender="user", content="Hello")
        )
        assert sync.local_page("") == [uid]
        outgoing = sync.outgoing(uid)
        assert outgoing["record"]["workspace_id"] == workspace
        assert outgoing["record"]["messages"][0]["content"] == "Hello"
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "first")
        db.update_conversation("thread", {"title": "After"}, 1)
    with device(tmp_path, workspace, enroll=False) as (sync, native):
        assert sync.outgoing(uid) == outgoing
        sync.acknowledge(outgoing, "first")
        sync.acknowledge(outgoing, "first")
        current = sync.outgoing(uid)
        assert current["record"]["title"] == "After"
        sync.rejected(current)
        changed = dict(outgoing["record"], title="Home")
        assert sync.apply(uid, "second", changed, lineage=("first", True)) == "held"
        (review,) = sync.reviews()
        assert review["actionable"]
        sync.chat_db.update_conversation("thread", {"title": "Newest"}, 2)
        assert sync.resolve(uid, "second", review["witness"], "home") == "held"
        assert sync.apply(uid, "second", changed, lineage=("first", True)) == "held"
        assert (
            sync.resolve(uid, "second", sync.reviews()[0]["witness"], "home")
            == "applied"
        )
        assert sync.chat_db.get_conversation_by_id("thread")["title"] == "Home"
        assert sync.require_message(native, "first") == "first"


@pytest.mark.parametrize("fault", ["move", "reparent", "rename", "omit", "time"])
def test_history_identity_and_scope_are_immutable(tmp_path, fault):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        assert sync.apply(uid, "h1", graph(workspace)) == "applied"
        bad = graph(workspace)
        if fault == "move":
            bad["workspace_id"] = str(uuid4())
        elif fault == "rename":
            bad["messages"][1]["sender"] = "user"
        elif fault == "omit":
            bad["messages"].pop()
        elif fault == "time":
            bad["messages"][1]["timestamp"] = "2026-12-11T19:46:01.000000+00:00"
        else:
            bad["messages"][1]["parent_message_id"] = None
        assert sync.apply(uid, "h2", bad, lineage=("h1", True)) == "held"
        assert sync.acknowledged_head(uid) == "h1"
        assert not sync.reviews()[0]["actionable"]
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "first")


def test_undo_delays_publication_and_incoming_envelope(tmp_path):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_delete_receipts import (
        record_delete_receipt,
        settle_delete_receipt,
    )
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        assert sync.apply(uid, "h1", graph(workspace)) == "applied"
        with db.transaction(immediate=True):
            db.soft_delete_message("second", 1)
            record_delete_receipt(
                db,
                "undo",
                "thread",
                "second",
                None,
                [{"message_id": "second", "version": 2}],
            )
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "first")
        settle_delete_receipt(SimpleNamespace(db=db), "undo", "done")
        request = sync.outgoing(uid)
        message = request["record"]["messages"][1]
        assert message["deleted"] and message["content"] == ""
        sync.acknowledge(request, "h2")
        assert sync.require_message(native, "first") == "first"
        db.soft_delete_conversation("thread", 1)
        deleted = sync.outgoing(uid)["record"]
        assert (
            deleted["deleted"] and deleted["title"] is None and not deleted["messages"]
        )


def test_initial_identity_collision_and_private_sidecars_stay_local(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        db.add_conversation(dict(id="global", title="Private"))
        db.add_message(
            dict(
                id="second", conversation_id="global", sender="user", content="Private"
            )
        )
        assert sync.apply(uid, "h1", graph(workspace)) == "held"
        assert db.get_conversation_by_id("thread") is None
        assert sync.reviews()[0]["reason"] == "identity_collision"
        db.add_conversation(
            dict(
                id="other",
                title="Research",
                scope_type="workspace",
                workspace_id=native,
            )
        )
        db.add_message(
            dict(
                id="image",
                conversation_id="other",
                sender="user",
                content="Caption",
                image_data=b"sample",
                image_mime_type="image/png",
            )
        )
        assert sync.local_page("") == [portable_id("other")]
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(portable_id("other"))


def test_receive_edits_appends_and_redacted_tombstones_without_losing_descendants(
    tmp_path,
):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        assert sync.apply(uid, "first", graph(workspace)) == "applied"
        update = graph(workspace)
        update["messages"][0]["content"] = "Edited question"
        update["messages"].append(
            dict(
                update["messages"][1],
                id="third",
                sender="user",
                content="More",
                parent_message_id="second",
            )
        )
        assert sync.apply(uid, "second", update, lineage=("first", True)) == "applied"
        assert sync.require_message(native, "third") == "third"
        assert sync.outgoing(uid) is None
        deleted = dict(update, title=None, state=None, deleted=True, messages=[])
        assert (
            sync.apply(uid, "deleted", deleted, lineage=("second", True)) == "applied"
        )
        assert not sync.registry.list_workspace_conversations(native)
        assert sync.outgoing(uid) is None
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "first")


def test_outgoing_holds_retimed_established_message(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        assert sync.apply(uid, "first", graph(workspace)) == "applied"
        with sync.chat_db.transaction() as cursor:
            cursor.execute(
                "UPDATE messages SET timestamp='2026-12-11T19:45:04.000000+00:00' WHERE id='second'"
            )
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)


def test_console_thread_and_incoming_chat_preserve_global_enrollment(tmp_path):
    from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
    from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
    from tldw_chatbook.Sync_Interop.chat_replica import ChatReplicaOwner
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace = str(uuid4())
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        global_owner = ChatReplicaOwner(
            db,
            server_profile_id="home",
            authenticated_principal_id="alice",
            dataset_id="dataset",
            device_id="device",
        )
        global_owner.bind()
        store = ConsoleChatStore(
            persistence=ChatPersistenceService(db, workspace_registry=sync.registry)
        )
        session = store.create_session(title="Origin", workspace_id=native)
        user = store.append_message(
            session.id, role=ConsoleMessageRole.USER, content="Ask", persist=True
        )
        answer = store.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Answer",
            persist=True,
        )
        expected = portable_id(session.persisted_conversation_id)
        assert sync.local_page("") == [expected]
        local = sync.outgoing(expected)
        assert [m["id"] for m in local["record"]["messages"]] == [
            user.persisted_message_id,
            answer.persisted_message_id,
        ]
        assert sync.apply(portable_id("thread"), "head", graph(workspace)) == "applied"
        db.add_conversation(dict(id="private", title="Global"))
        with db.transaction() as cursor:
            intents = cursor.execute(
                "SELECT object_id FROM chat_sync_intents"
            ).fetchall()
            assert [r[0] for r in intents] == ["private"]


def test_first_link_collision_and_foreign_library_hold(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id
    from tldw_chatbook.Workspaces.research_chat_sync import ResearchChatSync

    workspace = str(uuid4())
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        db.add_conversation(
            dict(id="thread", title="Mine", scope_type="workspace", workspace_id=native)
        )
        assert sync.apply(portable_id("thread"), "head", graph(workspace)) == "held"
        assert db.get_conversation_by_id("thread")["title"] == "Mine"
        assert not sync.reviews()[0]["actionable"]
        other = ResearchChatSync(
            sync.registry,
            "home",
            "other-device",
            lambda: None,
            workspace_key="workspaces",
            chat_db=db,
        )
        assert not other.selected()
        with pytest.raises(ValueError):
            other.local_page("")
        foreign = ResearchChatSync(
            sync.registry,
            "foreign",
            "chat-install",
            lambda: None,
            workspace_key="workspaces",
            chat_db=db,
        )
        assert not foreign.can_bind()
        with pytest.raises(ValueError):
            foreign.select()


def test_incoming_tool_turn_holds_graph_without_partial_install(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        thread = graph(workspace)
        thread["messages"][1]["sender"] = "tool"
        assert sync.apply(uid, "unsupported", thread) == "held"
        assert not sync.registry.list_workspace_conversations(native)
        assert sync.chat_db.get_conversation_by_id("thread") is None
        assert sync.acknowledged_head(uid) is None


def test_first_link_tombstone_with_later_restore(tmp_path):
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        thread = graph(workspace)
        thread["messages"][1].update(content="", deleted=True)
        assert sync.apply(uid, "deleted", thread) == "applied"
        assert sync.outgoing(uid) is None
        with pytest.raises(ReadingBookmarkHold):
            sync.require_message(native, "second")
        assert (
            sync.apply(uid, "restored", graph(workspace), lineage=("deleted", True))
            == "applied"
        )
        assert sync.require_message(native, "second") == "second"
        assert sync.chat_db.get_message_by_id("second")["content"] == "Reply"


def test_a_request_sent_to_an_agent_is_left_out_of_the_thread(tmp_path):
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id

    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        db.add_conversation(
            dict(
                id="thread", title="Scoped", scope_type="workspace", workspace_id=native
            )
        )
        row = dict(conversation_id="thread", sender="user")
        db.add_message(dict(row, id="first", content="Hello"))
        db.add_message(
            dict(
                row, id="asked", content="SECRET", parent_message_id="first",
                metadata_json=MessageMetadata(
                    origin="queued_delegation", delegated_run_id="run-1"
                ).to_json(),
            )
        )
        db.add_message(dict(row, id="later", content="More", parent_message_id="asked"))
        assert sync.local_page("") == [uid]
        messages = sync.outgoing(uid)["record"]["messages"]
        assert {m["id"]: m["parent_message_id"] for m in messages} == {
            "first": None, "later": "first"
        }


def test_an_agent_request_does_not_hide_that_a_thread_is_too_long(
    tmp_path, monkeypatch
):
    """The full thread is refused, never sent with its last messages missing."""
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.Sync_Interop.research_chat_contract import portable_id
    from tldw_chatbook.Workspaces import research_chat_sync

    monkeypatch.setattr(research_chat_sync, "MAX_MESSAGES", 3)
    workspace, uid = str(uuid4()), portable_id("thread")
    with device(tmp_path, workspace) as (sync, native):
        db = sync.chat_db
        db.add_conversation(
            dict(
                id="thread", title="Scoped", scope_type="workspace", workspace_id=native
            )
        )
        row = dict(conversation_id="thread", sender="user")
        asked = MessageMetadata(
            origin="queued_delegation", delegated_run_id="run-1"
        ).to_json()
        parent = None
        for key in ("first", "asked", "m2", "m3"):
            db.add_message(
                dict(
                    row, id=key, content=key, parent_message_id=parent,
                    metadata_json=asked if key == "asked" else None,
                )
            )
            parent = key
        sync.local_page("")
        assert len(sync.outgoing(uid)["record"]["messages"]) == 3
        db.add_message(dict(row, id="m4", content="m4", parent_message_id="m3"))
        sync.local_page("")
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
