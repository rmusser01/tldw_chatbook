"""Timed personal Chat transfers against an authenticated, disposable tldw_server."""

from uuid import uuid4

import pytest

from Tests.Sync_Interop import test_owned_workspaces_live as pair
from Tests.Sync_Interop.test_automatic_database_notes_live import TimedChatbook
from Tests.Sync_Interop.test_settings_binary_companion import settings
from Tests.Sync_Interop.test_settings_chat_companion import _open
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_delete_receipts import settle_delete_receipt
from tldw_chatbook.Chat.console_message_delete import (
    delete_subtree_off_loop,
    restore_subtree_off_loop,
)

pytestmark = pair.pytestmark
reading_home = pair.reading_home
CHATS = "/api/v1/chats/"
BUTTON = "#settings-automatic-chat"


async def startup(device):
    app = TimedChatbook(device)
    async with app.run_test():
        await app.tick()


@pytest.mark.parametrize("reading_home", ["personal_chat"], indirect=True)
@pytest.mark.timeout(1200)
async def test_automatic_history_without_sync_now(reading_home, tmp_path, monkeypatch):
    home, url, key = reading_home
    desktop = tmp_path / "desktop"

    def server_thread(title, text):
        conversation = (
            home.post(
                CHATS,
                json={"title": title, "state": "in-progress", "source": "webui-chat"},
            )
            .raise_for_status()
            .json()["id"]
        )
        message = (
            home.post(
                f"{CHATS}{conversation}/messages",
                json={"id": str(uuid4()), "role": "user", "content": text},
            )
            .raise_for_status()
            .json()
        )
        return conversation, message["id"]

    def history(chat):
        rows = home.get(f"{CHATS}{chat}/messages").raise_for_status().json()["messages"]
        return [(m["id"], m["content"], m["parent_message_id"]) for m in rows]

    async with pair.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        db = device.db
        unsynced_note = db.add_note("Local note", "Not part of Chat")
        store = ConsoleChatStore(persistence=ChatPersistenceService(db))
        local = store.create_session(title="Console café")
        question = store.append_message(
            local.id,
            role=ConsoleMessageRole.USER,
            content="First question",
            persist=True,
        )
        answer = store.append_message(
            local.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="  Reply 筆記\n",
            persist=True,
        )
        cid, qid, aid = (
            local.persisted_conversation_id,
            question.persisted_message_id,
            answer.persisted_message_id,
        )
        remote, mid = server_thread("From home", "Server question")
        await device.enroll()
        await settings(
            device, "#settings-manual-sync-chat", "Enable Chat sync", allow_hold=True
        )
        rows = await settings(
            device, BUTTON, "Start automatic Chat sync", allow_hold=True
        )
        assert rows["Automatic Chat sync"] == "On", rows
        assert "Automatic Notes sync" not in rows
        assert db.get_conversation_by_id(remote) is None
        assert home.get(CHATS + cid).status_code == 404

        # Use a real interval with Settings closed, including a second write on each side.
        app = TimedChatbook(device)
        async with app.run_test():
            await app.tick()
            assert history(cid) == [
                (qid, "First question", None),
                (aid, "  Reply 筆記\n", qid),
            ]
            reopened, session, nodes = _open(db, remote)
            assert [(n.persisted_message_id, n.content) for n in nodes] == [
                (mid, "Server question")
            ]
            reply = reopened.append_message(
                session.id,
                role=ConsoleMessageRole.ASSISTANT,
                content="Desktop reply",
                persist=True,
            )
            local_row = db.get_conversation_by_id(remote)
            assert db.update_conversation(
                remote, {"title": "Renamed in Chatbook"}, local_row["version"]
            )
            version = home.get(CHATS + cid).raise_for_status().json()["version"]
            home.put(
                CHATS + cid,
                params={"expected_version": version},
                json={"title": "Renamed on server"},
            ).raise_for_status()
            later, later_id = server_thread(
                "New server chat", "Arrived on the interval"
            )
            await app.tick()
            assert (
                db.get_message_by_id(later_id)["content"] == "Arrived on the interval"
            )
            assert db.get_conversation_by_id(cid)["title"] == "Renamed on server"
            assert (
                home.get(CHATS + remote).raise_for_status().json()["title"]
                == "Renamed in Chatbook"
            )
            assert history(remote)[-1] == (
                reply.persisted_message_id,
                "Desktop reply",
                mid,
            )
            assert db.get_note_by_id(unsynced_note)["content"] == "Not part of Chat"

        deleted, _ = await delete_subtree_off_loop(reopened, reply.id)
        await startup(device)
        assert len(history(remote)) == 2
        await restore_subtree_off_loop(reopened, deleted)
        await startup(device)
        assert history(remote)[-1][0] == reply.persisted_message_id
        deleted, _ = await delete_subtree_off_loop(reopened, reply.id)
        settle_delete_receipt(reopened.persistence, deleted.receipt_id, "done")
        await startup(device)
        assert history(remote) == [(mid, "Server question", None)]

    only_server, new_id = server_thread("While away", "Server only")
    async with pair.chatbook(desktop, url, key, monkeypatch) as (device, _, _):
        await startup(device)
        assert device.db.get_message_by_id(new_id)["content"] == "Server only"
        assert device.db.get_conversation_by_id(only_server)["title"] == "While away"
        assert len(history(cid)) == 2
        rows = await settings(
            device, BUTTON, "Stop automatic Chat sync", allow_hold=True
        )
        assert rows["Automatic Chat sync"] == "Off" and rows["Chat sync"] == "Enabled"
        paused, _ = server_thread("Paused", "Remote only")
        held = device.db.add_conversation({"title": "Local only"})
        await startup(device)
        assert device.db.get_conversation_by_id(paused) is None
        assert home.get(CHATS + held).status_code == 404
