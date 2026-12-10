"""Use the enrolled Settings action to exchange real Console and server Chat histories."""

from uuid import uuid4

import pytest
from textual.widgets import Button

from Tests.Sync_Interop.test_settings_database_notes_companion import (
    Device,
    companion_client as companion_client,
    home as home,
)
from Tests.UI.library_quit_guard_support import _until
from Tests.UI.test_settings_configuration_hub import _click_scrolled_settings_button
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.Chat.console_delete_receipts import settle_delete_receipt
from tldw_chatbook.Chat.console_message_delete import (
    delete_subtree_off_loop,
    restore_subtree_off_loop,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog


pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
]


async def _chat_settings(device, label):
    async with device.screen("settings") as (screen, pilot):
        selector = "#settings-manual-sync-chat"
        button = screen.query_one(selector, Button)
        assert button.display and not button.disabled, screen.manual_sync_rows
        assert str(button.label) == label
        await _click_scrolled_settings_button(screen, pilot, selector)
        await _until(
            pilot,
            lambda: (
                isinstance(pilot.app.screen, ConfirmationDialog)
                and pilot.app.screen.query("#confirm-button")
                and pilot.app.screen.query_one("#confirm-button").region.area > 0
            ),
            "Chat confirmation",
        )
        assert "Chat" in pilot.app.screen.message
        assert await pilot.click("#confirm-button")
        await _until(pilot, lambda: pilot.app.screen is screen, "confirmed Chat action")
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()
        return dict(screen.manual_sync_rows)


def _open(db, conversation):
    tree = ChatConversationService(db).get_conversation_tree(conversation)
    assert tree["conversation"]
    nodes = console_messages_from_conversation_tree(tree, db=db)
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.restore_persisted_session(
        workspace_id=None,
        title=tree["conversation"]["title"],
        persisted_conversation_id=conversation,
        all_nodes=nodes,
        active_leaf_persisted_id=nodes[-1].persisted_message_id if nodes else None,
    )
    return store, session, nodes


@pytest.mark.timeout(360)
async def test_settings_syncs_chatbook_and_native_server_history_in_both_directions(
    home, tmp_path
):
    client, history = home
    device = Device(tmp_path / "desktop")
    server_chat, server_message = str(uuid4()), str(uuid4())

    def native(method, path, *, status=200, **kwargs):
        return client.request_server(
            {"method": method, "url": "/api/v1/chats/" + path, **kwargs},
            expected_status=status,
        )

    def messages(chat):
        return [
            (m["id"], m["content"], m["parent_message_id"])
            for m in native("GET", f"{chat}/messages")["messages"]
        ]

    async def run():
        rows = await _chat_settings(device, "Sync Chat now")
        assert rows["Manual sync status"] == "success", rows

    try:
        # Both product libraries already contain a conversation before enrollment.
        store = ConsoleChatStore(persistence=ChatPersistenceService(device.db))
        local_session = store.create_session(title="Console café")
        question = store.append_message(
            local_session.id,
            role=ConsoleMessageRole.USER,
            content="Offline question 筆記",
            persist=True,
        )
        answer = store.append_message(
            local_session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="  Exact answer\n",
            persist=True,
        )
        chat = local_session.persisted_conversation_id
        qid, aid = question.persisted_message_id, answer.persisted_message_id
        assert chat and qid and aid
        native(
            "POST",
            "",
            status=201,
            json={
                "id": server_chat,
                "title": "Home archive",
                "state": "in-progress",
                "source": "webui-chat",
            },
        )
        created_message = native(
            "POST",
            f"{server_chat}/messages",
            status=201,
            json={"id": server_message, "role": "user", "content": "Home question"},
        )
        server_message = created_message["id"]
        profile = await device.enroll()
        before = len(history)
        rows = await _chat_settings(device, "Enable Chat sync")
        assert rows.get("Chat sync") == "Enabled", rows
        assert all(
            not any(
                suffix in call["url"]
                for suffix in ("/push", "/pull", "/first-link-capture")
            )
            for call, _ in history[before:]
        )
        await run()
        assert native("GET", chat)["title"] == "Console café"
        assert messages(chat) == [
            (qid, "Offline question 筆記", None),
            (aid, "  Exact answer\n", qid),
        ]
        reopened, session, nodes = _open(device.db, server_chat)
        assert [(n.persisted_message_id, n.content) for n in nodes] == [
            (server_message, "Home question")
        ]

        # Continue the server-origin chat in the ordinary Console.
        reply = reopened.append_message(
            session.id,
            role=ConsoleMessageRole.ASSISTANT,
            content="Reply from Chatbook",
            persist=True,
        )
        await run()
        assert messages(server_chat)[-1] == (
            reply.persisted_message_id,
            "Reply from Chatbook",
            server_message,
        )

        # Continue the Chatbook-origin conversation via the same routes used by the WebUI.
        later = str(uuid4())
        capture = client.request_server(
            {
                "method": "POST",
                "url": f"/api/v1/chat/conversations/{chat}/history/selection",
                "json": {
                    "purpose": "send",
                    "view": {
                        "view_session_id": "paired-webui",
                        "conversation_id": chat,
                        "interpretation": {"kind": "parent_graph_v1"},
                        "cursor": {"kind": "after_message", "message_id": aid},
                        "selection_revision": 1,
                    },
                },
            }
        )
        assert capture["status"] == "captured", capture
        selection = client.request_server({"resolve_history": capture})
        accepted = native(
            "POST",
            f"{chat}/messages",
            status=201,
            json={
                "id": later,
                "role": "user",
                "content": "Server follow-up",
                "tldw_history_selection_v1": selection,
            },
        )
        admission = accepted["tldw_history_admission_v1"]
        server_answer = str(uuid4())
        native(
            "POST",
            f"{chat}/messages",
            status=201,
            json={
                "id": server_answer,
                "role": "assistant",
                "content": "  Server answer 筆記\n",
                "tldw_history_admission_v1": {
                    key: admission[key]
                    for key in (
                        "version",
                        "owner_key",
                        "conversation_id",
                        "input_message_id",
                        "input_message_revision",
                        "selection_digest",
                    )
                },
            },
        )
        await run()
        restored, _, nodes = _open(device.db, chat)
        assert [(n.persisted_message_id, n.parent_message_id) for n in nodes] == [
            (qid, None),
            (aid, qid),
            (later, aid),
            (server_answer, later),
        ]
        assert nodes[-2].content == "Server follow-up"
        assert nodes[-1].role is ConsoleMessageRole.ASSISTANT
        assert nodes[-1].content == "  Server answer 筆記\n"

        before_delete = len(history)
        deleted, _ = await delete_subtree_off_loop(restored, nodes[-2].id)
        paused = await _chat_settings(device, "Sync Chat now")
        assert (
            paused["Manual sync status"] == "blocked"
            and "Undo" in paused["Manual sync result"]
        ), paused
        assert [msg[0] for msg in messages(chat)[-2:]] == [later, server_answer]
        await restore_subtree_off_loop(restored, deleted)
        await run()
        assert [msg[0] for msg in messages(chat)[-2:]] == [later, server_answer]
        assert not any(
            event["operation"] == "tombstone"
            for req, _ in history[before_delete:]
            if req["url"].endswith("/push")
            for event in req["json"]["envelopes"]
        )
        assert not await client.list_sync_v2_conflicts(
            dataset_id=profile["dataset_id"],
            device_id=profile["device_id"],
            domain="chat.message",
        )
        deleted, _ = await delete_subtree_off_loop(restored, nodes[-2].id)
        settle_delete_receipt(restored.persistence, deleted.receipt_id, "done")
        await run()
        assert [msg[0] for msg in messages(chat)] == [qid, aid]
        before = len(history)
        await run()
        assert all(not req["url"].endswith("/push") for req, _ in history[before:])
        native(
            "PUT",
            chat,
            params={"expected_version": native("GET", chat)["version"]},
            json={"title": "Renamed at home"},
        )
        await run()
        renamed = device.db.get_conversation_by_id(chat)
        assert renamed["title"] == "Renamed at home"
        assert device.db.update_conversation(
            chat, {"title": "Renamed in Chatbook"}, renamed["version"]
        )
        await run()
        assert native("GET", chat)["title"] == "Renamed in Chatbook"
        native(
            "DELETE",
            chat,
            status=204,
            params={"expected_version": native("GET", chat)["version"]},
        )
        await run()
        assert device.db.get_conversation_by_id(chat) is None
        assert not any(
            req["url"].startswith("/api/v1/sync/notes/") for req, _ in history
        )
    finally:
        await device.close()


@pytest.mark.timeout(360)
async def test_chat_retries_after_restart_and_shares_one_device_sequence_with_notes(
    home,
    tmp_path,
    tmp_path_factory,
    monkeypatch,
):
    from Tests.Sync_Interop.test_settings_database_notes_companion import (
        _enable as enable_notes,
        _run as sync_notes,
    )
    from tldw_chatbook.tldw_api.exceptions import APIConnectionError

    client, history = home
    folder = tmp_path / "laptop"
    device = Device(folder)
    second = Device(tmp_path / "second")
    try:
        profile = await device.enroll()
        other = await second.enroll()
        assert profile["dataset_id"] == other["dataset_id"]
        assert profile["device_id"] != other["device_id"]
        client.request_server(
            {
                "provision_purge": {
                    "dataset_id": profile["dataset_id"],
                    "external_dir": str(tmp_path_factory.mktemp("notes-ledger")),
                }
            }
        )
        await enable_notes(device, history)
        for target in (device, second):
            assert (await _chat_settings(target, "Enable Chat sync"))[
                "Chat sync"
            ] == "Enabled"
        store = ConsoleChatStore(persistence=ChatPersistenceService(device.db))
        session = store.create_session(title="Shared device")
        msg = store.append_message(
            session.id,
            role=ConsoleMessageRole.USER,
            content="Exactly once",
            persist=True,
        )
        chat = session.persisted_conversation_id
        note = device.db.add_note("Interleaved", "A separate domain")
        assert (await sync_notes(device))["Manual sync status"] == "success"

        original = client._request
        lost = []

        async def drop_ack(method, path, **kwargs):
            response = await original(method, path, **kwargs)
            if path.endswith("/push") and not lost:
                assert response["accepted"]
                lost.append(kwargs["json_data"])
                raise APIConnectionError(
                    "Dropped the response after the server committed"
                )
            return response

        with monkeypatch.context() as patch:
            patch.setattr(client, "_request", drop_ack)
            paused = await _chat_settings(device, "Sync Chat now")
        assert lost and paused["Manual sync status"] == "blocked", paused
        await device.close()
        device = Device(folder)
        device.app._reattach_manual_database_notes()
        before = len(history)
        replay = await _chat_settings(device, "Sync Chat now")
        assert replay["Manual sync status"] == "success", replay
        pushes = [
            req["json"] for req, _ in history[before:] if req["url"].endswith("/push")
        ]
        assert pushes[0] == lost[0]
        received = await _chat_settings(second, "Sync Chat now")
        assert received["Manual sync status"] == "success", received
        _, _, nodes = _open(second.db, chat)
        assert [(n.persisted_message_id, n.content) for n in nodes] == [
            (msg.persisted_message_id, "Exactly once")
        ]
        assert second.db.get_note_by_id(note) is None
        changes = {}
        for req, _ in history:
            if (
                req["url"].endswith("/push")
                and req["json"]["device_id"] == profile["device_id"]
            ):
                for env in req["json"]["envelopes"]:
                    key = env["client_sequence"]
                    assert key not in changes or changes[key] == env
                    changes[key] = env
        assert {env["domain"] for env in changes.values()} == {
            "notes.note",
            "chat.conversation",
            "chat.message",
        }
    finally:
        await second.close()
        await device.close()


@pytest.mark.timeout(180)
async def test_matching_chat_id_keeps_both_copies_and_allows_unrelated_two_way_sync(
    home, tmp_path
):
    client, _ = home
    device = Device(tmp_path / "desktop")
    common, home_only = str(uuid4()), str(uuid4())
    try:
        for identity, title in (
            (common, "Home copy"),
            (home_only, "Independent home chat"),
        ):
            client.request_server(
                {
                    "method": "POST",
                    "url": "/api/v1/chats/",
                    "json": {
                        "id": identity,
                        "title": title,
                        "state": "in-progress",
                        "source": "webui-chat",
                    },
                },
                expected_status=201,
            )
        assert (
            device.db.add_conversation({"id": common, "title": "Local copy"}) == common
        )
        local_only = device.db.add_conversation({"title": "Independent local chat"})
        await device.enroll()
        assert (await _chat_settings(device, "Enable Chat sync"))[
            "Chat sync"
        ] == "Enabled"
        result = await _chat_settings(device, "Sync Chat now")
        assert (
            result["Manual sync status"] == "blocked"
            and "review" in result["Manual sync result"].lower()
        ), result
        for identity, title in (
            (common, "Home copy"),
            (local_only, "Independent local chat"),
        ):
            assert (
                client.request_server(
                    {"method": "GET", "url": "/api/v1/chats/" + identity}
                )["title"]
                == title
            )
        assert device.db.get_conversation_by_id(common)["title"] == "Local copy"
        assert (
            device.db.get_conversation_by_id(home_only)["title"]
            == "Independent home chat"
        )
    finally:
        await device.close()


@pytest.mark.timeout(180)
async def test_restored_home_must_still_recognize_a_solo_devices_last_accepted_chat(
    home, tmp_path
):
    from contextlib import closing
    import sqlite3

    client, history = home
    device = Device(tmp_path / "sole-chatbook")

    def backup(source, destination):
        with (
            closing(sqlite3.connect(source)) as reader,
            closing(sqlite3.connect(destination)) as writer,
        ):
            reader.backup(writer)

    try:
        await device.enroll()
        assert (await _chat_settings(device, "Enable Chat sync"))[
            "Chat sync"
        ] == "Enabled"
        for name in ("sync.db", "notes.db"):
            backup(client.storage / name, tmp_path / ("before-" + name))
        local = device.db.add_conversation({"title": "Only this device has written"})
        first = await _chat_settings(device, "Sync Chat now")
        assert first["Manual sync status"] == "success", first
        assert (
            client.request_server({"method": "GET", "url": "/api/v1/chats/" + local})[
                "title"
            ]
            == "Only this device has written"
        )
        for name in ("sync.db", "notes.db"):
            backup(tmp_path / ("before-" + name), client.storage / name)
        before = len(history)
        blocked = await _chat_settings(device, "Sync Chat now")
        assert blocked["Manual sync status"] == "blocked", blocked
        assert "previously accepted" in blocked["Manual sync result"]
        assert all(
            not req["url"].endswith(("/push", "/first-link-capture"))
            for req, _ in history[before:]
        )
        assert (
            device.db.get_conversation_by_id(local)["title"]
            == "Only this device has written"
        )
    finally:
        await device.close()
