"""Exercise both native Chat owners and Research Quick Notes over authenticated HTTP."""

import asyncio
import json
from functools import partial
from uuid import uuid4

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_workspace_quick_notes_live as pair
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Research_Workspace.quick_notes import (
    ResearchNoteSaveRequest,
    encode_note_keywords,
    split_note_keywords,
)
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.Sync_Interop.reading_control import ReadingUnavailable
from tldw_chatbook.Sync_Interop.research_chat_contract import FEATURE
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Settings_Modules.reading_sync import _capture, _run

pytestmark = pair.pytestmark
reading_home = pair.reading_home
PURPOSE = "research-workspace-chat"
CHATS = "/api/v1/chats/"


async def exchange(device, *, review=False, decision=None):
    screen = SettingsScreen(device.app)
    purpose = PURPOSE + ("-review" if review else "")
    action = await asyncio.to_thread(_capture, screen, purpose)
    return await asyncio.to_thread(_run, screen, action, decision)


def console_thread(device, registry, workspace_id):
    store = ConsoleChatStore(
        persistence=ChatPersistenceService(device.db, workspace_registry=registry)
    )
    session = store.create_session(title="Granite", workspace_id=workspace_id)
    question = store.append_message(
        session.id, role=ConsoleMessageRole.USER, content="Grain size?", persist=True
    )
    answer = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="  Coarse 🪨\n",
        persist=True,
    )
    chat = session.persisted_conversation_id
    assert chat and question.persisted_message_id and answer.persisted_message_id
    assert device.db.get_conversation_by_id(chat)["workspace_id"] == workspace_id
    return chat, question.persisted_message_id, answer.persisted_message_id


@pytest.mark.parametrize("reading_home", ["research_chat"], indirect=True)
@pytest.mark.timeout(1500)
async def test_native_threads_and_quick_note_references_round_trip(
    reading_home, tmp_path, monkeypatch
):
    home, url, key = reading_home
    monkeypatch.setattr(
        notes_purge_sync,
        "replica_proof",
        partial(notes_purge_sync.replica_proof, keyring_backend=FakeKeyring()),
    )
    flags = (
        home.get("/api/v1/sync/capabilities")
        .raise_for_status()
        .json()["compatibility_flags"]
    )
    assert flags.get(FEATURE) is True
    async with pair.workspaces.chatbook(
        tmp_path / "desktop", url, key, monkeypatch
    ) as (device, registry, _):
        db = device.db
        with pair.local_research(device) as research:
            ref = (await research.create_workspace(name="Petrology")).ref
            await research.create_workspace(name="Unrelated")
            chat, qid, aid = console_thread(device, registry, ref.workspace_id)
        global_id = db.add_conversation({"title": "Private global conversation"})
        await pair.enable(device)
        server_ws = pair.workspaces.home_rows(home)["Petrology"]["id"]
        assert ref.workspace_id != server_ws
        scope = dict(scope_type="workspace", workspace_id=server_ws)
        path = f"{pair.WORKSPACES}/{server_ws}/notes"

        def history(cid):
            return (
                home.get(f"{CHATS}{cid}/messages", params=scope)
                .raise_for_status()
                .json()["messages"]
            )

        # Each product already has a thread in the same logical workspace before consent.
        remote = (
            home.post(
                CHATS,
                json=dict(
                    scope, title="Basalt", state="in-progress", source="webui-chat"
                ),
            )
            .raise_for_status()
            .json()["id"]
        )
        imported = (
            home.post(
                f"{CHATS}{remote}/messages",
                params=scope,
                json={"id": str(uuid4()), "role": "user", "content": "Vesicles?"},
            )
            .raise_for_status()
            .json()
        )
        mid = imported["id"]
        assert db.get_conversation_by_id(remote) is None
        assert home.get(CHATS + chat, params=scope).status_code == 404
        with pytest.raises(ReadingUnavailable):
            await exchange(device, review=True)
        await pair.settings(device, "#settings-" + PURPOSE, "Research workspace Chat…")
        assert db.get_conversation_by_id(remote) is None
        assert home.get(CHATS + chat, params=scope).status_code == 404
        result = await exchange(device)
        assert "sent 1, received 1, held for review 0" in result, result
        assert [
            (m["id"], m["content"], m["parent_message_id"]) for m in history(chat)
        ] == [(qid, "Grain size?", None), (aid, "  Coarse 🪨\n", qid)]
        assert home.get(CHATS + chat).status_code in (403, 404)
        assert home.get(CHATS + global_id).status_code == 404
        assert db.get_conversation_by_id(remote)["workspace_id"] == ref.workspace_id
        assert db.get_message_by_id(mid)["content"] == "Vesicles?"
        assert {chat, remote} <= {
            m.item_id for m in registry.list_workspace_conversations(ref.workspace_id)
        }

        # Edit the other product's original message in each native owner.
        db.update_message(
            mid, {"content": "Amygdules?"}, db.get_message_by_id(mid)["version"]
        )
        home.put(
            f"/api/v1/messages/{aid}",
            params=dict(scope, expected_version=history(chat)[1]["version"]),
            json={"content": "Coarse, interlocking"},
        ).raise_for_status()
        assert "held for review 0" in await exchange(device)
        assert db.get_message_by_id(aid)["content"] == "Coarse, interlocking"
        assert history(remote)[0]["content"] == "Amygdules?"

        with pair.local_research(device) as research:
            await research.save_note(
                ref,
                ResearchNoteSaveRequest(
                    title="Desktop capture",
                    content="Analysis",
                    tags=("Rock",),
                    message_ids=(mid,),
                ),
            )
        await pair.database_notes._run(device)
        await pair.exchange(device)
        [desktop_note] = home.get(path).raise_for_status().json()
        assert split_note_keywords(json.loads(desktop_note["keywords_json"]))[:2] == (
            ("Rock",),
            (mid,),
        )
        capture = ResearchNoteSaveRequest(
            title="Home capture", content="Review", tags=("Field",), message_ids=(aid,)
        )
        home.post(
            path,
            json=dict(
                title=capture.title,
                content=capture.content,
                keywords=encode_note_keywords(capture),
            ),
        ).raise_for_status()
        await pair.exchange(device)
        await pair.database_notes._run(device)
        await pair.exchange(device)
        with pair.local_research(device) as research:
            notes = await pair.local_notes(research, ref)
            assert notes["Home capture"].message_ids == (aid,)
            assert notes["Desktop capture"].message_ids == (mid,)
        assert await pair.exchange(device, review=True) == []
        assert "sent 0, received 0, held for review 0" in await exchange(device)
        assert await exchange(device, review=True) == []

        # A stale edit is a review, never an automatic winner.
        db.update_message(
            qid, {"content": "Desktop edit"}, db.get_message_by_id(qid)["version"]
        )
        home.put(
            f"/api/v1/messages/{qid}",
            params=dict(scope, expected_version=history(chat)[0]["version"]),
            json={"content": "Home edit"},
        ).raise_for_status()
        await exchange(device)
        [conflict] = await exchange(device, review=True)
        assert conflict["reason"] == "independent_edits"
        assert db.get_message_by_id(qid)["content"] == "Desktop edit"
        assert history(chat)[0]["content"] == "Home edit"
        await exchange(device, review=True, decision=(conflict, "home"))
        assert db.get_message_by_id(qid)["content"] == "Home edit"
        home.delete(
            f"/api/v1/messages/{aid}",
            params=dict(scope, expected_version=history(chat)[1]["version"]),
        ).raise_for_status()
        db.soft_delete_message(mid, db.get_message_by_id(mid)["version"])
        await exchange(device)
        assert not db.get_message_by_id(aid)
        assert history(remote) == []
        held = await pair.exchange(device)
        assert "held for review 0" not in held or "could not be transferred" in held, (
            held
        )
        assert len(home.get(path).raise_for_status().json()) == 2


@pytest.mark.parametrize("reading_home", ["research_chat"], indirect=True)
async def test_lost_ack_restart_and_later_reply_from_a_second_installation(
    reading_home, tmp_path, monkeypatch
):
    from tldw_chatbook.Sync_Interop.reading_exchange import ReadingTransport
    from tldw_chatbook.Sync_Interop.research_chat_contract import ROUTE

    home, url, key = reading_home
    desktop = tmp_path / "returning"
    send = ReadingTransport.request
    writes = []

    async def drop_first_response(client, method, path, **kwargs):
        response = await send(client, method, path, **kwargs)
        if method == "PUT" and path.startswith(ROUTE + "/items/"):
            writes.append((path, kwargs["json"]))
            if len(writes) == 1:
                raise ConnectionError("Lost Research Chat acknowledgment")
        return response

    async with pair.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        first,
        registry,
        research,
    ):
        original = (await research.create_workspace(name="Fieldwork")).ref
        thread, qid, aid = console_thread(first, registry, original.workspace_id)
        await first.enroll()
        with pytest.raises(ReadingUnavailable, match="owned workspaces"):
            await exchange(first)
        await pair.workspaces.exchange(first)
        await pair.workspaces.exchange(first)
        await exchange(first)
        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", drop_first_response)
            with pytest.raises(ConnectionError, match="Lost Research"):
                await exchange(first)

    async with pair.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        first,
        _,
        _,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(ReadingTransport, "request", drop_first_response)
            assert "held for review 0" in await exchange(first)
        assert len(writes) == 2 and writes[1] == writes[0]

    async with pair.workspaces.chatbook(tmp_path / "second", url, key, monkeypatch) as (
        second,
        registry,
        research,
    ):
        await research.create_workspace(name="Other workspace")
        await second.enroll()
        await pair.workspaces.exchange(second)
        await pair.workspaces.exchange(second)
        await exchange(second)
        await exchange(second)
        peer = (await pair.workspaces.local_rows(research))["Fieldwork"].ref
        assert peer.workspace_id != original.workspace_id
        assert (
            second.db.get_conversation_by_id(thread)["workspace_id"]
            == peer.workspace_id
        )
        assert second.db.get_message_by_id(aid)["parent_message_id"] == qid
        follow_up = second.db.add_message(
            dict(
                conversation_id=thread,
                parent_message_id=aid,
                sender="user",
                content="Later reply",
            )
        )
        assert "sent 1" in await exchange(second)

    server_ws = pair.workspaces.home_rows(home)["Fieldwork"]["id"]
    rows = (
        home.get(
            f"{CHATS}{thread}/messages",
            params=dict(scope_type="workspace", workspace_id=server_ws),
        )
        .raise_for_status()
        .json()["messages"]
    )
    assert [m["id"] for m in rows] == [qid, aid, follow_up]
    async with pair.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        first,
        _,
        _,
    ):
        assert "received 1" in await exchange(first)
        received = first.db.get_message_by_id(follow_up)
        assert received["content"] == "Later reply"
        assert received["parent_message_id"] == aid
