"""Both native Research Chat histories, with disjoint Media IDs and separate consent."""

import json
from base64 import b64decode, b64encode
from functools import partial
from uuid import uuid4

import pytest

from Tests.RuntimePolicy.test_server_credentials import FakeKeyring
from Tests.Sync_Interop import test_research_chat_live as chat
from Tests.Sync_Interop import test_research_workspace_sources_live as sources
from Tests.Sync_Interop.test_research_chat_tools import checkpoint, call
from tldw_chatbook.Sync_Interop import notes_purge_sync
from tldw_chatbook.Sync_Interop.research_chat_contract import (
    DETAILS_FEATURE,
    CHUNK_BYTES,
)
from tldw_chatbook.Sync_Interop.research_chat_tools import capture_tools
from tldw_chatbook.Workspaces.research_chat_citations import (
    read_citations,
    save_citations,
)

pytestmark = chat.pytestmark
reading_home = chat.reading_home

PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
BUTTON = "#settings-research-workspace-chat-details"


def card(media, excerpt):
    return dict(
        origin="knowledge_qa",
        sources=[
            dict(
                originalId=int(media),
                mediaId=int(media),
                title="Survey",
                type="text",
                sourceType="text",
                excerpt=excerpt,
                pageNumber=2,
                citationIndex=1,
            )
        ],
    )


async def link_sources(device):
    await sources.settings(
        device, "#settings-manual-sync-media", "Enable Media file sync"
    )
    await sources.sync_media(device)
    await sources.exchange(device)
    await sources.exchange(device)
    assert await sources.exchange(device, review=True) == []


def read_files(db, mid):
    with db.transaction() as cursor:
        primary = cursor.execute(
            "SELECT image_data, image_mime_type,attachment_display_name FROM messages WHERE id=?",
            (mid,),
        ).fetchone()
        extra = cursor.execute(
            "SELECT data,mime_type,display_name FROM message_attachments WHERE message_id=? ORDER BY position",
            (mid,),
        ).fetchall()
        return [tuple(primary), *(tuple(row) for row in extra)]


@pytest.mark.parametrize("reading_home", ["research_chat_details"], indirect=True)
@pytest.mark.timeout(1500)
async def test_native_workspace_details_and_references(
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
    assert flags.get(DETAILS_FEATURE) is True
    desktop = tmp_path / "desktop"
    sources.create_home_media(home, "unrelated.txt", b"Other", "Survey")
    local_data = b"d" * (CHUNK_BYTES + 7)
    remote_data = b"r" * (CHUNK_BYTES + 1)
    async with sources.workspaces.chatbook(desktop, url, key, monkeypatch) as (
        device,
        registry,
        _,
    ):
        db = device.db
        with sources.local_research(device) as research:
            ref = (await research.create_workspace(name="Strata")).ref
            local_media = sources.create_local_media(
                device, desktop, "survey.txt", b"Bedrock\nSandstone", "Survey"
            )
            await sources.attach(research, ref, local_media)
        await chat.pair.enable(device)
        await link_sources(device)
        native = sources.workspaces.home_rows(home)["Strata"]["id"]
        scope = dict(scope_type="workspace", workspace_id=native)
        ws_path = f"{sources.WORKSPACES}/{native}"
        [(_, source)] = sources.originals(home, ws_path + "/sources")
        server_media = source["media_id"]
        assert server_media != local_media
        cid = db.add_conversation(
            dict(title="Desktop", scope_type="workspace", workspace_id=ref.workspace_id)
        )
        mid = db.add_message_with_semantic_sidecars(
            dict(
                conversation_id=cid,
                sender="user",
                content="Analyze",
                image_data=local_data,
                image_mime_type="application/octet-stream",
                attachment_display_name="survey.bin",
            ),
            attachments=[
                dict(
                    position=1,
                    data=PNG,
                    mime_type="image/png",
                    display_name="sample.png",
                )
            ],
        )
        aid = db.add_message(
            dict(
                conversation_id=cid,
                parent_message_id=mid,
                sender="assistant",
                content="Answer",
                provider_continuation_json=checkpoint("complete"),
            )
        )
        save_citations(
            registry, db, ref.workspace_id, aid, card(local_media, "Bedrock")
        )
        remote = (
            home.post(
                chat.CHATS,
                json=dict(
                    scope, title="Home", state="in-progress", source="webui-chat"
                ),
            )
            .raise_for_status()
            .json()["id"]
        )

        def post(**fields):
            response = home.post(
                f"{chat.CHATS}{remote}/messages",
                params=scope,
                json=dict(id=str(uuid4()), **fields),
            )
            assert response.is_success, response.text
            return response.json()["id"]

        remote_mid = post(
            role="user",
            content="Inspect",
            attachments=[
                dict(
                    display_name=name,
                    mime_type=mime,
                    data_base64=b64encode(data).decode("ascii"),
                )
                for data, mime, name in (
                    (PNG, "image/png", "home.png"),
                    (remote_data, "application/octet-stream", "home.bin"),
                )
            ],
        )
        remote_aid = post(
            role="assistant",
            parent_message_id=remote_mid,
            content="Home [1]",
            metadata_extra={
                "workspace_rag_sources_v1": card(server_media, "Sandstone")
            },
        )
        await chat.exchange(device)
        await chat.exchange(device)
        assert home.get(chat.CHATS + cid, params=scope).status_code == 404
        assert db.get_conversation_by_id(remote) is None
        await sources.settings(device, BUTTON, "Research Chat details…")
        assert db.get_conversation_by_id(remote) is None
        result = await chat.exchange(device)
        assert "sent 1, received 1, held for review 0" in result, result

        def history():
            return (
                home.get(
                    f"{chat.CHATS}{cid}/messages",
                    params=dict(scope, include_tool_calls=True, include_metadata=True),
                )
                .raise_for_status()
                .json()["messages"]
            )

        question, answer = history()
        assert [a["display_name"] for a in question["attachments"]] == [
            "survey.bin",
            "sample.png",
        ]
        for i, data in enumerate((local_data, PNG)):
            path = f"{chat.CHATS}{cid}/messages/{mid}/attachments/{i}"
            assert home.get(path, params=scope).raise_for_status().content == data
            assert home.get(path).status_code in (403, 404)
        assert answer["tool_calls"] == [call(), call("two")]
        assert answer["metadata_extra"]["tool_results"] == {
            "one": "4",
            "two": "failure",
        }
        assert "private" not in json.dumps(answer)
        assert answer["metadata_extra"]["workspace_rag_sources_v1"] == card(
            server_media, "Bedrock"
        )
        assert read_files(db, remote_mid) == [
            (PNG, "image/png", "home.png"),
            (remote_data, "application/octet-stream", "home.bin"),
        ]
        assert read_citations(registry, db, ref.workspace_id, remote_aid) == card(
            local_media, "Sandstone"
        )
        # Edit the other product's thread and keep its resident history intact.
        save_citations(
            registry,
            db,
            ref.workspace_id,
            remote_aid,
            card(local_media, "Sandstone updated"),
        )
        home.put(
            f"/api/v1/messages/{mid}",
            params=dict(scope, expected_version=question["version"]),
            json={"content": "Analyze again"},
        ).raise_for_status()
        result = await chat.exchange(device)
        assert "sent 1, received 1, held for review 0" in result, result
        assert db.get_message_by_id(mid)["content"] == "Analyze again"
        rows = (
            home.get(
                f"{chat.CHATS}{remote}/messages",
                params=dict(scope, include_metadata=True),
            )
            .raise_for_status()
            .json()["messages"]
        )
        assert rows[-1]["metadata_extra"]["workspace_rag_sources_v1"] == card(
            server_media, "Sandstone updated"
        )
        with chat.pair.local_research(device) as research:
            await research.save_note(
                ref,
                chat.ResearchNoteSaveRequest(
                    title="Linked",
                    content="Study",
                    tags=(),
                    message_ids=(aid, remote_aid),
                ),
            )
        await chat.pair.database_notes._run(device)
        await chat.pair.exchange(device)
        [note] = home.get(ws_path + "/notes").raise_for_status().json()
        assert chat.split_note_keywords(json.loads(note["keywords_json"]))[1] == (
            aid,
            remote_aid,
        )
        assert "sent 0, received 0, held for review 0" in await chat.exchange(device)

    # A fresh replica has only the server's history, never a local replay checkpoint.
    async with sources.workspaces.chatbook(
        tmp_path / "peer", url, key, monkeypatch
    ) as (peer, registry, research):
        await sources.enroll_workspaces(peer)
        await link_sources(peer)
        await chat.exchange(peer)
        await sources.settings(peer, BUTTON, "Research Chat details…")
        result = await chat.exchange(peer)
        assert "received 2, held for review 0" in result, result
        assert read_files(peer.db, mid) == [
            (local_data, "application/octet-stream", "survey.bin"),
            (PNG, "image/png", "sample.png"),
        ]
        with peer.db.transaction() as cursor:
            assert capture_tools(cursor, aid) == dict(
                calls=[call(), call("two")],
                results={"one": "4", "two": "failure"},
                failed=["two"],
            )
            assert (
                cursor.execute(
                    "SELECT provider_continuation_json FROM messages WHERE id=?", (aid,)
                ).fetchone()[0]
                is None
            )
        assert "sent 0, received 0, held for review 0" in await chat.exchange(peer)
