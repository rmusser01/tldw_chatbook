"""Native Chat keeps the complete file list together with its accepted append."""

import hashlib
import json
from uuid import NAMESPACE_URL, uuid5

import pytest

from Tests.Sync_Interop.test_chat_replica import accepted, incoming, owner
from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService
from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Sync_Interop.chat_capture import ChatSyncHold


FILES = [
    (b"saved image bytes", "image/png", "photo.png"),
    (b"\x00\xffpdf original", "application/pdf", "Résumé.pdf"),
    (b"", "text/plain", "empty.txt"),
]


def descriptor(position, data, mime, name):
    digest = hashlib.sha256(data).hexdigest()
    identity = json.dumps(
        ["ds", "chat.message", "m", position, digest], separators=(",", ":")
    )
    return dict(
        attachment_id=str(uuid5(NAMESPACE_URL, identity)),
        sha256=digest,
        size_bytes=len(data),
        mime_type=mime,
        display_name=name,
    )


def add_message(db, files=FILES):
    ChatPersistenceService(db).create_message(
        conversation_id="c",
        message_id="m",
        sender="user",
        content="",
        attachments=[
            dict(position=index, data=data, mime_type=mime, display_name=name)
            for index, (data, mime, name) in enumerate(files)
        ],
    )


def reopened(db):
    db.close_connection()
    tree = ChatConversationService(db).get_conversation_tree("c")
    return console_messages_from_conversation_tree(tree, db=db)


def test_first_filename_and_bytes_survive_ordinary_console_history(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    db.add_conversation(dict(id="c", title="History"))
    add_message(db)
    (message,) = reopened(db)
    assert [(a.data, a.mime_type, a.display_name) for a in message.attachments] == FILES
    assert message.attachment_label == "photo.png"


def test_attachments_held_by_plain_chat_upgrade_to_one_complete_append(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    add_message(db)
    with pytest.raises(ChatSyncHold, match="attachment"):
        replica.next_request(lambda c: 1)
    replica = owner(db, include_attachments=True)
    request = replica.next_request(lambda c: 1)
    (event,) = request.envelopes
    assert (event.schema_version, event.adapter_version, event.payload["content"]) == (
        2,
        2,
        "",
    )
    assert event.payload["attachments"] == [
        descriptor(i, *item) for i, item in enumerate(FILES)
    ]
    # An upload retry after reopening owns the exact same file bytes and envelope.
    db.close_connection()
    replica = owner(db, include_attachments=True)
    assert replica.next_request(lambda c: pytest.fail("reserved twice")) == request
    assert replica.outgoing_attachments(request) == tuple(item[0] for item in FILES)
    replica.acknowledge(request, accepted(request, 2))
    assert replica.next_request(lambda c: 2) is None


def test_home_size_limit_keeps_oversized_file_and_sends_an_independent_chat(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    add_message(db)
    db.add_conversation(dict(id="another", title="Ready"))
    request = replica.next_request(lambda c: 1, max_blob_bytes=2)
    assert request.envelopes[0].object_id == "another"
    replica.acknowledge(request, accepted(request, 2))
    with pytest.raises(ChatSyncHold, match="chat_attachment_limit"):
        replica.next_request(
            lambda c: pytest.fail("reserved an oversized file"), max_blob_bytes=2
        )
    retry = replica.next_request(lambda c: 2, max_blob_bytes=100)
    assert replica.outgoing_attachments(retry) == tuple(item[0] for item in FILES)


@pytest.mark.asyncio
async def test_signed_page_replays_from_zero_after_network_loss_and_held_bytes(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tldw_chatbook.Sync_Interop import manual_chat, product_blobs
    from tldw_chatbook.tldw_api.exceptions import APIConnectionError, APIResponseError
    from tldw_chatbook.tldw_api.sync_schemas import SyncV2PullResponse

    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    descriptor_zero = descriptor(0, *FILES[2])
    payload = dict(
        conversation_id="c", sender="user", content="", attachments=[descriptor_zero]
    )
    events = [
        incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1),
        incoming("chat.message", "m", "append", payload, 2).model_copy(
            update=dict(adapter_version=2, schema_version=2)
        ),
        incoming(
            "chat.message",
            "child",
            "append",
            dict(
                conversation_id="c",
                parent_message_id="m",
                sender="assistant",
                content="Reply",
            ),
            3,
        ),
        incoming("chat.conversation", "other", "upsert", {"title": "Independent"}, 4),
    ]
    page = SyncV2PullResponse(
        dataset_id="ds",
        envelopes=[e.model_copy(update={"status": "accepted"}) for e in events],
        next_cursor="signed-page-three",
    )
    pulls = []

    async def pull(**request):
        pulls.append(request["cursor"])
        if len(pulls) == 1:
            raise APIConnectionError("Lost first response")
        return page

    async def download(client, **fields):
        assert fields["attachment_id"] == descriptor_zero["attachment_id"]
        if len(pulls) == 2:
            raise APIResponseError(404, "Unavailable")
        fields["destination"].write(FILES[2][0])

    checkpoints = {}

    def checkpoint(_source, kind, value=None):
        if value is None:
            return checkpoints.get(kind)
        checkpoints[kind] = value

    monkeypatch.setattr(manual_chat, "_checkpoint", checkpoint)
    monkeypatch.setattr(product_blobs, "download_blob", download)
    client = SimpleNamespace(pull_sync_v2_envelopes=pull)
    source = SimpleNamespace(
        db=db,
        selection={"dataset_id": "ds"},
        device="one",
        request=lambda: nullcontext(client),
        check=lambda: None,
        chunk_size=10,
        max_blob_bytes=100,
    )
    target = SimpleNamespace(initial_pull_cursor="signed-zero", through_server_cursor=4)
    with pytest.raises(APIConnectionError):
        await manual_chat._receive_versioned(
            source, replica, {"received": 0}, 10, 2, target
        )
    assert checkpoints == {}
    held = {"received": 0}
    assert await manual_chat._receive_versioned(source, replica, held, 10, 2, target)
    assert held == {"received": 2, "reason": "chat_attachment_bytes_unverified"}
    assert "applied-files" not in checkpoints and "scan-files" in checkpoints
    assert db.get_message_by_id("m") is None
    retry = {"received": 0}
    assert await manual_chat._receive_versioned(source, replica, retry, 10, 2, target)
    assert retry == {"received": 2}
    assert checkpoints["applied-files"] == [4, "signed-page-three"]
    assert pulls == ["signed-zero"] * 3
    primary = reopened(db)[0].attachments[0]
    assert (primary.data, primary.display_name, primary.mime_type) == (
        b"",
        "empty.txt",
        "text/plain",
    )


def test_remote_attachments_and_receipt_commit_after_every_byte_verifies(tmp_path):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    payload = dict(
        conversation_id="c",
        sender="user",
        content="",
        attachments=[descriptor(i, *item) for i, item in enumerate(FILES)],
    )
    event = incoming("chat.message", "m", "append", payload, 2).model_copy(
        update=dict(schema_version=2, adapter_version=2)
    )
    data = tuple(item[0] for item in FILES)
    for damaged in [(), data[:1], (data[0], b"!" * len(data[1]), data[2])]:
        with pytest.raises(ChatSyncHold, match="attachment"):
            replica.apply(event, damaged)
        assert db.get_message_by_id("m") is None
        with db.transaction() as cursor:
            assert not cursor.execute(
                "SELECT 1 FROM chat_sync_receipts WHERE server_cursor=2"
            ).fetchone()
    assert replica.apply(event, data)
    assert not replica.apply(event)
    (message,) = reopened(db)
    assert [(a.data, a.mime_type, a.display_name) for a in message.attachments] == FILES
    assert owner(db, include_attachments=True).next_request(lambda c: 1) is None


@pytest.mark.parametrize(
    "change",
    [
        {"display_name": "../private"},
        {"display_name": "C:\\private.txt"},
        {"mime_type": "image/png; application=no"},
        {"attachment_id": "another-message"},
        {"size_bytes": True},
        {"extra": 1},
    ],
)
def test_bad_attachment_descriptor_cannot_materialize(tmp_path, change):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    payload = dict(
        conversation_id="c",
        sender="user",
        content="",
        attachments=[{**descriptor(0, *FILES[0]), **change}],
    )
    event = incoming("chat.message", "m", "append", payload, 2).model_copy(
        update=dict(schema_version=2, adapter_version=2)
    )
    with pytest.raises(ChatSyncHold, match="attachment"):
        replica.apply(event, (FILES[0][0],))
    assert db.get_message_by_id("m") is None


@pytest.mark.bootstrap_profile
def test_explicit_original_file_is_independent_of_editable_text_insert(tmp_path):
    import asyncio
    from tldw_chatbook.Chat.attachment_core import process_attachment_path

    path = tmp_path / "résumé.txt"
    raw = b"First line\r\nSecond line"
    path.write_bytes(raw)
    inline = asyncio.run(process_attachment_path(str(path), allowed_root=str(tmp_path)))
    assert inline.insert_mode == "inline"
    assert inline.data is None
    original = asyncio.run(
        process_attachment_path(str(path), allowed_root=str(tmp_path), as_file=True)
    )
    path.unlink()
    assert (
        original.data,
        original.mime_type,
        original.display_name,
        original.insert_mode,
    ) == (raw, "text/plain", "résumé.txt", "attachment")
    assert not original.file_path


@pytest.mark.bootstrap_profile
def test_document_only_turn_accepts_a_text_model_and_preserves_opaque_bytes(
    monkeypatch,
    tmp_path,
):
    import asyncio
    from Tests.Chat.test_console_attachment_riders import _controller
    from Tests.Chat.test_console_chat_controller import RecordingStreamingGateway
    from Tests.console_provider_doubles import persisted_console_store
    from tldw_chatbook.Chat import console_chat_controller
    from tldw_chatbook.Chat.attachment_core import PendingAttachment

    monkeypatch.setattr(console_chat_controller, "is_vision_capable", lambda *a: False)
    store = persisted_console_store(db_path=tmp_path / "sent.db")
    replica = owner(store.persistence.db, include_attachments=True)
    gateway = RecordingStreamingGateway()
    ctl = _controller(store, gateway)
    session = store.ensure_session()
    store.set_pending_attachment(
        session.id,
        PendingAttachment(
            file_path="",
            display_name="letter.pdf",
            file_type="file",
            insert_mode="attachment",
            data=b"%PDF\x00\xff",
            mime_type="application/pdf",
        ),
    )
    result = asyncio.run(ctl.submit_draft(""))
    assert result.accepted
    user, *_ = store.messages_for_session(session.id)
    assert user.attachments[0].data == b"%PDF\x00\xff"
    assert any(
        m["content"] == "[Attached file: letter.pdf]" for m in gateway.messages_seen
    )

    with store.persistence.db.transaction() as cursor:
        intent = cursor.execute(
            "SELECT object_id FROM chat_sync_intents WHERE object_id=? AND hold_code IS NULL",
            (user.persisted_message_id,),
        ).fetchone()
    assert intent
    conversation = replica.next_request(lambda c: 1)
    replica.acknowledge(conversation, accepted(conversation, 1))
    upload = replica.next_request(lambda c: 2)
    assert upload.envelopes[0].object_id == user.persisted_message_id
    assert upload.envelopes[0].payload["attachments"][0]["display_name"] == "letter.pdf"
    assert replica.outgoing_attachments(upload) == (b"%PDF\x00\xff",)
    replica.acknowledge(upload, accepted(upload, 2))
    reply = replica.next_request(lambda c: 3)
    assert reply.envelopes[0].payload["parent_message_id"] == user.persisted_message_id
    replica.acknowledge(reply, accepted(reply, 3))
    assert replica.next_request(lambda c: 4) is None


def test_removing_saved_attachment_holds_immutable_message_instead_of_acknowledging_loss(
    tmp_path,
):
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    add_message(db)
    request = replica.next_request(lambda c: 1)
    replica.acknowledge(request, accepted(request, 2))
    db.set_message_attachments("m", [])
    with pytest.raises(ChatSyncHold, match="immutable"):
        replica.next_request(lambda c: 2)
    assert db.get_message_by_id("m")["image_data"] == FILES[0][0]


@pytest.mark.parametrize("stored_count", [None, 1])
def test_missing_or_nonempty_mixin_attempt_is_never_discarded_as_local_provenance(
    tmp_path, stored_count
):
    from tldw_chatbook.Chat.message_metadata import MessageMetadata
    from tldw_chatbook.Sync_Interop.chat_capture import MESSAGE, native_row, snapshot

    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    db.add_message(
        dict(
            id="a",
            conversation_id="c",
            sender="assistant",
            content="Reply",
            metadata_json=MessageMetadata(
                mixin_attempt_id="saved", mixin_snapshot_schema_version=1
            ).to_json(),
        )
    )
    with db.transaction() as cursor:
        if stored_count is not None:
            cursor.execute(
                """INSERT INTO console_prompt_mixin_attempts
               (conversation_id,attempt_id,schema_version,assistant_message_id,expected_item_count)
               VALUES('c','saved',1,'a',?)""",
                (stored_count,),
            )
        with pytest.raises(ChatSyncHold, match="chat_message_sidecar_unsupported"):
            snapshot(
                cursor,
                MESSAGE,
                native_row(cursor, MESSAGE, "a"),
                include_attachments=True,
            )


def test_v96_unnamed_image_is_recovered_after_explicit_attachment_selection(tmp_path):
    from Tests.ChaChaNotesDB.historical_bootstrap import chachanotes_db_at_version

    path = tmp_path / "upgraded.db"
    with chachanotes_db_at_version(path, 96) as old:
        previous = owner(old)
        previous.apply(
            incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1)
        )
        old.add_message(
            dict(
                id="m",
                conversation_id="c",
                sender="user",
                content="",
                image_data=FILES[0][0],
                image_mime_type="image/png",
            )
        )
        with pytest.raises(ChatSyncHold, match="attachment"):
            previous.next_request(lambda c: 1)
    current = CharactersRAGDB(path, client_id="local")
    replica = owner(current, include_attachments=True)
    request = replica.next_request(lambda c: 1)
    assert request.envelopes[0].payload["attachments"][0]["display_name"] is None
    assert replica.outgoing_attachments(request) == (FILES[0][0],)


@pytest.mark.asyncio
async def test_delete_undo_and_dismissal_keep_exact_attachment_bytes(tmp_path):
    from Tests.Sync_Interop.test_settings_chat_companion import _open
    from tldw_chatbook.Chat.console_delete_receipts import settle_delete_receipt
    from tldw_chatbook.Chat.console_message_delete import (
        delete_subtree_off_loop,
        restore_subtree_off_loop,
    )

    db = CharactersRAGDB(tmp_path / "chat.db", client_id="local")
    replica = owner(db, include_attachments=True)
    replica.apply(incoming("chat.conversation", "c", "upsert", {"title": "Library"}, 1))
    add_message(db)
    request = replica.next_request(lambda c: 1)
    replica.acknowledge(request, accepted(request, 2))
    store, _, nodes = _open(db, "c")
    deleted, _ = await delete_subtree_off_loop(store, nodes[0].id)
    with pytest.raises(ChatSyncHold, match="undo_open"):
        replica.next_request(lambda c: 2)
    await restore_subtree_off_loop(store, deleted)
    assert replica.next_request(lambda c: 2) is None
    assert [a.data for a in reopened(db)[0].attachments] == [f[0] for f in FILES]
    deleted, _ = await delete_subtree_off_loop(store, nodes[0].id)
    settle_delete_receipt(store.persistence, deleted.receipt_id, "done")
    event = replica.next_request(lambda c: 2).envelopes[0]
    assert (event.operation, event.adapter_version) == ("tombstone", 1)
    assert "attachments" not in event.payload
