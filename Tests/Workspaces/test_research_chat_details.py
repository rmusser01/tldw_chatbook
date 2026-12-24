"""Separate consent must gate every byte of Research Chat history."""

from hashlib import sha256
from uuid import uuid4

import pytest

from tldw_chatbook.Sync_Interop import research_chat_contract as contract
from tldw_chatbook.Sync_Interop.chat_attachments import attachment_id
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from .test_research_chat_sync import device, graph


def rich(workspace):
    record = graph(workspace)
    record["v"] = 2
    payloads = (b"first file", b"second file")
    files = []
    for index, data in enumerate(payloads):
        digest = sha256(data).hexdigest()
        files.append(
            dict(
                attachment_id=attachment_id(
                    contract.attachment_scope(workspace, "thread"),
                    "first",
                    index,
                    digest,
                ),
                display_name=f"{index}.txt",
                mime_type="text/plain",
                size_bytes=len(data),
                sha256=digest,
            )
        )
    record["messages"][0]["attachments"] = files
    return record, {"first": payloads}


def test_details_require_specific_consent_and_exact_scope():
    record, _ = rich(str(uuid4()))
    with pytest.raises(ValueError):
        contract.validate_record(record)
    assert contract.validate_record(record, details=True) == record
    for change in (dict(workspace_id=str(uuid4())), dict(id="elsewhere"), dict(v=1)):
        with pytest.raises(ValueError):
            contract.validate_record({**record, **change}, details=True)
    record["messages"][0].update(deleted=True, content="")
    with pytest.raises(ValueError):
        contract.validate_record(record, details=True)


def test_files_install_atomically_and_retry_immutable_request(tmp_path):
    workspace = str(uuid4())
    record, files = rich(workspace)
    uid = contract.portable_id("thread")
    with device(tmp_path, workspace) as (sync, _):
        with pytest.raises(ValueError):
            sync.apply(uid, "a", record, files=files)
        sync.details_key = "details"
        assert not sync.selected()
        sync.select()
        with pytest.raises(ReadingBookmarkHold):
            sync.apply(uid, "a", record, files={"first": (b"first file", b"corrupt")})
        assert not sync.chat_db.get_conversation_by_id("thread")
        assert sync.apply(uid, "a", record, files=files) == "applied"
        assert (
            sync.require_message(
                sync.registry.list_workspaces()[0].workspace_id, "first"
            )
            == "first"
        )
        assert sync.outgoing(uid) is None
        sync.chat_db.update_message(
            "first", {"content": "new"}, 1, preserve_descendants=True
        )
        pending = sync.outgoing(uid)
        assert pending["record"]["v"] == 2
        assert sync.outgoing_files(pending) == files
        sync.chat_db.set_message_attachments("first", [])
    with device(tmp_path, workspace, enroll=False) as (sync, _):
        sync.details_key = "details"
        assert sync.outgoing(uid) == pending
        assert sync.outgoing_files(pending) == files
        sync.acknowledge(pending, "b")
        assert sync.outgoing_files(sync.outgoing(uid)) == {"first": (b"first file",)}


@pytest.mark.asyncio
async def test_chunk_retries_round_trip_empty_and_multichunk_files_and_detect_tampering():
    from tldw_chatbook.Sync_Interop import research_chat_details as transfer

    workspace = str(uuid4())
    record, _ = rich(workspace)
    uid = contract.portable_id(record["id"])
    files = {"first": (b"", b"x" * (contract.CHUNK_BYTES + 3))}
    for i, descriptor in enumerate(record["messages"][0]["attachments"]):
        data = files["first"][i]
        digest = sha256(data).hexdigest()
        descriptor.update(
            size_bytes=len(data),
            sha256=digest,
            attachment_id=attachment_id(
                contract.attachment_scope(workspace, "thread"), "first", i, digest
            ),
        )
    request = dict(id=uid, expected_head="old", mutation_id=str(uuid4()), record=record)
    scope = dict(device_id="desktop", dataset_id="home", owner_epoch=str(uuid4()))
    chunks = {}

    class Transport:
        def outgoing_files(self, pending):
            assert pending == request
            return files

        async def request(self, method, path, *, json):
            assert method == "POST"
            assert all(json[k] == v for k, v in scope.items())
            assert (
                json["workspace_id"],
                json["conversation_id"],
                json["message_id"],
            ) == (workspace, "thread", "first")
            key = json["position"], json["index"]
            if path == contract.DETAILS_ROUTE + "/upload":
                assert (
                    json["expected_head"] == "old"
                    and json["mutation_id"] == request["mutation_id"]
                )
                assert (
                    chunks.setdefault(key, json["data_base64"]) == json["data_base64"]
                )
                return {"ok": True}
            assert (
                path == contract.DETAILS_ROUTE + "/download"
                and json["head"] == "current"
            )
            return {"data_base64": chunks[key]}

    api = Transport()
    for _ in range(2):
        await transfer.upload_files(api, api, scope, request, lambda: None)
    assert set(chunks) == {(0, 0), (1, 0), (1, 1)}

    async def read():
        return await transfer.download_files(
            api, scope, uid, "current", record, lambda: None
        )

    assert await read() == files
    for bad in ("YXNz", "eHg=", "!!!!", ""):
        chunks[1, 1] = bad
        with pytest.raises(ReadingBookmarkHold):
            await read()


def test_existing_text_enrollment_survives_detached_upgrade_without_opting_in(tmp_path):
    from threading import Event
    from unittest.mock import patch
    from tldw_chatbook.Backup_Recovery import sqlite_validation
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.recovery_core import core_adapters

    workspace = str(uuid4())
    with patch.object(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 99):
        with device(tmp_path, workspace):
            pass
    owner = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")
    assert (
        sqlite_validation.validate_candidate(
            owner, tmp_path / "chat.sqlite", Event(), migrate=True
        )
        == ()
    )
    with device(tmp_path, workspace, enroll=False) as (sync, _):
        assert sync.selected()
        sync.details_key = "details"
        assert not sync.selected()
        assert (
            sync.chat_db._get_db_version(sync.chat_db.get_connection())
            == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        )


def test_home_review_requires_exact_files_and_replaces_old_slots(tmp_path):
    workspace, uid = str(uuid4()), contract.portable_id("thread")
    original, files = rich(workspace)
    with device(tmp_path, workspace) as (sync, native):
        sync.details_key = "details"
        sync.select()
        assert sync.apply(uid, "a", original, files=files) == "applied"
        db = sync.chat_db
        db.update_message(
            "first", {"content": "Local version"}, 1, preserve_descendants=True
        )
        updated, _ = rich(workspace)
        question = updated["messages"][0]
        question.update(content="")
        question["attachments"].pop()
        question["attachments"][0]["display_name"] = "Revised.txt"
        assert sync.apply(uid, "b", updated, lineage=("a", True)) == "held"
        [review] = sync.reviews()
        assert review["actionable"]
        with pytest.raises(ReadingBookmarkHold):
            sync.resolve(uid, "b", review["witness"], "home", files=files)
        assert sync.acknowledged_head(uid) == "a"
        assert db.get_message_by_id("first")["content"] == "Local version"
        assert (
            sync.resolve(
                uid, "b", review["witness"], "home", files={"first": (b"first file",)}
            )
            == "applied"
        )
        assert sync.require_message(native, "first") == "first"
        assert sync.outgoing(uid) is None
        assert db.get_message_by_id("first")["attachment_display_name"] == "Revised.txt"
        assert sync.apply(uid, "c", graph(workspace), lineage=("b", True)) == "applied"
        row = db.get_message_by_id("first")
        assert row["image_data"] is None and row["attachment_display_name"] is None
        assert sync.outgoing(uid) is None


def test_attachment_only_message_stays_eligible(tmp_path):
    workspace = str(uuid4())
    with device(tmp_path, workspace) as (sync, native):
        sync.details_key = "details"
        sync.select()
        cid = sync.chat_db.add_conversation(
            dict(title="Files", scope_type="workspace", workspace_id=native)
        )
        sync.chat_db.add_message(
            dict(
                conversation_id=cid,
                sender="user",
                content="",
                image_data=b"",
                image_mime_type="text/plain",
            )
        )
        [uid] = sync.local_page("")
        request = sync.outgoing(uid)
        [msg] = request["record"]["messages"]
        assert msg["content"] == "" and msg["attachments"][0]["size_bytes"] == 0
        assert sync.outgoing_files(request) == {msg["id"]: (b"",)}
        sync.rejected(request)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing_files(request)
