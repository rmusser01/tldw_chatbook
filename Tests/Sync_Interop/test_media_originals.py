"""Library-original custody and ordinary offline file reads."""

import hashlib
from pathlib import Path

import pytest

from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService


def test_selected_file_bytes_survive_source_removal_and_restart(tmp_path):
    path = tmp_path / "recording.mp3"
    raw = b"ID3\x00\xff\x00\xf1"
    path.write_bytes(raw)
    storage = tmp_path / "local.db"
    db = MediaDatabase(str(storage), "client")
    reader = LocalMediaReadingService(db)
    result = reader.add_media(
        media_type="audio", file_paths=[str(path)], title="Interview"
    )
    item = result["items"][0]["media_id"]
    assert db.get_media_by_id(item)["content"] == ""
    db.close_connection()
    path.unlink()

    db = MediaDatabase(str(storage), "client")
    downloaded = LocalMediaReadingService(db).download_media_file(item)
    assert downloaded["content"] == raw
    assert downloaded["filename"] == "recording.mp3"
    assert downloaded["content_type"] == "audio/mpeg"


def test_managed_byte_sharing_and_digest_validation_do_not_merge_library_records(
    tmp_path,
):
    from tldw_chatbook.Media.managed_originals import original_for, store_blob

    db = MediaDatabase(str(tmp_path / "local.db"), "client")
    reader = LocalMediaReadingService(db)
    raw = b"same bytes"
    for directory in ("one", "two"):
        folder = tmp_path / directory
        folder.mkdir()
        path = folder / "same.txt"
        path.write_bytes(raw)
        item = reader.add_media(
            media_type="document", file_paths=[str(path)], title=directory
        )
        assert len(item["items"]) == 1
    rows = db.execute_query("SELECT id,uuid,title FROM Media ORDER BY id").fetchall()
    assert [r["title"] for r in rows] == ["one", "two"]
    assert original_for(db, rows[0]["uuid"]) == original_for(db, rows[1]["uuid"])
    assert (
        db.execute_query("SELECT count(*) FROM media_original_blobs").fetchone()[0] == 1
    )
    with db.transaction() as conn:
        conn.execute("DELETE FROM Media WHERE id=?", (rows[0]["id"],))
    assert reader.download_media_file(rows[1]["id"])["content"] == raw

    import io

    with pytest.raises(ValueError, match="integrity"):
        with db.transaction() as conn:
            store_blob(
                conn,
                io.BytesIO(b"tampered!!"),
                len(raw),
                "sha256:" + hashlib.sha256(raw).hexdigest(),
            )


def test_untrusted_legacy_urls_are_never_acquired_as_originals(tmp_path):
    from tldw_chatbook.Media.managed_originals import original_for

    path = tmp_path / "private"
    path.write_bytes(b"not approved")
    db = MediaDatabase(str(tmp_path / "local.db"), "client")
    _, local_uuid, _ = db.add_media_with_keywords(
        url=path.as_uri(),
        title="external",
        media_type="document",
        content="legacy extraction",
    )
    assert original_for(db, local_uuid) is None


def test_corrupt_download_and_concurrent_local_edit_keep_current_native_bytes(tmp_path):
    from io import BytesIO
    from uuid import uuid4
    from tldw_chatbook.Sync_Interop import media_originals as sync
    from tldw_chatbook.Sync_Interop.media_original_contract import (
        attachment_identity,
        fingerprint,
    )

    db = MediaDatabase(str(tmp_path / "replica.db"), "second")
    sync._bind(db, "scope", lambda: None)
    uid = str(uuid4())

    def entry(seq, payload, title):
        digest = "sha256:" + hashlib.sha256(payload).hexdigest()
        original = dict(
            filename="same.bin",
            content_type="application/octet-stream",
            size_bytes=len(payload),
            payload_hash=digest,
            attachment_id=attachment_identity(uid, digest, "application/octet-stream"),
        )
        event = dict(
            seq=seq,
            record=dict(
                media_uuid=uid,
                state="active",
                title=title,
                media_type="document",
                author=None,
                original=original,
            ),
        )
        return {**event, "head": fingerprint(event)}

    first = entry(3, b"first", "First")
    assert (
        sync._install(db, "scope", first, BytesIO(b"first"), lambda: None) == "applied"
    )
    before = db.execute_query("SELECT * FROM media_original_receipts").fetchone()
    replacement = entry(7, b"after", "Replacement")
    with pytest.raises(ValueError, match="integrity"):
        sync._install(db, "scope", replacement, BytesIO(b"wrong"), lambda: None)
    assert tuple(
        db.execute_query("SELECT * FROM media_original_receipts").fetchone()
    ) == tuple(before)
    row = db.get_media_by_uuid(uid)
    assert (
        LocalMediaReadingService(db).download_media_file(row["id"])["content"]
        == b"first"
    )
    db.update_media_metadata(row["id"], title="My local change")
    assert (
        sync._install(db, "scope", replacement, BytesIO(b"after"), lambda: None)
        == "held"
    )
    assert db.get_media_by_uuid(uid)["title"] == "My local change"


def test_partial_download_is_private_and_resumes_after_reopen(tmp_path):
    from uuid import uuid4
    from tldw_chatbook.Sync_Interop.media_originals import _stage

    storage = tmp_path / "media.db"
    record = {
        "media_uuid": str(uuid4()),
        "original": {"payload_hash": "sha256:" + "a" * 64},
    }
    db = MediaDatabase(str(storage), "device")
    with pytest.raises(OSError):
        with _stage(db, "account", record) as output:
            output.write(b"verified prefix")
            raise OSError("offline")
    assert not db.execute_query("SELECT 1 FROM Media").fetchone()
    db.close_connection()
    db = MediaDatabase(str(storage), "device")
    with _stage(db, "account", record) as output:
        assert output.read() == b"verified prefix"
    assert not list(Path(str(storage) + ".original-downloads").iterdir())


def test_purge_releases_last_original_and_remote_only_tombstones_cannot_be_reopened(
    tmp_path,
):
    from io import BytesIO
    from uuid import uuid4
    from tldw_chatbook.Sync_Interop import media_originals as sync

    db = MediaDatabase(str(tmp_path / "replica.db"), "second")
    path = tmp_path / "selected.bin"
    path.write_bytes(b"original")
    reader = LocalMediaReadingService(db)
    mid = reader.add_media(media_type="document", file_paths=[str(path)])["items"][0][
        "media_id"
    ]
    db.soft_delete_media(mid)
    assert (
        db.execute_query("SELECT COUNT(*) FROM media_original_files").fetchone()[0] == 0
    )
    assert (
        db.execute_query("SELECT COUNT(*) FROM media_original_blobs").fetchone()[0] == 0
    )
    sync._bind(db, "scope", lambda: None)
    uid = str(uuid4())
    tombstone = {"record": {"state": "purged", "media_uuid": uid}, "head": "first"}
    assert sync._install(db, "scope", tombstone, None, lambda: None) == "applied"
    stale = {"record": {"state": "active", "media_uuid": uid}, "head": "after-restore"}
    assert sync._install(db, "scope", stale, BytesIO(), lambda: None) == "held"


def test_changed_admission_rolls_back_original_and_receipt_before_commit(tmp_path):
    from io import BytesIO
    from uuid import uuid4
    from tldw_chatbook.Sync_Interop import media_originals as sync

    db = MediaDatabase(str(tmp_path / "scope.db"), "local")
    sync._bind(db, "scope", lambda: None)
    uid = str(uuid4())
    source = b"owned"
    record = {
        "media_uuid": uid,
        "state": "active",
        "media_type": "audio",
        "title": "Clip",
        "author": None,
        "original": {
            "filename": "a.wav",
            "content_type": "audio/wav",
            "size_bytes": len(source),
            "payload_hash": "sha256:" + hashlib.sha256(source).hexdigest(),
        },
    }
    active = iter((True, False))

    def check():
        if not next(active):
            raise RuntimeError("selection changed")

    with pytest.raises(RuntimeError, match="selection changed"):
        sync._install(
            db, "scope", {"record": record, "head": "sent"}, BytesIO(source), check
        )
    assert (
        db.execute_query("SELECT COUNT(*) FROM media_original_blobs").fetchone()[0] == 0
    )
    assert (
        db.execute_query("SELECT COUNT(*) FROM media_original_receipts").fetchone()[0]
        == 0
    )
    assert db.execute_query("SELECT COUNT(*) FROM Media").fetchone()[0] == 0


def test_audio_larger_than_an_sqlite_value_uses_ordered_parts_and_releases_them(
    tmp_path,
):
    import sqlite3
    from tldw_chatbook.Media.managed_originals import open_original, original_for

    database = tmp_path / "partitioned.db"
    db = MediaDatabase(str(database), "device")
    db.get_connection().setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 * 1024)
    path = tmp_path / "recording.wav"
    raw = bytes(range(256)) * 1024
    path.write_bytes(raw)
    media_id = LocalMediaReadingService(db).add_media(
        media_type="audio", file_paths=[str(path)]
    )["items"][0]["media_id"]
    assert (
        db.execute_query("SELECT count(*) FROM media_original_blob_parts").fetchone()[0]
        > 2
    )
    path.unlink()
    db.close_connection()
    db = MediaDatabase(str(database), "device")
    original = original_for(db, db.get_media_by_id(media_id)["uuid"])
    with open_original(db, original) as owned:
        assert owned.read() == raw
    db.soft_delete_media(media_id)
    assert (
        db.execute_query("SELECT count(*) FROM media_original_blob_parts").fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
async def test_media_original_readiness_preserves_device_scope_and_explicit_enable():
    import json

    import httpx

    from tldw_chatbook.Sync_Interop.media_originals import (
        FEATURE,
        probe_media_originals,
    )
    from tldw_chatbook.tldw_api import TLDWAPIClient

    calls = []
    scope = {"dataset_id": "home", "device_id": "local"}

    def serve(request):
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            assert dict(request.url.params) == scope
        else:
            assert json.loads(request.content) == scope
        return httpx.Response(
            200,
            json={**scope, "feature": FEATURE, "selected": request.method == "POST"},
        )

    api = TLDWAPIClient("https://home.test")
    async with httpx.AsyncClient(
        base_url=api.base_url, transport=httpx.MockTransport(serve)
    ) as api._client:
        assert not await probe_media_originals(api, **scope)
        assert await probe_media_originals(api, **scope, enabling=True)
    assert calls == [
        ("GET", "/api/v1/sync/media/originals/readiness"),
        ("POST", "/api/v1/sync/media/originals/enable"),
    ]
