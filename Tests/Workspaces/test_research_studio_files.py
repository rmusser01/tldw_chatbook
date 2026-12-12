"""Studio originals remain private, versioned and independent of text-only sync."""

from hashlib import sha256
from io import BytesIO
import sqlite3
import wave

import pytest

from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold
from tldw_chatbook.Workspaces.research_studio_sync import ResearchStudioSync

from .test_research_studio_sync import device, ident, parent, removed, snapshot


def audio(sample=0, *, frames=800):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 1, 8000, 0, "NONE", ""))
        stream.writeframes(bytes([sample]) * frames)
    return buffer.getvalue()


def overview(workspace, sample=0, **edits):
    data = audio(sample)
    file = dict(
        display_name="field.wav",
        mime_type="audio/wav",
        size_bytes=len(data),
        sha256=sha256(data).hexdigest(),
    )
    return dict(
        snapshot(
            workspace, artifact_type="audio_overview", content="", file=file, **edits
        ),
        v=2,
    )


def save(store, native):
    return store.create(
        native,
        title="Field notes",
        content="",
        artifact_type="audio_overview",
        file_name="field.wav",
        file_bytes=audio(),
    )


def files_owner(text, key="studio-files"):
    return ResearchStudioSync(
        text.registry,
        text.binding,
        text.selection_key,
        text.check,
        workspace_key=text.workspace.selection_key,
        files_key=key,
    )


def test_studio_file_version_and_scope_survive_reopen(tmp_path):
    with device(tmp_path) as (sync, store):
        for wid in ("one", "two"):
            sync.registry.create_workspace(workspace_id=wid, name=wid)
        item = save(store, "one")
        assert item.file == overview(ident())["artifact"]["file"]
        assert store.read_file("one", item.id, expected_version=1) == audio()
        for wid, version in (("two", 1), ("one", True), ("one", 2)):
            with pytest.raises(ValueError):
                store.read_file(wid, item.id, expected_version=version)
        for edits in (
            dict(file_name="new.wav"),
            dict(file_bytes=audio(2)),
            dict(file_name="new.wav", file_bytes=b"not audio"),
            dict(file=item.file),
        ):
            with pytest.raises(ValueError):
                store.update("one", item.id, expected_version=1, **edits)
        changed = store.update(
            "one", item.id, expected_version=1, file_name="new.wav", file_bytes=audio(2)
        )
        edited = store.update("one", item.id, expected_version=2, title="New")
        assert edited.file == changed.file and edited.file["display_name"] == "new.wav"
    with device(tmp_path) as (sync, store):
        assert store.get("one", item.id) == edited
        assert store.list("one") == ((edited,), 1)
        assert store.read_file("one", item.id, expected_version=3) == audio(2)
        with pytest.raises(ValueError):
            store.read_file("one", item.id, expected_version=1)
        store.delete("one", item.id, expected_version=3)
        with pytest.raises(ValueError):
            store.read_file("one", item.id, expected_version=4)
        with sync.db.connection() as conn:
            assert not conn.execute(
                "SELECT 1 FROM research_studio_file_bytes"
            ).fetchone()


def test_studio_files_consent_retry_after_edit_removal_and_restart(tmp_path):
    workspace = ident()
    with device(tmp_path) as (text, store):
        native = parent(text, workspace)
        item = save(store, native)
        sync = files_owner(text)
        assert not sync.can_bind()
        with pytest.raises(ValueError):
            sync.select()
        text.select()
        assert sync.can_bind() and not sync.selected()
        with pytest.raises(ValueError):
            sync.local_page("")
        sync.select()
        assert not files_owner(text, key="elsewhere").selected()
        (uid,) = sync.local_page("")
        assert not text.local_page("")
        first = sync.outgoing(uid)
        assert first["record"] == overview(workspace)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing_files(dict(first, mutation_id=ident()))
        with pytest.raises(ValueError):
            text.outgoing_files(first)
        with pytest.raises(ValueError):
            text.acknowledge(first, "a")
        store.update(
            native,
            item.id,
            expected_version=1,
            file_name="field.wav",
            file_bytes=audio(1),
        )
    with device(tmp_path) as (text, store):
        sync = files_owner(text)
        assert text.outgoing(uid) is None
        assert sync.outgoing(uid) == first
        assert sync.outgoing_files(first) == audio()
        sync.acknowledge(first, "a")
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing_files(first)
        second = sync.outgoing(uid)
        assert second["record"] == dict(
            overview(workspace, 1), history=[first["record"]["artifact"]]
        )
        store.delete(native, item.id, expected_version=2)
        assert sync.outgoing_files(second) == audio(1)
        sync.rejected(first)
        assert sync.outgoing_files(second) == audio(1)
        sync.rejected(second)
        with sync.db.connection() as conn:
            assert not conn.execute(
                "SELECT 1 FROM research_studio_file_bytes"
            ).fetchone()
        deletion = sync.outgoing(uid)
        assert deletion["record"] == dict(removed(workspace), v=2)
        sync.acknowledge(deletion, "deleted")
        assert sync.outgoing(uid) is None
        assert text.local_page("") == [] and text.review_missing(set()) == set()
        assert text.acknowledged_head(uid) is None
        assert sync.acknowledged_head(uid) == "deleted"
        assert (
            sync.apply(
                uid,
                "restored",
                overview(workspace),
                files=audio(),
                lineage=("deleted", True),
            )
            == "held"
        )
        assert not text.reviews()
        assert store.list(native) == ((), 0)


def test_file_and_text_revisions_cannot_reuse_the_other_identity(tmp_path):
    workspace, plain, extended = ident(), ident(), ident()
    with device(tmp_path, workspace) as (text, store):
        native = text.registry.list_workspaces()[0].workspace_id
        sync = files_owner(text)
        sync.select()
        assert sync.apply(plain, "text", snapshot(workspace)) == "applied"
        assert (
            sync.apply(extended, "file", overview(workspace), files=audio())
            == "applied"
        )
        assert text.local_page("") == [plain]
        assert sync.local_page("") == sorted([plain, extended])
        with pytest.raises(ReadingBookmarkHold):
            text.apply(extended, "erase", removed(workspace))
        with pytest.raises(ReadingBookmarkHold):
            sync.apply(plain, "erase", dict(removed(workspace), v=2))
        assert store.list(native)[1] == 2
        assert sync.acknowledged_head(extended) == "file"
        assert text.acknowledged_head(plain) == "text"
        assert not sync.reviews()


def test_conditional_install_and_review_verify_original_before_receipt(tmp_path):
    workspace, uid = ident(), ident()
    with device(tmp_path, workspace) as (text, store):
        native = text.registry.list_workspaces()[0].workspace_id
        sync = files_owner(text)
        sync.select()
        incoming = overview(workspace)
        with pytest.raises(ValueError):
            text.apply(uid, "one", incoming, files=audio())
        for invalid in (None, audio(10)):
            with pytest.raises(ReadingBookmarkHold):
                sync.apply(uid, "one", incoming, files=invalid)
            assert store.list(native) == ((), 0)
            assert sync.acknowledged_head(uid) is None
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER refuse BEFORE INSERT ON studio_sync_receipts
                         BEGIN SELECT RAISE(ABORT,'test rollback'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="test rollback"):
            sync.apply(uid, "one", incoming, files=audio())
        with sync.db.transaction() as conn:
            conn.execute("DROP TRIGGER refuse")
            assert not conn.execute(
                "SELECT 1 FROM research_studio_file_bytes"
            ).fetchone()
        assert store.list(native) == ((), 0)
        assert sync.apply(uid, "one", incoming, files=audio()) == "applied"
        assert sync.apply(uid, "one", incoming) == "unchanged"
        assert sync.outgoing(uid) is None
        (saved,) = store.list(native)[0]
        store.update(native, saved.id, expected_version=1, title="Local")
        changed = dict(overview(workspace, 1), history=[incoming["artifact"]])
        versions = {sha256(body).hexdigest(): body for body in (audio(), audio(1))}
        assert (
            sync.apply(uid, "two", changed, files=versions, lineage=("one", True))
            == "held"
        )
        assert text.review_missing(set()) == set() and not text.reviews()
        (review,) = sync.reviews()
        assert review["actionable"]
        assert text.resolve(uid, "two", review["witness"], "home") == "held"
        with pytest.raises(ReadingBookmarkHold):
            sync.resolve(uid, "two", review["witness"], "home", files=audio())
        assert store.read_file(native, saved.id, expected_version=2) == audio()
        assert (
            sync.resolve(uid, "two", review["witness"], "home", files=versions)
            == "applied"
        )
        assert store.read_file(native, saved.id, expected_version=3) == audio(1)
        store.update(native, saved.id, expected_version=3, title="Local")
        deletion = dict(removed(workspace), v=2)
        assert sync.apply(uid, "gone", deletion, lineage=("two", True)) == "held"
        assert (
            sync.resolve(uid, "gone", sync.reviews()[0]["witness"], "local")
            == "applied"
        )
        (copy,) = store.list(native)[0]
        assert copy.id != saved.id and copy.title == "Local"
        assert store.read_file(native, copy.id, expected_version=1) == audio(1)
        timeline = store.versions(native, copy.id, expected_version=1)
        assert [v.file for v in timeline] == [
            incoming["artifact"]["file"],
            changed["artifact"]["file"],
            changed["artifact"]["file"],
        ]
        store.restore_version(native, copy.id, 1, expected_version=1)
        assert store.read_file(native, copy.id, expected_version=2) == audio()
        assert sync.outgoing(uid) is None and not text.local_page("")
        assert sync.apply(ident(), "deleted-first", deletion) == "applied"
        assert text.review_missing(set()) == set()


def test_multi_part_recovery_keeps_the_current_and_staged_versions(
    tmp_path, monkeypatch
):
    from threading import Event

    from Tests.Backup_Recovery.test_operational_owners import (
        application_authority,
        operational_adapter,
    )
    from tldw_chatbook.Backup_Recovery.models import StorageItem
    from tldw_chatbook.Backup_Recovery.sqlite_validation import validate_candidate

    with device(tmp_path, ident()) as (text, store):
        native = text.registry.list_workspaces()[0].workspace_id
        sync = files_owner(text)
        sync.select()
        saved = save(store, native)
        (uid,) = sync.local_page("")
        staged = sync.outgoing(uid)
        original = audio(2, frames=1024 * 1024)
        with sync.db.transaction() as conn:
            conn.execute("""CREATE TRIGGER refuse BEFORE INSERT ON research_studio_file_bytes
                         WHEN NEW.position=1 BEGIN SELECT RAISE(ABORT,'chunk failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="chunk failure"):
            store.update(
                native,
                saved.id,
                expected_version=1,
                file_name="new.wav",
                file_bytes=original,
            )
        assert store.read_file(native, saved.id, expected_version=1) == audio()
        with sync.db.transaction() as conn:
            conn.execute("DROP TRIGGER refuse")
        store.update(
            native,
            saved.id,
            expected_version=1,
            file_name="new.wav",
            file_bytes=original,
        )
    source = tmp_path / "workspaces.sqlite"
    adapter = operational_adapter("workspaces")
    authority = application_authority(tmp_path, source, monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    candidate = stage / source.name
    item = StorageItem(
        adapter.owner_id, "profile:fixture:" + adapter.owner_id, source, "included", ()
    )
    with authority.maintenance(("core", "bootstrap.unbound"), 1) as session:
        with session.capture_scope((source,), stage):
            adapter.capture(item, candidate, Event())
    assert validate_candidate(adapter, candidate, Event(), migrate=True) == ()
    # Enroll the detached copy in a separate test profile before opening it.
    application_authority(stage, candidate, monkeypatch)
    with device(stage) as (text, store):
        sync = files_owner(text)
        assert sync.outgoing(uid) == staged and sync.outgoing_files(staged) == audio()
        assert store.read_file(native, saved.id, expected_version=2) == original
        sync.acknowledge(staged, "first")
        with sync.db.transaction() as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM research_studio_file_bytes"
                ).fetchone()[0]
                == 4  # Three current chunks plus the previous version.
            )
            conn.execute("DELETE FROM research_studio_file_bytes WHERE position=1")
        with pytest.raises(ValueError):
            store.read_file(native, saved.id, expected_version=2)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing(uid)
        # A new save cannot silently retire corrupt history. Repair the
        # damaged original first, then a different recording can replace it.
        with pytest.raises(ValueError):
            store.update(
                native,
                saved.id,
                expected_version=2,
                file_name="repair.wav",
                file_bytes=audio(3),
            )
        current = store.get(native, saved.id)
        store.update(
            native,
            saved.id,
            expected_version=2,
            file_name=current.file["display_name"],
            file_bytes=original,
        )
        store.update(
            native,
            saved.id,
            expected_version=3,
            file_name="repair.wav",
            file_bytes=audio(3),
        )
        assert sync.outgoing_files(sync.outgoing(uid)) == audio(3)


def test_studio_file_exchange_uses_only_acknowledged_source_associations(tmp_path):
    from Tests.Workspaces.test_research_source_sync import (
        admit_media,
        device as source_device,
        enroll,
    )
    from tldw_chatbook.Workspaces.research_studio import ResearchStudioStore

    workspace, uid, media = ident(), ident(), ident()
    with source_device(tmp_path) as sources:
        native = enroll(sources, workspace)
        text = ResearchStudioSync(
            sources.registry,
            "owner",
            "studio",
            lambda: None,
            workspace_key="workspace-installation",
        )
        text.select()
        sync = files_owner(text)
        sync.select()
        store = ResearchStudioStore(sync.registry)
        refs = [dict(id=ident(), media_id=media)]
        record = overview(workspace, source_ids=refs, data=dict(sourceMediaIds=[media]))
        assert sync.apply(uid, "one", record, files=audio()) == "held"
        assert not text.reviews() and not text.review_missing(set())
        assert not store.list(native)[0]
        target = admit_media(sources.media_db, media)
        sources.apply(workspace, "linked", dict(v=1, sources=refs, selection=None))
        assert sync.apply(uid, "one", record, files=audio()) == "applied"
        (item,) = store.list(native)[0]
        assert item.data["sourceMediaIds"] == [int(target)]
        assert item.source_ids == (
            sources.registry.list_workspace_source_memberships(native)[0][
                0
            ].membership_id,
        )
        store.update(native, item.id, expected_version=1, title="Edited")
        pending = sync.outgoing(uid)
        assert pending["record"] == dict(
            record,
            artifact=dict(record["artifact"], title="Edited"),
            history=[record["artifact"]],
        )
        assert sync.outgoing_files(pending) == audio()
        sources.registry.unlink_membership(native, item_type="media", item_id=target)
        with pytest.raises(ReadingBookmarkHold):
            sync.outgoing_files(pending)
