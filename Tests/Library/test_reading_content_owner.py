"""Native Collections, Notes and Media reads across separately selected content exchanges."""

from contextlib import contextmanager
import hashlib
import json
from uuid import uuid4

import pytest

from Tests.Library.test_reading_bookmark_owner import _record as bookmark
from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_models import (
    CaptureHighlightDraft,
    CapturePageRequest,
    ExternalMediaReference,
    ExternalNoteReference,
)
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.reading_bookmark_owner import ReadingBookmarkOwner
from tldw_chatbook.Library.reading_content_owner import ReadingContentOwner
from tldw_chatbook.Library.reading_content_targets import NativeReadingTargets
from tldw_chatbook.Sync_Interop.reading_contract import ReadingBookmarkHold

WHEN = "2026-12-10T01:23:45.123456Z"


def uid():
    return str(uuid4())


@contextmanager
def library(path, *, selected=True, **kwargs):
    db = LibraryCollectionsDB(path)
    try:
        repo = CollectionsCaptureRepository(db, authority_key="local:reader")
        parent = ReadingBookmarkOwner(repo, "home/account/dataset/epoch", lambda: None)
        parent.bind()
        owner = ReadingContentOwner(parent, "device enrollment", **kwargs)
        if selected:
            owner.enable()
        yield repo, owner
    finally:
        db.close()


def search(name="Survey", query=None):
    return dict(
        v=1,
        kind="saved_search",
        name=name,
        created_at=WHEN,
        query={"v": 1, "text": "tide", "tags": ["Maps"], "favorite": True}
        if query is None
        else query,
    )


def highlight(parent, **changes):
    return (
        dict(
            v=1,
            kind="highlight",
            bookmark=parent,
            quote=" β\r\nécume  ",
            note="  \r\n\t\n 🐚 ",
            color="yellow",
            created_at=WHEN,
            anchor={"strategy": "exact_offset", "start": 3, "end": 14},
            state="active",
        )
        | changes
    )


def test_selected_device_and_binding_are_independent_of_bookmark_enrollment(tmp_path):
    path = tmp_path / "library.db"
    with library(path, selected=False) as (repo, owner):
        assert not owner.selected()
        with pytest.raises(ValueError, match="not_selected"):
            owner.apply(uid(), "head", search())
        owner.enable()
        assert owner.selected()
        assert not ReadingContentOwner(owner.bookmarks, "other enrollment").selected()
        repo.create_saved_search("New", CapturePageRequest(repo.authority_key))
        first = owner.outgoing(owner.local_page("")[0])
    with library(path, selected=False) as (_, reopened):
        assert reopened.selected()
        assert reopened.outgoing(reopened.local_page("")[0]) == first


def test_annotations_are_exact_and_incompatible_offsets_are_detached_in_the_reader(
    tmp_path,
):
    with library(tmp_path / "library.db") as (repo, owner):
        parent, child = uid(), uid()
        record = highlight(parent)
        assert owner.apply(child, "h1", record) == "held"
        assert owner.reviews()[0]["reason"] == "missing_bookmark"
        assert owner.bookmarks.apply(parent, "b1", bookmark()) == "applied"
        identity = owner.copy_identity(parent)
        info = repo.get_detail(identity)
        repo.update_capture(
            identity,
            expected_revision=info.revision,
            changes={"text_content": "A different article"},
        )
        owner.retry_pending()
        seen = repo.list_highlights(identity).items[0]
        assert (
            seen.quote,
            seen.note,
            seen.color,
            seen.created_at,
            json.loads(seen.anchor_json),
            seen.detached,
        ) == (
            record["quote"],
            record["note"],
            record["color"],
            WHEN,
            record["anchor"],
            True,
        )
        assert owner.reviews() == []
        assert owner.outgoing(owner.local_page("")[0]) is None
        local = repo.save_highlight(
            identity,
            CaptureHighlightDraft("  exact local quote  ", note="", color="green"),
        )
        request = owner.outgoing("highlight:" + local.highlight_id)
        assert request["record"]["quote"] == "  exact local quote  "
        assert request["record"]["note"] == ""
        assert request["record"]["color"] == "green"
        assert request["record"]["anchor"] is None

        # An active offset with an inferred end is visible until the native text changes.
        anchored = highlight(
            parent, quote="different", anchor={"strategy": "exact_offset", "start": 2}
        )
        marker = uid()
        assert owner.apply(marker, "h2", anchored) == "applied"
        mark = next(
            h for h in repo.list_highlights(identity).items if h.quote == "different"
        )
        assert not mark.detached
        repo.update_capture(
            identity,
            expected_revision=repo.get_detail(identity).revision,
            changes={"text_content": "Changed after installation"},
        )
        assert next(
            h
            for h in repo.list_highlights(identity).items
            if h.highlight_id == mark.highlight_id
        ).detached
        change = owner.outgoing("highlight:" + mark.highlight_id)
        assert change["record"] == {**anchored, "state": "detached"}


def test_future_definitions_survive_restart_without_replacing_ordinary_readable_content(
    tmp_path,
):
    path = tmp_path / "library.db"
    parent, mark_id, search_id = uid(), uid(), uid()
    future_anchor = highlight(
        parent, anchor={"strategy": "epub_ranges_v9", "sections": [0, {"future": True}]}
    )
    future = search(
        query={"v": 1, "tags": ["Maps"], "nested_filter": [{"future": {"x": "  é "}}]}
    )
    with library(path) as (repo, owner):
        assert owner.bookmarks.apply(parent, "b", bookmark()) == "applied"
        assert owner.apply(mark_id, "a1", highlight(parent)) == "applied"
        assert owner.apply(mark_id, "a2", future_anchor) == "held"
        assert owner.apply(search_id, "s1", future) == "held"
    with library(path, selected=False) as (repo, owner):
        assert {r["id"]: r["record"] for r in owner.reviews()} == {
            mark_id: future_anchor,
            search_id: future,
        }
        assert all(not r["actionable"] for r in owner.reviews())
        assert (
            json.loads(
                repo.list_highlights(owner.copy_identity(parent)).items[0].anchor_json
            )["strategy"]
            == "exact_offset"
        )
        assert repo.list_saved_searches(page=1).total == 0


def test_saved_search_executes_and_retry_preserves_spelling_and_concurrent_editor_changes(
    tmp_path,
):
    path = tmp_path / "library.db"
    sid, parent = uid(), uid()
    record = search(
        query={
            "v": 1,
            "tags": ["Maps"],
            "status": "saved",
            "favorite": True,
            "domain": "example.org",
            "sort": "created_desc",
        }
    )
    with library(path) as (repo, owner):
        assert (
            owner.bookmarks.apply(parent, "b", bookmark(status="saved", tags=["Maps"]))
            == "applied"
        )
        assert owner.apply(sid, "s1", record) == "applied"
        item = repo.list_saved_searches(page=1).items[0]
        assert repo.list_page(item.request).items[0].identity == owner.copy_identity(
            parent
        )
        key = "saved_search:" + item.search_id
        assert owner.outgoing(key) is None
        item = repo.update_saved_search(
            item.search_id,
            name="Editor 1",
            request=item.request,
            expected_revision=item.revision,
        )
        first = owner.outgoing(key)
        assert first["record"] == {**record, "name": "Editor 1"}
        repo.update_saved_search(
            item.search_id,
            name="Editor 2",
            request=item.request,
            expected_revision=item.revision,
        )
    with library(path) as (repo, owner):
        assert owner.outgoing(key) == first
        owner.acknowledge(first, "s2")
        owner.acknowledge(first, "s2")
        second = owner.outgoing(key)
        assert (second["record"], second["expected_head"]) == (
            {**record, "name": "Editor 2"},
            "s2",
        )
        with pytest.raises(ReadingBookmarkHold):
            owner.acknowledge(second, "s2")
        remote = {**record, "name": "Home edit"}
        assert owner.apply(sid, "s3", remote) == "held"
        (review,) = owner.reviews()
        assert review["actionable"] and review["local"] == second["record"]
        item = repo.list_saved_searches(page=1).items[0]
        repo.update_saved_search(
            item.search_id,
            name="Later local",
            request=item.request,
            expected_revision=item.revision,
        )
        assert owner.resolve(sid, "s3", review["witness"], "home") == "held"
        assert owner.apply(sid, "s4", {**remote, "name": "Later remote"}) == "held"
        (current,) = owner.reviews()
        assert current["local"]["name"] == "Later local"
        assert owner.resolve(sid, "s3", review["witness"], "home") == "held"
        assert owner.resolve(sid, "s4", current["witness"], "local") == "applied"
        next_write = owner.outgoing(key)
        assert next_write["expected_head"] == "s4"
        assert next_write["record"] == {**record, "name": "Later local"}


def test_populated_search_requires_explicit_adoption_and_preserves_local_removal(
    tmp_path,
):
    with library(tmp_path / "library.db") as (repo, owner):
        local = repo.create_saved_search(
            "Survey", CapturePageRequest(repo.authority_key, search="private")
        )
        pending = owner.outgoing("saved_search:" + local.search_id)
        sid = uid()
        assert owner.apply(sid, "s1", search()) == "held"
        (review,) = owner.reviews()
        assert review["actionable"] and review["local"]["query"]["text"] == "private"
        assert owner.resolve(sid, "s1", review["witness"], "home") == "applied"
        with pytest.raises(ReadingBookmarkHold):
            owner.acknowledge(pending, "unexpected")
        [adopted] = repo.list_saved_searches(page=1).items
        assert adopted.search_id == local.search_id and adopted.request.search == "tide"
        assert owner.outgoing("saved_search:" + local.search_id) is None
        repo.delete_saved_search(adopted.search_id, expected_revision=adopted.revision)
        assert owner.outgoing("saved_search:" + local.search_id) is None
        assert owner.apply(sid, "s1", search()) == "held"
        assert owner.apply(sid, "s2", search(name="Updated in home")) == "held"
        assert repo.list_saved_searches(page=1).total == 0


@pytest.mark.bootstrap_profile
def test_local_note_and_media_dependencies_are_scoped_and_reconcile_after_restart(
    tmp_path, monkeypatch
):
    from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Sync_Interop import media_originals

    db = CharactersRAGDB(tmp_path / "notes.db", client_id="device")
    media = MediaDatabase(str(tmp_path / "media.db"), "device")
    try:
        targets = NativeReadingTargets(
            db,
            media,
            server="home",
            principal="alice",
            dataset="ds",
            note_authority="local:reader",
            media_authority="local:reader",
        )
        other = NativeReadingTargets(
            db,
            media,
            server="home",
            principal="bob",
            dataset="ds",
            note_authority="local:reader",
            media_authority="local:reader",
        )
        media_id, media_obj, _ = media.add_media_with_keywords(
            url="https://example.com/target",
            title="Article",
            media_type="document",
            content="local",
        )
        parent, nid, mid = uid(), uid(), uid()
        note = dict(
            v=1,
            kind="note_link",
            bookmark=parent,
            target={"domain": "notes.note", "object": "note-1"},
            created_at=WHEN,
        )
        provenance = dict(
            v=1,
            kind="media_source",
            bookmark=parent,
            target={"domain": "media.item", "object": media_obj},
            created_at=WHEN,
        )
        path = tmp_path / "library.db"
        with library(path, targets=targets) as (_, owner):
            assert owner.bookmarks.apply(parent, "b", bookmark()) == "applied"
            assert owner.apply(nid, "n1", note) == "held"
            assert owner.apply(mid, "m1", provenance) == "held"
            assert db.get_note_by_id("note-1") is None
            assert {r["reason"] for r in owner.reviews()} == {"missing_target"}
        assert replica(db).apply_note_envelope(envelope())["status"] == "applied"
        media_originals._bind(media, targets.media_scope, lambda: None)
        with media.transaction() as conn:
            media_originals._receipt(conn, media_obj, 1, "media head")
        with library(path, targets=other) as (repo, owner):
            owner.retry_pending()
            assert repo.list_note_links(owner.copy_identity(parent)).total == 0
            assert repo.get_detail(owner.copy_identity(parent)).media_reference is None
            assert len(owner.reviews()) == 2
        from tldw_chatbook.Backup_Recovery import activation

        ordinary_scope = activation.execution_scope

        @contextmanager
        def paused_notes(owners, path):
            if owners == ("db.chachanotes.primary",):
                yield False
            else:
                with ordinary_scope(owners, path) as allowed:
                    yield allowed

        with (
            monkeypatch.context() as patch,
            library(path, targets=targets) as (repo, owner),
        ):
            patch.setattr(activation, "execution_scope", paused_notes)
            owner.retry_pending()
            assert [r["id"] for r in owner.reviews()] == [nid]
            assert repo.get_detail(
                owner.copy_identity(parent)
            ).media_reference.item_id == str(media_id)
        with library(path, targets=targets) as (repo, owner):
            owner.retry_pending()
            assert owner.reviews() == []
            identity = owner.copy_identity(parent)
            (link,) = repo.list_note_links(identity).items
            assert (link.note_reference.note_id, link.created_at) == ("note-1", WHEN)
            assert repo.get_detail(identity).media_reference.item_id == str(media_id)
            assert all(owner.outgoing(key) is None for key in owner.local_page(""))
            assert (
                owner.bookmarks.apply(
                    parent, "changed-date", bookmark(created_at="2026-12-09")
                )
                == "applied"
            )
            assert owner.outgoing("media_source:" + identity.capture_id) is None
            bad = repo.link_note(
                identity, ExternalNoteReference("other-authority", "note-1")
            )
            with pytest.raises(ReadingBookmarkHold, match="missing_target"):
                owner.outgoing("note_link:" + bad.link_id)
            assert targets.local("notes.note", "note-1") == ("local:reader", "note-1")
            assert other.local("media.item", media_obj) is None
            assert media.mark_as_trash(media_id)
            assert targets.local("media.item", media_obj) is None
            assert (
                targets.portable("media.item", repo.authority_key, str(media_id))
                is None
            )
            assert media.restore_from_trash(media_id)
            assert targets.local("media.item", media_obj) == (
                repo.authority_key,
                str(media_id),
            )
            second = uid()
            assert (
                owner.bookmarks.apply(
                    second,
                    "b2",
                    bookmark(
                        url="https://example.com/second",
                        canonical_url="https://example.com/second",
                    ),
                )
                == "applied"
            )
            other_capture = owner.copy_identity(second)
            repo.update_capture(
                other_capture,
                expected_revision=repo.get_detail(other_capture).revision,
                changes={
                    "media_reference": ExternalMediaReference(
                        repo.authority_key, str(media_id)
                    )
                },
            )
            outgoing = owner.outgoing("media_source:" + other_capture.capture_id)
            assert outgoing["record"]["bookmark"] == second
            assert outgoing["record"]["target"] == provenance["target"]
            assert media.mark_as_trash(media_id)
            with pytest.raises(ReadingBookmarkHold, match="missing_target"):
                owner.outgoing("media_source:" + other_capture.capture_id)
            assert media.restore_from_trash(media_id)
            assert (
                owner.outgoing("media_source:" + other_capture.capture_id) == outgoing
            )
            assert owner.bookmarks.apply(second, "home-retired", None) == "held"
            with pytest.raises(ReadingBookmarkHold, match="missing_bookmark"):
                owner.outgoing("media_source:" + other_capture.capture_id)
    finally:
        db.close_connection()
        media.close_connection()


def test_kept_bytes_published_with_receipt_and_read_after_offline_restart(tmp_path):
    from tldw_chatbook.Library.collections_offline_store import CollectionsOfflineStore

    path = tmp_path / "library.db"
    parent, cid = uid(), uid()
    data = b"private bytes\x00\xff"
    desc = dict(
        v=1,
        kind="kept_copy",
        bookmark=parent,
        media_type="application/octet-stream",
        size=len(data),
        digest="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    with library(path) as (repo, enrollment):
        store = CollectionsOfflineStore(
            repo, data_root=tmp_path, authority_fingerprint="0123456789abcdef"
        )
        owner = ReadingContentOwner(
            enrollment.bookmarks, enrollment.selection_key, copy_store=store
        )
        assert owner.bookmarks.apply(parent, "b", bookmark()) == "applied"
        assert owner.apply(cid, "f1", desc) == "needs_bytes"
        assert owner.reviews()[0]["record"] == desc
        identity = owner.copy_identity(parent)
        with store.stage_verified_copy(identity, desc, data) as staged:
            assert owner.apply(cid, "f1", desc, staged_copy=staged) == "applied"
        assert owner.reviews() == []
        assert owner.outgoing("kept_copy:" + identity.capture_id) is None
        assert store.open_copy(identity) == data
        installed = repo.get_detail(identity).offline_copy
        store._path_for_copy(installed).write_bytes(b"corrupt")
        from tldw_chatbook.Library.collections_capture_models import (
            CollectionsCaptureError,
        )

        with pytest.raises(CollectionsCaptureError):
            store.open_copy(identity)
        assert owner.apply(cid, "f1", desc) == "needs_bytes"
        with store.stage_verified_copy(identity, desc, data) as staged:
            assert owner.apply(cid, "f1", desc, staged_copy=staged) == "applied"
        assert repo.get_detail(identity).offline_copy.file_id != installed.file_id
        assert owner.apply(cid, "retired", None) == "held"
    with library(path) as (repo, _):
        store = CollectionsOfflineStore(
            repo, data_root=tmp_path, authority_fingerprint="0123456789abcdef"
        )
        assert store.open_copy(identity) == data
