from uuid import UUID, uuid4

import pytest

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.collections_capture_models import (
    CaptureHighlightDraft,
    CapturePageRequest,
    CaptureSaveRequest,
    ExternalNoteReference,
)
from tldw_chatbook.Library.collections_capture_repository import (
    CollectionsCaptureRepository,
)
from tldw_chatbook.Library.collections_offline_store import CollectionsOfflineStore
from tldw_chatbook.Library.reading_bookmark_owner import (
    ReadingBookmarkHold,
    ReadingBookmarkOwner,
)
from tldw_chatbook.Utils.egress import UrlProvenance


def _record(**updates):
    return {
        "url": "https://example.org/story#chapter",
        "canonical_url": "https://example.org/story",
        "title": "Story",
        "summary": None,
        "note": "  A line.\n  ",
        "status": "read",
        "favorite": True,
        "tags": ["Alpha", "éclair"],
        "published_at": None,
        "read_at": "2025-01-04T12:00:00Z",
        "created_at": "2025-01-01T12:00:00Z",
        **updates,
    }


@pytest.fixture
def library(tmp_path):
    db = LibraryCollectionsDB(tmp_path / "collections.db")
    repo = CollectionsCaptureRepository(db, authority_key="local:test")
    owner = ReadingBookmarkOwner(repo, "home", lambda: None)
    owner.bind()
    yield repo, owner
    db.close()


def _local(repo, **updates):
    return repo.save_capture(
        CaptureSaveRequest(repo.authority_key, "https://example.org/story", **updates)
    ).capture


def test_capture_created_during_scan_keeps_identity_and_requires_fresh_adoption(
    library,
):
    repo, owner = library
    detail = _local(repo, title="Created after local enumeration")
    peer = str(uuid4())
    record = _record(title="Independent home capture")
    assert owner.apply(peer, "home-head", record) == "held"
    owner.remember_review(peer, "home-head", record)
    [before] = owner.reviews()
    assert before["local_id"] == detail.identity.capture_id
    repo.update_capture(
        detail.identity,
        expected_revision=detail.revision,
        changes={"title": "Later edit"},
    )
    repo.update_capture(
        detail.identity,
        expected_revision=repo.get_detail(detail.identity).revision,
        changes={"title": detail.title},
    )
    with pytest.raises(ReadingBookmarkHold):
        owner.resolve(peer, "home-head", before["witness"], "home")
    owner.remember_review(peer, "home-head", record)
    [after] = owner.reviews()
    owner.resolve(peer, "home-head", after["witness"], "local")
    sending = owner.outgoing(detail.identity.capture_id)
    assert (sending["id"], sending["expected_head"], sending["record"]["title"]) == (
        peer,
        "home-head",
        detail.title,
    )


def test_reader_search_and_outgoing_receipt_survive_restart_and_intervening_edit(
    library,
):
    repo, owner = library
    # The first request is durable even if the HTTP response is lost and the
    # user has already edited the bookmark again.
    detail = _local(repo, title="First", tags=("local",), freeform_note=" \n ")
    local_id = detail.identity.capture_id
    first = owner.outgoing(local_id)
    assert first["expected_head"] is None
    assert first["record"]["note"] == " \n "
    assert str(UUID(first["id"])) == first["id"]
    repo.update_capture(
        detail.identity, expected_revision=detail.revision, changes={"title": "Second"}
    )
    repo.db.close()
    retry = ReadingBookmarkOwner(repo, "home", lambda: None)
    retry.bind()
    assert retry.outgoing(local_id) == first
    retry.acknowledge(first, "head-one")
    retry.acknowledge(first, "head-one")
    second = retry.outgoing(local_id)
    assert second["expected_head"] == "head-one"
    assert second["mutation_id"] != first["mutation_id"]
    assert second["record"]["title"] == "Second"
    retry.acknowledge(second, "head-two")
    assert retry.outgoing(local_id) is None
    assert retry.apply(first["id"], "head-one", first["record"]) == "held"
    assert (
        repo.list_page(CapturePageRequest(repo.authority_key, search="Second")).total
        == 1
    )
    with pytest.raises(ReadingBookmarkHold) as refused:
        retry.acknowledge(
            {**second, "record": {**second["record"], "title": "Changed"}}, "head-two"
        )
    assert refused.value.portable_id == second["id"]
    assert second["id"] not in str(refused.value)
    with pytest.raises(ValueError, match="reading_binding_changed"):
        ReadingBookmarkOwner(repo, "other-home", lambda: None).bind()


def test_remote_projection_preserves_native_reader_children_and_url_authority(
    library, tmp_path
):
    repo, owner = library
    uid = str(uuid4())
    record = _record()
    assert owner.apply(uid, "first", record) == "applied"
    page = repo.list_page(CapturePageRequest(repo.authority_key, search="Story"))
    assert page.total == 1
    identity = page.items[0].identity
    assert owner.local_page("", 1) == [identity.capture_id]
    detail = repo.get_detail(identity)
    assert detail.freeform_note == record["note"]
    assert detail.read_at == record["read_at"]
    assert detail.url_provenance is UrlProvenance.UNKNOWN
    assert detail.processing_state == "ready"
    assert owner.outgoing(identity.capture_id) is None
    richer = repo.update_capture(
        identity,
        expected_revision=detail.revision,
        changes={"text_content": "readable original"},
    )
    repo.save_highlight(
        identity, CaptureHighlightDraft("quote", note="private highlight")
    )
    repo.link_note(
        identity, ExternalNoteReference(repo.authority_key, "private-note-id")
    )
    repo.create_saved_search(
        "collection search", CapturePageRequest(repo.authority_key, tags=("Alpha",))
    )
    store = CollectionsOfflineStore(
        repo, data_root=tmp_path, authority_fingerprint="0123456789abcdef"
    )
    store.save_copy(identity, b"kept local bytes", "text/plain")
    assert owner.outgoing(identity.capture_id) is None
    later = {
        **record,
        "tags": ["Beta"],
        "note": "",
        "status": "archived",
        "favorite": False,
    }
    assert owner.apply(uid, "second", later) == "applied"
    assert owner.apply(uid, "second", later) == "unchanged"
    assert owner.apply(uid, "second", {**later, "title": "Changed"}) == "held"
    final = repo.get_detail(identity)
    assert final.text_content == richer.text_content
    assert (final.freeform_note, final.status, final.favorite, final.tags) == (
        "",
        "archived",
        False,
        ("Beta",),
    )
    assert repo.list_highlights(identity).items[0].quote == "quote"
    assert (
        repo.list_note_links(identity).items[0].note_reference.note_id
        == "private-note-id"
    )
    assert repo.list_saved_searches(page=1).total == 1
    assert store.open_copy(identity) == b"kept local bytes"
    counts = owner.local_only_counts()
    assert all(
        counts[key] == 1
        for key in (
            "readable_content",
            "highlights",
            "linked_notes",
            "offline_copies",
            "saved_searches",
        )
    )


def test_collisions_local_edits_and_tombstones_never_replace_native_content(library):
    repo, owner = library
    local = _local(repo, title="Private")
    uid = str(uuid4())
    assert owner.apply(uid, "same-url", _record()) == "held"
    identity = local.identity
    request = owner.outgoing(identity.capture_id)
    assert owner.apply(request["id"], "pending", _record()) == "held"
    owner.acknowledge(request, "local-sent")
    repo.update_capture(
        identity,
        expected_revision=local.revision,
        changes={"title": "A later local edit"},
    )
    assert owner.apply(request["id"], "remote-edited", _record()) == "held"
    assert owner.apply(request["id"], "removed", None) == "held"
    assert repo.get_detail(identity).title == "A later local edit"
    with pytest.raises(ReadingBookmarkHold) as refused:
        owner.outgoing(identity.capture_id)
    assert refused.value.portable_id == request["id"]
    assert owner.apply(request["id"], "local-sent", request["record"]) == "held"
    assert owner.apply(request["id"], "remote-edited", _record()) == "held"


def test_unseen_remote_tombstone_and_native_id_reuse_never_restore_an_item(library):
    repo, owner = library
    uid = str(uuid4())
    assert owner.apply(uid, "removed", None) == "unchanged"
    assert owner.apply(uid, "old", _record()) == "held"
    assert repo.list_page(CapturePageRequest(repo.authority_key)).total == 0

    local = _local(repo, title="Original")
    request = owner.outgoing(local.identity.capture_id)
    owner.acknowledge(request, "original")
    with repo.db.transaction() as conn:
        conn.execute(
            "DELETE FROM collection_capture_items WHERE authority_key=? AND capture_id=?",
            (repo.authority_key, local.identity.capture_id),
        )
    assert local.identity.capture_id in owner.local_page("", 10)
    with pytest.raises(ReadingBookmarkHold) as refused:
        owner.outgoing(local.identity.capture_id)
    assert refused.value.portable_id == request["id"]
    new = _local(repo, title="Reimported")
    with repo.db.transaction() as conn:
        conn.execute(
            "UPDATE collection_capture_items SET capture_id=? WHERE authority_key=? AND capture_id=?",
            (local.identity.capture_id, repo.authority_key, new.identity.capture_id),
        )
    assert owner.apply(request["id"], "new-body", _record()) == "held"
    assert repo.get_detail(local.identity).title == "Reimported"


def test_pin_failure_rolls_back_native_writes_tags_receipt_and_frozen_ack(library):
    repo, owner = library
    uid = str(uuid4())

    def fail_on_commit():
        checks = iter((True, False))

        def check():
            if not next(checks):
                raise RuntimeError("selected source changed")

        return ReadingBookmarkOwner(repo, "home", check)

    with pytest.raises(RuntimeError, match="selected source changed"):
        fail_on_commit().apply(uid, "first", _record())
    assert repo.list_page(CapturePageRequest(repo.authority_key)).total == 0
    assert owner.local_page("") == []
    assert owner.apply(uid, "first", _record()) == "applied"
    identity = repo.list_page(CapturePageRequest(repo.authority_key)).items[0].identity
    detail = repo.get_detail(identity)
    repo.update_capture(
        identity, expected_revision=detail.revision, changes={"title": "Changed"}
    )
    request = owner.outgoing(identity.capture_id)
    with pytest.raises(RuntimeError, match="selected source changed"):
        fail_on_commit().acknowledge(request, "second")
    assert owner.outgoing(identity.capture_id) == request
    owner.acknowledge(request, "second")
    assert owner.outgoing(identity.capture_id) is None


def test_first_link_id_and_shared_tag_collisions_preserve_all_native_owners(library):
    repo, owner = library
    local = _local(repo, title="Existing", tags=("Alpha",))
    existing_uid = str(UUID(local.identity.capture_id.removeprefix("capture-")))
    assert owner.apply(existing_uid, "head", _record()) == "held"
    uid = str(uuid4())
    other = _record(
        url="https://example.org/other",
        canonical_url="https://example.org/other",
        tags=["ALPHA"],
    )
    assert owner.apply(uid, "tag-collision", other) == "held"
    assert owner.local_page("") == [local.identity.capture_id]
    assert repo.get_detail(local.identity).tags == ("Alpha",)
    corrected = {**other, "tags": ["Alpha"]}
    assert owner.apply(uid, "corrected", corrected) == "applied"
    other_owner = CollectionsCaptureRepository(repo.db, authority_key="other-authority")
    assert (
        other_owner.list_page(CapturePageRequest(other_owner.authority_key)).total == 0
    )


def test_remote_url_cannot_retarget_queued_or_claimed_native_extraction(library):
    repo, owner = library
    local = _local(repo, title="Local URL", url_provenance=UrlProvenance.USER_ENTERED)
    request = owner.outgoing(local.identity.capture_id)
    owner.acknowledge(request, "first")
    replacement = {**request["record"], "url": "https://other.example/remote"}
    assert owner.apply(request["id"], "second", replacement) == "held"
    claimed = repo.claim_extraction(local.identity, owner_token="local-worker")
    assert claimed.submitted_url == local.submitted_url
    assert owner.apply(request["id"], "second", replacement) == "held"
    repo.complete_extraction(
        local.identity, owner_token="local-worker", result={"content": "extracted"}
    )
    assert owner.apply(request["id"], "second", replacement) == "applied"
    applied = repo.get_detail(local.identity)
    assert applied.url_provenance is UrlProvenance.UNKNOWN
    assert applied.text_content == "extracted"


def test_unrepresentable_local_holds_only_identify_already_mapped_bookmarks(library):
    repo, owner = library
    item = _local(repo, published_at="not an ISO timestamp")
    local_id = item.identity.capture_id
    with pytest.raises(ReadingBookmarkHold) as new:
        owner.outgoing(local_id)
    assert new.value.portable_id is None
    valid = repo.update_capture(
        item.identity, expected_revision=item.revision, changes={"published_at": None}
    )
    request = owner.outgoing(local_id)
    owner.acknowledge(request, "first")
    repo.update_capture(
        item.identity,
        expected_revision=valid.revision,
        changes={"published_at": "unknown"},
    )
    with pytest.raises(ReadingBookmarkHold) as mapped:
        owner.outgoing(local_id)
    assert mapped.value.portable_id == request["id"]


def test_binding_preflight_is_read_only_for_free_current_and_other_homes(library):
    repo, bound = library
    unused = CollectionsCaptureRepository(repo.db, authority_key="local:other")
    with repo.db.connection() as conn:
        before = conn.total_changes
        assert bound.can_bind()
        assert not ReadingBookmarkOwner(repo, "different", lambda: None).can_bind()
        for candidate in ("first", "second"):
            assert ReadingBookmarkOwner(unused, candidate, lambda: None).can_bind()
        assert conn.total_changes == before
        assert (
            conn.execute("SELECT COUNT(*) FROM reading_bookmark_bindings").fetchone()[0]
            == 1
        )
