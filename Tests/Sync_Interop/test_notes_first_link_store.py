"""First-link checkpoints, capture and inventory share the ordinary Notes owner."""

import json
import sqlite3
import subprocess
import sys

import pytest

from Tests.Sync_Interop.test_notes_publication import Transport, publisher, queue
from Tests.Sync_Interop.test_notes_replica_repository import envelope
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture
def db(tmp_path):
    owner = CharactersRAGDB(tmp_path / "library.db", client_id="a")
    yield owner
    owner.close_connection()


def attached(db, client):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore

    writer = publisher(db, client)
    writer.attach_writer(last_server_sequence=0)
    return writer, NotesFirstLinkStore(writer)


def local_phase(store, frontier=0):
    initial = store.bind_server_owner(store.get(), "user-a")
    remote = store.checkpoint(initial, phase="remote", frontier=frontier)
    return store.checkpoint(remote, phase="local", remote_cursor=frontier)


def test_restart_pins_enrollment_filter_and_exact_checkpoint(db):
    client = Transport()
    _, store = attached(db, client)
    first = store.bind_server_owner(store.start("enrollment-1"), "user-a")
    second = store.checkpoint(first, capture_after="n")
    db.close_connection()
    _, reopened = attached(db, client)
    assert reopened.start("enrollment-1") == second
    with pytest.raises(ValueError):
        reopened.checkpoint(first, capture_after="z")
    with pytest.raises(PermissionError):
        reopened.start("enrollment-2")
    assert reopened.get() == second
    client.current = ("other", "alice")
    with pytest.raises(PermissionError):
        reopened.checkpoint(second, phase="remote", frontier=8)


def test_checkpoint_from_another_physical_source_cannot_advance_this_one(db, tmp_path):
    client = Transport()
    _, store = attached(db, client)
    store.start("same-revision")
    other = CharactersRAGDB(tmp_path / "other.db", client_id="a")
    try:
        _, second_store = attached(other, client)
        foreign = second_store.start("same-revision")
        with pytest.raises(ValueError):
            store.checkpoint(foreign, phase="remote", frontier=0)
        assert store.get().phase == "capture"
    finally:
        other.close_connection()


def test_admission_holds_publication_before_the_server_confirms_its_owner(db):
    _, store = attached(db, Transport())
    pending = store.start("r")
    db.add_note("during first profile request", "retain until admitted")
    assert not queue(db)
    with pytest.raises(PermissionError):
        store.checkpoint(pending, phase="remote", frontier=0)
    pinned = store.bind_server_owner(pending, "user-a")
    assert store.bind_server_owner(pinned, "user-a") == pinned
    with pytest.raises(PermissionError):
        store.bind_server_owner(pinned, "another-user")
    assert store.get() == pinned and pinned.server_owner_user_id == "user-a"


@pytest.mark.asyncio
async def test_local_scan_captures_exact_edits_and_offline_writes_behind_cursor(db):
    client = Transport()
    db.add_note("same", "one", note_id="b")
    db.add_note("same", "other object", note_id="y")
    writer, store = attached(db, client)
    store.start("enrollment-1")
    db.update_note("b", {"content": "two"}, expected_version=1)
    assert (
        writer.replica.apply_note_envelope(envelope(object_id="remote"))["status"]
        == "applied"
    )
    assert not queue(db)
    assert await writer.push_next() == "blocked"
    local = local_phase(store, 3)
    page = store.scan_local_page(local, limit=1)
    assert page.phase == "local" and page.local_after == "b"
    assert await writer.push_next() == "blocked"
    peer = CharactersRAGDB(db.db_path_str, client_id="ordinary")
    try:
        peer.add_note("same", "late before b", note_id="a")
        peer.update_note("b", {"content": "three"}, expected_version=2)
        peer.soft_delete_note("b", expected_version=3)
        peer.update_note("y", {"content": "after checkpoint"}, expected_version=1)
        peer.add_note("after initial max", "a new object", note_id="z")
    finally:
        peer.close_connection()
    db.close_connection()
    writer, store = attached(db, client)
    while page.phase == "local" and not page.local_hold:
        page = store.scan_local_page(page, limit=1)
    assert page.phase == "publish"
    captures = [
        (
            i["local_note_id"],
            i["operation"],
            i["local_version"],
            json.loads(i["payload_json"]).get("content"),
        )
        for i in queue(db)
    ]
    assert [i[1:] for i in captures if i[0] == "b"] == [
        ("create", 1, "one"),
        ("edit", 2, "two"),
        ("edit", 3, "three"),
        ("trash", 4, None),
    ]
    assert [i[1:] for i in captures if i[0] == "y"] == [
        ("create", 1, "other object"),
        ("edit", 2, "after checkpoint"),
    ]
    assert {i[0] for i in captures} == {"a", "b", "y", "z"}
    assert await writer.push_next() == "accepted"


def test_finished_catch_up_detects_new_work_on_an_unattached_handle(db):
    client = Transport()
    _, store = attached(db, client)
    store.start("r")
    publish = store.scan_local_page(local_phase(store), limit=5)
    catch = store.checkpoint(
        publish, phase="catch_up", catch_up_frontier=0, inventory_offset=None
    )
    peer = CharactersRAGDB(db.db_path_str, client_id="ordinary")
    try:
        peer.add_note("late", "outside the scanner", note_id="a")
    finally:
        peer.close_connection()
    resumed = store.finish_catch_up(catch)
    assert resumed.phase == "local" and resumed.catch_up_frontier is None
    published = store.scan_local_page(resumed, limit=5)
    assert published.phase == "publish" and len(queue(db)) == 1


def test_secondary_handle_with_switched_credentials_never_journals_foreign_bytes(db):
    client = Transport()
    db.add_note("existing", "original", note_id="b")
    _, store = attached(db, client)
    store.start("r")
    peer = CharactersRAGDB(db.db_path_str, client_id="ordinary")
    try:
        client.current = ("home", "bob")
        peer.add_note("another account", "foreign bytes", note_id="a")
        peer.update_note("b", {"content": "foreign edit"}, expected_version=1)
        client.current = ("home", "alice")
        peer.add_note("same credential", "offline bytes", note_id="c")
    finally:
        peer.close_connection()
    captured = [
        tuple(r)
        for r in db.get_connection().execute(
            "SELECT local_note_id,operation,payload_json FROM note_sync_first_link_changes ORDER BY local_note_id,local_version"
        )
    ]
    assert captured[:3] == [
        ("a", "unverified", "{}"),
        ("b", "unverified", "{}"),
        ("b", "unverified", "{}"),
    ]
    assert json.loads(captured[3][2])["content"] == "offline bytes"
    held = store.scan_local_page(local_phase(store), 10)
    assert held.local_hold == "note_source_unverified" and not queue(db)


def test_cold_process_without_pinned_credentials_retains_only_an_unverified_version(db):
    _, store = attached(db, Transport())
    store.start("r")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB; import sys; "
            "db = CharactersRAGDB(sys.argv[1], client_id='cold'); db.add_note('offline','private bytes'); db.close_connection()",
            db.db_path_str,
        ],
        check=True,
        capture_output=True,
    )
    [change] = db.get_connection().execute(
        "SELECT operation,payload_json FROM note_sync_first_link_changes"
    )
    assert tuple(change) == ("unverified", "{}")
    db.close_connection()
    _, store = attached(db, Transport())
    held = store.scan_local_page(local_phase(store), 10)
    assert held.local_hold == "note_source_unverified" and not queue(db)


def test_private_uncertain_changes_cannot_be_adopted_or_published_through_collision_review(
    db,
):
    from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview

    client = Transport()
    writer, store = attached(db, client)
    store.start("r")
    client.current = ("home", "bob")
    db.add_note("other account", "private bytes", note_id="note-1")
    client.current = ("home", "alice")
    review = NotesCollisionReview(writer, review_allowed=lambda *_: True)
    with pytest.raises(ValueError, match="note_source_unverified"):
        review.open(envelope(), frontier=3)
    with db.transaction(immediate=True) as cur:
        with pytest.raises(ValueError, match="note_source_unverified"):
            writer.stage_local_create(
                cur, local_note_id="note-1", object_id="new", expected_version=1
            )
    assert not queue(db)


def test_copied_checkpoint_cannot_rebind_by_switching_device(db, tmp_path):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from Tests.Sync_Interop.test_notes_replica_repository import replica

    client = Transport()
    _, store = attached(db, client)
    store.start("r")
    db.add_note("interrupted copy", "retain")
    copy = tmp_path / "copied.db"
    destination = sqlite3.connect(copy)
    try:
        db.get_connection().backup(destination)
    finally:
        destination.close()
    clone = CharactersRAGDB(copy, client_id="new")
    try:
        with pytest.raises(PermissionError, match="source reconciliation"):
            publisher(clone, client).attach_writer(last_server_sequence=0)
        new = NotesPublication(
            replica(clone),
            device_id="new",
            client_provider=client,
            publication_allowed=lambda: True,
        )
        new.attach_writer(last_server_sequence=0)
        with pytest.raises(PermissionError):
            NotesFirstLinkStore(new).start("r")
    finally:
        clone.close_connection()


def test_reopening_a_vanished_source_cannot_create_a_replacement_library(db, tmp_path):
    writer, store = attached(db, Transport())
    store.start("r")
    db.close_connection()
    writer.path.rename(tmp_path / "moved.db")
    with pytest.raises((PermissionError, FileNotFoundError)):
        store.get()
    assert not writer.path.exists()


def test_local_page_rollback_when_enrollment_changes_during_commit(db):
    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore

    db.add_note("before link", "must stay local")
    writer, _ = attached(db, Transport())
    current = True

    def check():
        if not current:
            raise PermissionError("enrollment changed")

    def revoke_on_reservation(statement):
        nonlocal current
        if "INSERT INTO note_sync_publish_objects" in statement:
            current = False

    store = NotesFirstLinkStore(writer, check_scope=check)
    store.start("r")
    local = local_phase(store)
    db.get_connection().set_trace_callback(revoke_on_reservation)
    try:
        with pytest.raises(PermissionError):
            store.scan_local_page(local, 10)
    finally:
        db.get_connection().set_trace_callback(None)
    current = True
    assert store.get() == local and not queue(db)


def test_completed_run_reopens_for_a_new_verified_local_write(db):
    writer, store = attached(db, Transport())
    store.start("r")
    published = store.scan_local_page(local_phase(store), 2)
    catch = store.checkpoint(
        published, phase="catch_up", catch_up_frontier=0, inventory_offset=None
    )
    completed = store.finish_catch_up(catch)
    assert store.resume_completed(completed, recheck=False) == completed
    db.add_note("new", "queued")
    assert store.resume_completed(completed, recheck=False).phase == "publish"


def test_catch_up_requires_matching_materialized_counts_and_local_incarnations(db):
    writer, store = attached(db, Transport())
    store.start("r")
    assert writer.replica.apply_note_envelope(envelope())["status"] == "applied"
    unseen = envelope(
        tombstone=True, object_id="absent", server_cursor=6, client_envelope_id="gone"
    )
    assert writer.replica.apply_note_envelope(unseen)["status"] == "applied"
    publish = store.scan_local_page(local_phase(store, 6), limit=5)
    first = store.checkpoint(
        publish, phase="catch_up", catch_up_frontier=6, inventory_offset=None
    )
    missing = store.finish_catch_up(first)
    assert (
        missing.local_hold == "notes_inventory_mismatch"
        and missing.inventory_offset == 0
    )
    exact = store.checkpoint(
        missing, catch_up_frontier=6, inventory_offset=None, inventory_projected=1
    )
    with db.transaction() as cur:
        cur.execute("DELETE FROM note_sync_replica_rows WHERE local_note_id='note-1'")
    divergent = store.finish_catch_up(exact)
    assert divergent.local_hold == "notes_inventory_mismatch"
    with db.transaction() as cur:
        cur.execute("INSERT INTO note_sync_replica_rows VALUES('note-1')")
    current = store.checkpoint(
        divergent, catch_up_frontier=6, inventory_offset=None, inventory_projected=1
    )
    with pytest.raises(ValueError):
        store.finish_catch_up(exact)
    complete = store.finish_catch_up(current)
    assert complete.phase == "complete" and complete.local_hold is None


def test_existing_local_trash_stays_recoverable_and_blocks_completion(db):
    db.add_note("old trash", "original bytes", note_id="a")
    db.soft_delete_note("a", expected_version=1)
    _, store = attached(db, Transport())
    store.start("r")
    held = store.scan_local_page(local_phase(store), limit=10)
    assert (
        held.phase == "local"
        and held.local_hold == "note_retained_trash_requires_review"
    )
    assert store.scan_local_page(held, limit=10) == held
    assert not queue(db)
    db.restore_note("a", expected_version=2)
    assert store.scan_local_page(held, limit=10).phase == "publish"
    assert [
        (r["operation"], json.loads(r["payload_json"])["content"]) for r in queue(db)
    ] == [("create", "original bytes")]


def test_missing_chat_proof_holds_inventory_and_removing_association_resumes(db):
    db.add_note("linked", "first", note_id="a")
    with db.transaction() as cur:
        cur.execute("UPDATE notes SET conversation_id='private-chat' WHERE id='a'")
    _, store = attached(db, Transport())
    store.start("r")
    held = store.scan_local_page(local_phase(store), limit=10)
    assert held.local_hold == "missing_note_dependency"
    assert not queue(db)
    with db.transaction() as cur:
        db.capture_note_publication(cur, "a", "baseline")
        cur.execute(
            "UPDATE notes SET conversation_id=NULL,version=version+1 WHERE id='a'"
        )
        db.capture_note_publication(cur, "a", "edit")
    assert store.scan_local_page(held, limit=10).phase == "publish"
    [intent] = queue(db)
    assert intent["operation"] == "create" and intent["local_version"] == 2
    assert "conversation_id" not in json.loads(intent["payload_json"])


@pytest.mark.asyncio
async def test_enrollment_change_at_handoff_or_ack_preserves_pending_request(db):
    client = Transport()
    writer, store = attached(db, client)
    store.start("r")
    db.add_note("Note", "exact content")
    assert store.scan_local_page(local_phase(store), 5).phase == "publish"

    def revoked_before_send():
        if queue(db)[0]["request_json"] is not None:
            raise PermissionError("enrollment changed")

    with pytest.raises(PermissionError):
        await writer.push_next(check_scope=revoked_before_send)
    assert client.requests == []

    def revoked_before_ack():
        if client.requests:
            raise PermissionError("enrollment changed")

    with pytest.raises(PermissionError):
        await writer.push_next(check_scope=revoked_before_ack)
    assert len(queue(db)) == 1 and len(client.requests) == 1
    assert await writer.push_next() == "accepted" and not queue(db)
    assert client.requests[0] == client.requests[1]


def test_rollback_and_permanent_delete_erase_deferred_bytes_and_fence_reuse(db):
    writer, store = attached(db, Transport())
    store.start("r")
    with pytest.raises(ValueError):
        with db.transaction(immediate=True) as cur:
            db.add_note("cancelled", "private", note_id="rolled-back", cursor=cur)
            raise ValueError("rollback")
    db.add_note("do not send", "secret", note_id="a")
    db.soft_delete_note("a", expected_version=1)
    db.get_connection().execute("PRAGMA foreign_keys=OFF")
    db.hard_delete_note("a", expected_version=2)
    with db.transaction() as cur:
        assert not cur.execute("SELECT 1 FROM note_sync_first_link_changes").fetchone()
        assert writer.first_link_purged(cur, "a")
        assert not writer.first_link_purged(cur, "rolled-back")
    db.add_note("reused", "different incarnation", note_id="a")
    held = store.scan_local_page(local_phase(store), limit=10)
    assert held.local_hold == "note_local_purge_pending"
    assert not queue(db)
