"""Content-free permanent deletion and custody in the native Notes owner."""

import pytest

from Tests.Sync_Interop.test_notes_publication import Transport, publisher, queue
from Tests.Sync_Interop.test_notes_replica_repository import envelope, replica
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB


SCOPE = {
    "authority_id": "original-home",
    "owner_id": "alice",
    "dataset_id": "ds",
    "dataset_generation": "generation-1",
}


@pytest.fixture
def db(tmp_path):
    handle = CharactersRAGDB(tmp_path / "notes.db", client_id="a")
    yield handle
    handle.close_connection()


def attached(db, client, scope=SCOPE):
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

    writer = publisher(db, client)
    writer.attach_writer(last_server_sequence=0)
    return writer, NotesPurgeStore(writer, scope)


def barrier(items=None, seq=4, purge_id="p1"):
    return dict(
        scope=SCOPE,
        purge_id=purge_id,
        barrier_sequence=seq,
        items=items or [dict(note_id="note-1", incarnation_id="event-1")],
    )


def plan(store, *local_ids):
    return dict(
        scope=SCOPE,
        plan_id="preview-1",
        consent_id="decision-1",
        origin_device_id="a",
        items=store.preview_items(local_ids),
    )


@pytest.mark.asyncio
async def test_confirm_fences_new_edits_and_survives_restart_until_accepted(db):
    client = Transport()
    writer, store = attached(db, client)
    assert replica(db).apply_note_envelope(envelope())["status"] == "applied"
    db.soft_delete_note("note-1", expected_version=1)
    proposal = plan(store, "note-1")
    assert proposal["items"] == [
        dict(
            note_id="note-1",
            incarnation_id="event-1",
            expected_head=dict(
                server_cursor=3, object_revision=1, object_hash=envelope().payload_hash
            ),
            include_active_copies=True,
        )
    ]
    commit = store.confirm(proposal, idempotency_key="stable")
    assert commit["idempotency_key"] == "stable"
    assert commit["body"]["confirmed"] is True
    db.restore_note("note-1", expected_version=2)
    assert await writer.push_next() == "blocked" and not client.requests
    db.close_connection()
    writer, store = attached(db, client)
    assert store.pending() == [commit]
    with pytest.raises(ValueError):
        store.mark_committed(
            "stable", barrier([dict(note_id="wrong", incarnation_id="wrong")])
        )
    assert store.pending() == [commit]
    store.mark_committed("stable", barrier())
    assert store.mark_committed("stable", barrier()) == ["note-1"]
    with pytest.raises(ValueError):
        store.mark_committed(
            "stable", barrier([dict(note_id="wrong", incarnation_id="wrong")])
        )
    assert not store.pending()
    assert store.pending_acks() == [barrier()]
    assert store.cleanup_ids("p1") == [("note-1", "note-1")]
    assert db.get_note_by_id("note-1") is None
    assert not queue(db)
    assert not db.search_notes("needle")
    assert replica(db).apply_note_envelope(envelope())["status"] == "noop"
    assert db.get_note_by_id("note-1") is None
    store.apply_barrier(barrier())
    store.mark_acked("p1", 4)
    assert not store.pending_acks()
    store.advance_watermark(0, 4)
    assert store.watermark() == 4


def test_absent_and_unmapped_same_id_install_without_erasing_local_row(db):
    unknown = db.add_note("private", "unrelated", note_id="unknown")
    writer, store = attached(db, Transport())
    gone = dict(note_id="absent", incarnation_id="remote-a")
    foreign = dict(note_id=unknown, incarnation_id="remote-b")
    event = barrier([gone, foreign])
    store.apply_barrier(event)
    assert store.cleanup_ids("p1") == [("absent", None), (unknown, None)]
    assert db.get_note_by_id(unknown)["content"] == "unrelated"
    for item in (gone, foreign):
        assert (
            replica(db).apply_note_envelope(envelope(object_id=item["note_id"]))[
                "status"
            ]
            == "noop"
        )
    assert db.get_note_by_id("absent") is None
    with pytest.raises(ValueError):
        store.apply_barrier(
            barrier([dict(note_id="absent", incarnation_id="different"), foreign])
        )
    with pytest.raises(PermissionError):
        store.apply_barrier(dict(event, scope=dict(SCOPE, owner_id="other")))


def test_keep_both_purge_removes_only_the_adopted_native_projection(db):
    from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview

    db.add_note("Private", "independent local work", note_id="note-1")
    writer, store = attached(db, Transport())
    review = NotesCollisionReview(writer, review_allowed=lambda tip, frontier: True)
    received = envelope()
    proposed = review.open(received, frontier=3)
    resolved = review.confirm(
        proposed["review_id"], received, choice="keep_both", frontier=3
    )
    remote_local = resolved["incoming_local_id"]
    assert remote_local != "note-1"
    assert store.preview_items([remote_local])[0]["note_id"] == "note-1"
    store.apply_barrier(barrier())
    assert store.cleanup_ids("p1") == [("note-1", remote_local)]
    assert db.get_note_by_id(remote_local) is None
    assert db.get_note_by_id("note-1")["content"] == "independent local work"
    db.update_note("note-1", {"content": "later unrelated work"}, expected_version=1)
    with db.transaction() as cursor:
        intent = cursor.execute(
            """SELECT o.object_id,i.payload_json FROM note_sync_publish_objects o JOIN note_sync_publish_intents i
               USING(binding_id,local_note_id) WHERE o.local_note_id='note-1' ORDER BY i.client_sequence DESC LIMIT 1"""
        ).fetchone()
    assert intent[0] == resolved["local_object_id"]
    assert "later unrelated work" in intent[1]


def test_wrong_incarnation_and_stale_confirmation_roll_back_entire_selection(db):
    _, store = attached(db, Transport())
    base = envelope()
    replica(db).apply_note_envelope(base)
    old = plan(store, "note-1")
    replica(db).apply_note_envelope(envelope(2, previous=base))
    with pytest.raises(ValueError):
        store.confirm(old, idempotency_key="stable")
    other = envelope(3, object_id="other", object_revision=1)
    assert replica(db).apply_note_envelope(other)["status"] == "applied"
    with pytest.raises(ValueError):
        store.apply_barrier(
            barrier(
                [
                    dict(note_id="other", incarnation_id="event-3"),
                    dict(note_id="note-1", incarnation_id="unknown"),
                ]
            )
        )
    assert db.get_note_by_id("other") and db.get_note_by_id("note-1")
    assert not store.pending_acks() and not store.pending()


def test_expired_plan_can_only_reuse_identical_consent_and_review_can_replace_it(db):
    _, store = attached(db, Transport())
    replica(db).apply_note_envelope(envelope())
    first = plan(store, "note-1")
    pending = store.confirm(first, idempotency_key="k1")
    different_head = dict(
        first["items"][0],
        expected_head=dict(first["items"][0]["expected_head"], server_cursor=10),
    )
    with pytest.raises(ValueError, match="decision changed"):
        store.confirm(dict(first, items=[different_head]), idempotency_key="k1")
    assert pending["items"] == [dict(note_id="note-1", incarnation_id="event-1")]
    assert pending["preview_body"] == {
        key: first[key] for key in ("scope", "origin_device_id", "items")
    }
    reissued = dict(first, plan_id="replacement")
    same = store.renew_decision("k1", reissued)
    assert same["body"]["plan_id"] == "replacement"
    assert same["body"]["consent_id"] == "decision-1"
    changed = dict(reissued, consent_id="changed")
    with pytest.raises(ValueError):
        store.renew_decision("k1", changed)
    store.require_review("k1")
    assert not store.pending()
    assert replica(db).apply_note_envelope(envelope())["status"] == "conflict"
    fresh = store.confirm(changed, idempotency_key="k2")
    assert store.pending() == [fresh]
    assert fresh["body"]["consent_id"] == "changed"


def test_peer_purges_part_of_a_pending_selection_before_its_commit(db):
    _, store = attached(db, Transport())
    replica(db).apply_note_envelope(envelope())
    replica(db).apply_note_envelope(envelope(2, object_id="keep", object_revision=1))
    both = plan(store, "note-1", "keep")
    store.confirm(both, idempotency_key="original")
    store.apply_barrier(barrier())
    assert not store.pending()
    with db.transaction() as cursor:
        assert [
            r[0]
            for r in cursor.execute(
                "SELECT object_id FROM note_sync_purge_pending_items"
            )
        ] == ["keep"]
    assert db.get_note_by_id("keep")
    new = dict(plan(store, "keep"), plan_id="new-plan", consent_id="new-consent")
    assert (
        store.confirm(new, idempotency_key="new-key")["body"]["plan_id"] == "new-plan"
    )


def test_copied_enrolled_backup_hides_notes_until_fresh_device_reconciles(db, tmp_path):
    import sqlite3

    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

    client = Transport()
    _, original = attached(db, client)
    assert replica(db).apply_note_envelope(envelope())["status"] == "applied"
    kept = envelope(2, object_id="kept", object_revision=1)
    assert replica(db).apply_note_envelope(kept)["status"] == "applied"
    backup_path = tmp_path / "restored.db"
    connection = sqlite3.connect(backup_path)
    try:
        db.get_connection().backup(connection)
    finally:
        connection.close()
    original.apply_barrier(barrier())
    restored = CharactersRAGDB(backup_path, client_id="restored")
    try:
        with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
            restored.get_note_by_id("note-1")
        with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
            restored.search_notes("needle")
        with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
            restored.get_connection().execute("SELECT payload FROM sync_log").fetchall()
        conversation = restored.add_conversation({"title": "Available offline"})
        assert restored.get_conversation_by_id(conversation)
        assert restored.add_message(
            {
                "conversation_id": conversation,
                "sender": "user",
                "content": "Unrelated Chat",
            }
        )
        old = publisher(restored, client)
        with pytest.raises(PermissionError):
            old.attach_writer(last_server_sequence=0)
        writer = NotesPublication(
            replica(restored),
            device_id="new-device",
            client_provider=client,
            publication_allowed=lambda: True,
        )
        writer.attach_writer(last_server_sequence=0)
        recovered = NotesPurgeStore(writer, SCOPE)
        with pytest.raises(PermissionError, match="reconcil"):
            recovered.preview_items(["note-1"])
        recovered.apply_barrier(barrier())
        recovered.advance_watermark(0, 4)
        recovered.mark_acked("p1", 4)
        recovered.finish_reconciliation(4)
        assert restored.get_note_by_id("note-1") is None
        assert restored.get_note_by_id("kept")
        assert (
            not replica(restored).apply_note_envelope(envelope())["status"] == "applied"
        )
    finally:
        restored.close_connection()


def test_local_only_confirmation_cannot_delete_a_note_admitted_while_dialog_was_open(
    db,
):
    _, store = attached(db, Transport())
    assert replica(db).apply_note_envelope(envelope())["status"] == "applied"
    db.soft_delete_note("note-1", expected_version=1)
    from tldw_chatbook.DB.ChaChaNotes_DB import ConflictError

    with pytest.raises(ConflictError, match="cross-device"):
        db.hard_delete_note("note-1", expected_version=2)
    assert db.get_note_version_states(["note-1"])["note-1"]
    store.apply_barrier(barrier())
    assert "note-1" not in db.get_note_version_states(["note-1"])


def test_a_file_import_cannot_recreate_a_proven_purged_product_identity(db):
    _, store = attached(db, Transport())
    replica(db).apply_note_envelope(envelope())
    store.apply_barrier(barrier())
    with pytest.raises(Exception, match="permanently deleted"):
        db.add_note("old file", "Stale external content", note_id="note-1")
    assert db.get_note_by_id("note-1") is None
    assert not queue(db)


def test_recovery_generation_fences_even_when_the_original_inode_is_reused(
    db, monkeypatch
):
    from tldw_chatbook.Backup_Recovery import isolated_restore
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

    generation = ["original"]
    monkeypatch.setattr(
        isolated_restore,
        "verified_data_identity",
        lambda: ("private-install", generation[0]),
    )
    client = Transport()
    writer, store = attached(db, client)
    replica(db).apply_note_envelope(envelope())
    generation[0] = "replacement"
    db.close_connection()
    with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
        db.get_note_by_id("note-1")
    with pytest.raises(PermissionError):
        attached(db, client)
    fresh = NotesPublication(
        replica(db),
        device_id="fresh",
        client_provider=client,
        publication_allowed=lambda: True,
    )
    fresh.attach_writer(last_server_sequence=0)
    store = NotesPurgeStore(fresh, SCOPE)
    store.apply_barrier(barrier())
    store.mark_acked("p1", 4)
    store.advance_watermark(0, 4)
    store.finish_reconciliation(4)
    assert db.get_note_by_id("note-1") is None


def test_clean_restored_first_link_rebinds_to_new_device_and_keeps_local_deletion_witness(
    db, tmp_path
):
    import sqlite3

    from tldw_chatbook.Notes.notes_first_link_store import NotesFirstLinkStore
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

    client = Transport()
    writer, original = attached(db, client)
    checkpoint = NotesFirstLinkStore(writer)
    checkpoint.start("first-enrollment")
    with db.transaction(immediate=True) as c:
        c.execute(
            "UPDATE note_sync_first_links SET phase='complete',server_owner_user_id='alice'"
        )
        c.execute(
            "INSERT INTO note_sync_first_link_purges(binding_id,local_note_id) VALUES(?,?)",
            (writer.binding_id, "old-private-purge"),
        )
    replica(db).apply_note_envelope(envelope())
    path = tmp_path / "recovered.db"
    con = sqlite3.connect(path)
    try:
        db.get_connection().backup(con)
    finally:
        con.close()
    restored = CharactersRAGDB(path, client_id="third")
    try:
        fresh = NotesPublication(
            replica(restored),
            device_id="third",
            client_provider=client,
            publication_allowed=lambda: True,
        )
        fresh.attach_writer(last_server_sequence=0)
        store = NotesPurgeStore(fresh, SCOPE)
        store.apply_barrier(barrier())
        store.mark_acked("p1", 4)
        store.advance_watermark(0, 4)
        store.finish_reconciliation(4)
        next_link = NotesFirstLinkStore(fresh).start("new-enrollment")
        assert next_link.device_id == "third" and next_link.phase == "capture"
        with restored.transaction() as cursor:
            assert fresh.first_link_purged(cursor, "old-private-purge")
    finally:
        restored.close_connection()


def test_out_of_band_same_inode_restore_compares_independent_observed_receipt(
    db, tmp_path
):
    import sqlite3

    client = Transport()
    early_reader = CharactersRAGDB(db.db_path, client_id="already-open")
    assert early_reader.get_note_by_id("note-1") is None
    _, store = attached(db, client)
    replica(db).apply_note_envelope(envelope())
    backup = sqlite3.connect(tmp_path / "old-backup.db")
    try:
        db.get_connection().backup(backup)
        store.apply_barrier(barrier())
        assert db.get_note_by_id("note-1") is None
        # Replace only the native SQLite contents, bypassing the managed restore journal.
        original_inode = store.writer.path.stat().st_ino
        destination = sqlite3.connect(store.writer.path)
        try:
            backup.backup(destination)
        finally:
            destination.close()
        assert store.writer.path.stat().st_ino == original_inode
        with pytest.raises(Exception, match="(?i)reconcil|prohibited|not authorized"):
            early_reader.get_note_by_id("note-1")
        for reopen in (False, True):
            if reopen:
                db.close_connection()
            with pytest.raises(
                Exception, match="(?i)reconcil|prohibited|not authorized"
            ):
                db.get_note_by_id("note-1")
        with pytest.raises(PermissionError):
            attached(db, client)
        from tldw_chatbook.Notes.notes_publication import NotesPublication
        from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

        fresh = NotesPublication(
            replica(db),
            device_id="fresh",
            client_provider=client,
            publication_allowed=lambda: True,
        )
        fresh.attach_writer(last_server_sequence=0)
        checked = NotesPurgeStore(fresh, SCOPE)
        checked.apply_barrier(barrier())
        checked.advance_watermark(0, 4)
        checked.mark_acked("p1", 4)
        checked.finish_reconciliation(4)
        assert db.get_note_by_id("note-1") is None
    finally:
        backup.close()
        early_reader.close_connection()


def test_purge_receipts_and_native_insert_fences_use_indexes_without_statistics(db):
    connection = db.get_connection()
    assert (
        connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='sqlite_stat1'"
        ).fetchone()
        is None
    )
    cleanup = connection.execute(
        "EXPLAIN QUERY PLAN SELECT object_id,local_note_id FROM note_sync_purge_items "
        "WHERE scope_id=? AND purge_id=? ORDER BY object_id",
        (1, "p1"),
    ).fetchall()
    replay = connection.execute(
        "EXPLAIN QUERY PLAN SELECT 1 FROM note_sync_purge_items WHERE local_note_id=?",
        ("note-1",),
    ).fetchall()
    assert any("idx_note_sync_purge_batch" in row[3] for row in cleanup)
    assert all("TEMP B-TREE" not in row[3] for row in cleanup)
    assert any("idx_note_sync_purge_local_id" in row[3] for row in replay)


def test_readonly_search_checks_historical_schema_without_creating_a_device_database(
    tmp_path,
):
    import sqlite3
    from contextlib import closing

    from tldw_chatbook.Notes.notes_purge_restore import restored_notes_readable

    path = tmp_path / "old.sqlite3"
    device = path.with_name("tldw_chatbook_notes_sync_state.db")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes(id TEXT)")
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as reader:
        assert restored_notes_readable(reader, path)
        assert reader.row_factory is None
        assert not device.exists()
        product = CharactersRAGDB(tmp_path / "owner.db", client_id="a")
        try:
            attached(product, Transport())
            # A different protected library sharing this directory must not quarantine this one.
            assert restored_notes_readable(reader, path)
        finally:
            product.close_connection()
        from tldw_chatbook.Notes.notes_purge_restore import witness_store

        source_key, witness = witness_store(path)
        with closing(witness):
            with witness.transaction() as observer:
                writes = []
                observer.set_trace_callback(writes.append)
            witness.observe_deletion(source_key, "prior-enrollment", 4, "original")
            observer.set_trace_callback(None)
            assert "PRAGMA synchronous = FULL" in writes
            assert observer.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert not restored_notes_readable(reader, path)
        assert reader.row_factory is None


def test_pre_enrollment_backup_with_unproven_same_id_remains_quarantined(db, tmp_path):
    import sqlite3
    from contextlib import closing
    from tldw_chatbook.Notes.notes_publication import NotesPublication
    from tldw_chatbook.Notes.notes_purge_restore import restored_notes_readable
    from tldw_chatbook.Notes.notes_purge_store import NotesPurgeStore

    db.add_note("private draft", "unproven", note_id="note-1")
    with closing(sqlite3.connect(tmp_path / "before-enrollment.db")) as backup:
        db.get_connection().backup(backup)
        _, original = attached(db, Transport())
        original.apply_barrier(barrier())
        with closing(sqlite3.connect(original.writer.path)) as destination:
            backup.backup(destination)
    db.close_connection()
    with closing(sqlite3.connect(original.writer.path)) as reader:
        assert not restored_notes_readable(reader, original.writer.path)
    with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
        db.get_note_by_id("note-1")
    with pytest.raises(PermissionError, match="fresh device"):
        attached(db, Transport())
    fresh = NotesPublication(
        replica(db),
        device_id="fresh",
        client_provider=Transport(),
        publication_allowed=lambda: True,
    )
    fresh.attach_writer(last_server_sequence=0)
    recovered = NotesPurgeStore(fresh, SCOPE)
    recovered.apply_barrier(barrier())
    recovered.advance_watermark(0, 4)
    with pytest.raises(PermissionError, match="identity"):
        recovered.cleanup_ids("p1")
    with pytest.raises(PermissionError, match="identity"):
        recovered.mark_acked("p1", 4)
    with pytest.raises(PermissionError, match="identity"):
        recovered.finish_reconciliation(4)
    with pytest.raises(Exception, match="(?i)prohibited|reconcil|not authorized"):
        db.get_note_by_id("note-1")
