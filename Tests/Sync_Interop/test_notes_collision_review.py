"""First-link collision decisions on two populated Notes libraries."""

from __future__ import annotations

import sqlite3

import pytest

from Tests.Sync_Interop.test_notes_publication import Transport, publisher
from Tests.Sync_Interop.test_notes_replica_repository import (
    envelope,
    recorded_source_head,
    replica,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview

LOCAL = {"title": "Same", "content": "  é\n"}
REMOTE = {"title": "Same", "content": "  remote\n"}


@pytest.fixture
def library(tmp_path):
    db = CharactersRAGDB(tmp_path / "library.sqlite", client_id="a")
    db.add_note(LOCAL["title"], LOCAL["content"], note_id="note-1")
    try:
        yield db
    finally:
        db.close_connection()


def review(db, client=None, *, allowed=lambda tip, frontier: True, **kwargs):
    pub = publisher(db, client or Transport())
    if kwargs:
        pub.replica = replica(db, **kwargs)
    pub.attach_writer(last_server_sequence=0)
    return NotesCollisionReview(pub, review_allowed=allowed)


def test_identical_bytes_still_require_explicit_choice_and_exact_replay(library):
    incoming = envelope(value=LOCAL)
    svc = review(library)
    assert replica(library).apply_note_envelope(incoming)["status"] == "conflict"
    before = svc.open(incoming, frontier=7)
    assert before["local"] == before["remote"] == LOCAL
    assert before["choices"] == ("adopt", "keep_both")
    assert (
        library.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_heads")
        .fetchone()[0]
        == 0
    )
    library.close_connection()
    svc = review(library)
    assert svc.open(incoming, frontier=7)["review_id"] == before["review_id"]
    decision = svc.confirm(before["review_id"], incoming, choice="adopt", frontier=7)
    assert decision == {
        "choice": "adopt",
        "incoming_local_id": "note-1",
        "local_object_id": "note-1",
    }
    assert (
        svc.confirm(before["review_id"], incoming, choice="adopt", frontier=7)
        == decision
    )
    assert replica(library).apply_note_envelope(incoming)["status"] == "noop"
    assert library.get_note_by_id("note-1")["version"] == 1
    assert (
        library.get_connection()
        .execute("SELECT count(*) FROM note_sync_publish_intents")
        .fetchone()[0]
        == 0
    )
    with pytest.raises(ValueError):
        svc.confirm(before["review_id"], incoming, choice="keep_both", frontier=7)


def test_recorded_source_collision_requires_scoped_review_and_adopts_exact_head(
    library,
):
    svc = review(library)
    head = recorded_source_head(value=LOCAL)
    with pytest.raises(ValueError):
        svc.open(
            recorded_source_head(
                1, value=LOCAL, routing={"server_owner_user_id": "bob"}
            ),
            frontier=12,
        )
    assert (
        replica(library).apply_note_envelope(head)["conflict_type"]
        == "note_identity_collision"
    )
    token = svc.open(head, frontier=12)["review_id"]
    with pytest.raises(ValueError):
        svc.confirm(
            token,
            head.model_copy(update={"mutation_group_id": "other"}),
            choice="adopt",
            frontier=12,
        )
    svc.confirm(token, head, choice="adopt", frontier=12)
    assert replica(library).apply_note_envelope(head)["status"] == "noop"
    assert (
        replica(library).apply_note_envelope(envelope(5, previous=head))["status"]
        == "applied"
    )


def test_source_trash_cannot_acknowledge_an_unresolved_link_in_review_history(library):
    library.add_note(LOCAL["title"], LOCAL["content"], note_id="second")
    svc = review(library)
    split = envelope(value=REMOTE)
    token = svc.open(split, frontier=3)["review_id"]
    svc.confirm(token, split, choice="keep_both", frontier=3)
    trash = recorded_source_head(
        tombstone=True,
        value={"title": "Trash", "content": "[peer](note://note-1)"},
        object_id="second",
    )
    restored = envelope(
        5,
        previous=trash,
        object_id="second",
        value=LOCAL,
        routing_metadata={"restore_intent": True},
    )
    with pytest.raises(ValueError, match="link"):
        svc.open([trash, restored], frontier=15)


def test_keep_both_uses_typed_identities_and_preserves_each_payload(library):
    incoming = envelope(value=REMOTE | {"conversation_id": "note-1", "message_id": "m"})
    svc = review(
        library,
        dependencies_present=lambda cur, scope, conv, msg: (
            (scope, conv, msg) == (("home", "alice", "ds"), "note-1", "m")
        ),
    )
    row = svc.open(incoming, frontier=3)
    assert row["choices"] == ("keep_both",)
    with pytest.raises(ValueError):
        svc.confirm(row["review_id"], incoming, choice="adopt", frontier=3)
    result = svc.confirm(row["review_id"], incoming, choice="keep_both", frontier=3)
    remote_local_id, local_object_id = (
        result["incoming_local_id"],
        result["local_object_id"],
    )
    assert len({remote_local_id, local_object_id, "note-1"}) == 3
    remote = library.get_note_by_id(remote_local_id)
    assert (remote["content"], remote["conversation_id"], remote["message_id"]) == (
        REMOTE["content"],
        "note-1",
        "m",
    )
    assert library.get_note_by_id("note-1")["content"] == LOCAL["content"]
    assert (
        svc.confirm(row["review_id"], incoming, choice="keep_both", frontier=3)
        == result
    )
    updated = envelope(
        2, previous=incoming, value={"title": "Later", "content": "exact"}
    )
    assert replica(library).apply_note_envelope(updated)["status"] == "applied"
    assert library.get_note_by_id(remote_local_id)["content"] == "exact"
    assert library.get_note_by_id("note-1")["content"] == LOCAL["content"]
    route = (
        library.get_connection()
        .execute(
            "SELECT o.local_note_id,o.object_id,i.client_sequence FROM note_sync_publish_objects o JOIN note_sync_publish_intents i USING(local_note_id)"
        )
        .fetchall()
    )
    assert list(map(tuple, route)) == [("note-1", local_object_id, 1)]


@pytest.mark.parametrize(
    "change",
    ["local_edit", "foreign_server", "frontier", "remote_revision", "recreated"],
)
def test_choice_stops_after_review_subject_changes(library, change):
    client = Transport()
    svc = review(library, client)
    incoming = envelope(value=LOCAL)
    token = svc.open(incoming, frontier=5)["review_id"]
    frontier = 5
    if change == "local_edit":
        library.update_note("note-1", {"content": "changed"}, expected_version=1)
    if change == "foreign_server":
        client.current = ("other", "alice")
    if change == "frontier":
        frontier = 6
    if change == "remote_revision":
        incoming = envelope(value=REMOTE)
    if change == "recreated":
        # Maintenance can use foreign_keys=OFF. A separate local-only
        # writer recreates identical bytes without making a publication claim.
        library.get_connection().execute("PRAGMA foreign_keys=OFF")
        library.soft_delete_note("note-1", expected_version=1)
        library.hard_delete_note("note-1", expected_version=2)
        offline = CharactersRAGDB(library.db_path_str, client_id="offline")
        try:
            offline.add_note(LOCAL["title"], LOCAL["content"], note_id="note-1")
        finally:
            offline.close_connection()
        assert svc.open(incoming, frontier=frontier)["review_id"] != token
    with pytest.raises((ValueError, PermissionError)):
        svc.confirm(token, incoming, choice="adopt", frontier=frontier)
    assert (
        library.get_connection()
        .execute("SELECT count(*) FROM note_sync_replica_receipts")
        .fetchone()[0]
        == 0
    )


def test_failed_keep_both_rolls_back_all_four_owner_records(library):
    svc = review(library)
    incoming = envelope(value=REMOTE)
    token = svc.open(incoming, frontier=3)["review_id"]
    library.get_connection().execute(
        "CREATE TEMP TRIGGER fail_receipt BEFORE INSERT ON note_sync_replica_receipts BEGIN SELECT RAISE(ABORT, 'stop'); END"
    )
    with pytest.raises(sqlite3.DatabaseError):
        svc.confirm(token, incoming, choice="keep_both", frontier=3)
    con = library.get_connection()
    assert tuple(
        con.execute(
            "SELECT (SELECT count(*) FROM notes),(SELECT count(*) FROM note_sync_publish_intents),(SELECT count(*) FROM note_sync_replica_heads),choice FROM note_sync_collision_reviews"
        ).fetchone()
    ) == (1, 0, 0, None)
    library.close_connection()
    assert (
        review(library).confirm(token, incoming, choice="keep_both", frontier=3)[
            "choice"
        ]
        == "keep_both"
    )


def test_dependency_and_authored_note_links_cannot_be_silently_redirected(library):
    svc = review(library)
    with pytest.raises(ValueError, match="dependency"):
        svc.open(envelope(value=REMOTE | {"message_id": "missing"}), frontier=3)
    incoming = envelope(value=REMOTE | {"content": "[self](note://note-1)"})
    with pytest.raises(ValueError, match="link"):
        svc.open(incoming, frontier=3)
    assert library.get_note_by_id("note-1")["content"] == LOCAL["content"]


def test_adopt_compares_the_complete_confirmed_head_and_replays_each_predecessor(
    library,
):
    svc = review(library)
    first = envelope(value=REMOTE)
    final = envelope(2, previous=first, value=LOCAL)
    with pytest.raises(ValueError, match="incomplete"):
        svc.open([final], frontier=6)
    token = svc.open([first, final], frontier=6)["review_id"]
    with pytest.raises(ValueError):
        svc.confirm(token, first, frontier=6, choice="adopt")
    svc.confirm(token, [first, final], frontier=6, choice="adopt")
    assert [
        replica(library).apply_note_envelope(e)["status"] for e in (first, final)
    ] == ["noop", "noop"]
    assert library.get_note_by_id("note-1")["content"] == LOCAL["content"]


def test_future_wire_and_local_note_links_hold_after_split(library):
    svc = review(library)
    incoming = envelope(value=REMOTE)
    token = svc.open(incoming, frontier=3)["review_id"]
    svc.confirm(token, incoming, frontier=3, choice="keep_both")
    other = envelope(
        1,
        value={"title": "linked", "content": "[ref](note://note-1)"},
        server_cursor=6,
        client_envelope_id="different",
        object_id="other",
    )
    assert (
        replica(library).apply_note_envelope(other)["conflict_type"]
        == "note_link_mapping_required"
    )
    assert library.get_note_by_id("other") is None
    local = library.add_note("local link", "[ref](note://note-1)")
    pending = (
        library.get_connection()
        .execute(
            "SELECT blocked_reason,payload_json FROM note_sync_publish_intents WHERE local_note_id=?",
            (local,),
        )
        .fetchone()
    )
    assert pending["blocked_reason"] == "note_link_mapping_required"
    assert "[ref](note://note-1)" in pending["payload_json"]


def test_switch_of_purge_frontier_at_commit_rolls_back_decision(library):
    allowed = iter([True, True, True, False])
    svc = review(library, allowed=lambda tip, frontier: next(allowed))
    incoming = envelope(value=REMOTE)
    token = svc.open(incoming, frontier=3)["review_id"]
    with pytest.raises(PermissionError, match="frontier"):
        svc.confirm(token, incoming, choice="keep_both", frontier=3)
    con = library.get_connection()
    assert (
        con.execute("SELECT choice FROM note_sync_collision_reviews").fetchone()[0]
        is None
    )
    assert con.execute("SELECT count(*) FROM notes").fetchone()[0] == 1
    assert (
        con.execute("SELECT count(*) FROM note_sync_publish_intents").fetchone()[0] == 0
    )


def test_same_normalized_title_does_not_make_stored_bytes_identical(library):
    svc = review(library)
    token = svc.open(envelope(value=LOCAL | {"title": "  Same  "}), frontier=3)
    assert token["choices"] == ("keep_both",)


def test_current_frontier_does_not_prove_a_stale_prefix_is_the_latest_object_head(
    library,
):
    first = envelope(value=LOCAL)
    final = envelope(2, previous=first, value=REMOTE)
    svc = review(
        library,
        allowed=lambda tip, frontier: (
            (frontier, tip.object_id, tip.server_cursor, tip.payload_hash)
            == (6, final.object_id, final.server_cursor, final.payload_hash)
        ),
    )
    with pytest.raises(PermissionError, match="frontier"):
        svc.open(first, frontier=6)
    assert svc.open([first, final], frontier=6)["choices"] == ("keep_both",)


def test_existing_organization_relationship_never_acquires_the_other_note(library):
    svc = review(library)
    with library.transaction(immediate=True) as cursor:
        cursor.execute("INSERT INTO keywords(keyword) VALUES ('topic')")
        cursor.execute(
            "INSERT INTO note_keywords(note_id,keyword_id) VALUES ('note-1',?)",
            (cursor.lastrowid,),
        )
    with pytest.raises(ValueError, match="link"):
        svc.open(envelope(value=REMOTE), frontier=3)
    assert svc.open(envelope(value=LOCAL), frontier=3)["choices"] == ("adopt",)
