"""Reviewed decisions must fail closed when the displayed copies change."""

import pytest

from Tests.Sync_Interop.test_chat_replica import incoming, owner
from Tests.Sync_Interop.test_notes_publication import Transport, publisher, queue
from Tests.Sync_Interop.test_notes_replica_repository import envelope
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notes.notes_collision_review import NotesCollisionReview


@pytest.fixture
def db(tmp_path):
    db = CharactersRAGDB(tmp_path / "library.db", client_id="a")
    yield db
    db.close_connection()


@pytest.mark.parametrize("choice", ["local", "home", "stale", "frozen"])
def test_chat_review_rechecks_intent_and_replays_once(db, choice):
    chat = owner(db)
    start = incoming("chat.conversation", "c", "upsert", {"title": "Initial"}, 1)
    changed = incoming("chat.conversation", "c", "upsert", {"title": "Home"}, 2, start)
    chat.apply(start)
    db.update_conversation("c", {"title": "Local"}, 1)
    if choice == "frozen":
        request = chat.next_request(lambda cursor: 1)
        assert request is not None
        chat.hold_incoming(changed, "chat_local_change")
        with pytest.raises(ValueError):
            chat.review_edit(changed)
        assert chat.first_hold() and db.get_conversation_by_id("c")["title"] == "Local"
        assert (
            db.get_connection()
            .execute("SELECT request_json FROM chat_sync_intents")
            .fetchone()[0]
        )
        return
    chat.hold_incoming(changed, "chat_local_change")
    review = chat.review_edit(changed)
    assert review.local["title"] == "Local" and review.home["title"] == "Home"
    assert "Local" not in repr(review)
    if choice == "stale":
        db.update_conversation("c", {"title": "Later"}, 2)
        with pytest.raises(ValueError):
            chat.review_edit(changed, (review, "home"))
        assert db.get_conversation_by_id("c")["title"] == "Later"
        assert chat.first_hold()
        return
    chat.review_edit(changed, (review, choice))
    assert not chat.apply(changed)
    assert chat.first_hold() is None
    request = chat.next_request(lambda cursor: 1)
    if choice == "home":
        assert request is None and db.get_conversation_by_id("c")["title"] == "Home"
    else:
        assert request.envelopes[0].base_server_cursor == 2
        assert request.envelopes[0].payload["title"] == "Local"


@pytest.mark.parametrize("choice", ["local", "home", "stale", "frozen"])
def test_notes_review_preserves_unsent_changes_until_confirmed(db, choice):
    writer = publisher(db, Transport())
    writer.attach_writer(last_server_sequence=0)
    first = envelope()
    assert writer.replica.apply_note_envelope(first)["status"] == "applied"
    db.update_note("note-1", {"content": "Local"}, 1)
    changed = envelope(2, previous=first, value={"title": "Note", "content": "Home"})
    resolver = NotesCollisionReview(writer, review_allowed=lambda tip, frontier: True)
    review = resolver.review_edit(changed, 6)
    assert review.local["content"] == "Local" and review.home["content"] == "Home"
    assert queue(db)
    if choice == "frozen":
        with db.transaction() as c:
            assert writer._prepare(c, writer._next(c))
        frozen = queue(db)[0]["request_json"]
        with pytest.raises(ValueError):
            resolver.review_edit(changed, 6, (review, "home"))
        assert frozen and queue(db)[0]["request_json"] == frozen
        assert db.get_note_by_id("note-1")["content"] == "Local"
        return
    if choice == "stale":
        db.update_note("note-1", {"content": "Later"}, 2)
        with pytest.raises(ValueError):
            resolver.review_edit(changed, 6, (review, "home"))
        assert db.get_note_by_id("note-1")["content"] == "Later" and queue(db)
        return
    resolver.review_edit(changed, 6, (review, choice))
    assert writer.replica.apply_note_envelope(changed)["status"] == "noop"
    if choice == "home":
        assert db.get_note_by_id("note-1")["content"] == "Home" and not queue(db)
    else:
        with db.transaction() as c:
            request = writer._prepare(c, writer._next(c))
            assert request.envelopes[0].base_server_cursor == 6
            assert request.envelopes[0].payload["content"] == "Local"


def test_media_review_rechecks_current_file_and_keeps_pending_local_version(tmp_path):
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
    from tldw_chatbook.Media.local_media_reading_service import LocalMediaReadingService
    from tldw_chatbook.Sync_Interop import media_originals as media
    from tldw_chatbook.Sync_Interop.media_original_contract import fingerprint

    db = MediaDatabase(str(tmp_path / "media.db"), "client")
    try:
        source = tmp_path / "song.mp3"
        source.write_bytes(b"ID3audio")
        reader = LocalMediaReadingService(db)
        mid = reader.add_media(
            media_type="audio", file_paths=[str(source)], title="Initial"
        )["items"][0]["media_id"]
        media._bind(db, "scope", lambda: None)
        [initial] = media._changes(db, 0)
        uid = initial["media_uuid"]
        with db.transaction() as conn:
            media._receipt(conn, uid, initial["seq"], "prior")
        reader.update_media_metadata(mid, title="Local")
        home = {"seq": 2, "record": {**media._record(initial), "title": "Home"}}
        home["head"] = fingerprint(home)
        with db.transaction() as conn:
            review = media.review_edit(conn, "scope", home)
        assert review.local["title"] == "Local"
        reader.update_media_metadata(mid, title="Later")
        with pytest.raises(ValueError), db.transaction() as conn:
            media.review_edit(conn, "scope", home, (review, "local"))
        with db.transaction() as conn:
            current = media.review_edit(conn, "scope", home)
            media.review_edit(conn, "scope", home, (current, "local"))
        [pending] = media._changes(db, 0)
        assert pending["title"] == "Later" and pending["remote_head"] == home["head"]
    finally:
        db.close_connection()
