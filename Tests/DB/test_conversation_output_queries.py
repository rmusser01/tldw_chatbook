"""The two reads behind the Console Outputs section (TASK-38935)."""

import pytest

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.conversation_output_queries import linked_notes, reply_times
from tldw_chatbook.Utils.timestamps import as_utc

SAVED_AT = "2026-12-25T10:00:00.000Z"


@pytest.fixture
def db(tmp_path):
    db = CharactersRAGDB(tmp_path / "chacha.db", "outputs-test")
    yield db
    db.close_connection()


def add_message(db, conversation_id, message_id):
    return db.add_message(
        {
            "id": message_id,
            "conversation_id": conversation_id,
            "sender": "assistant",
            "content": "text",
            "timestamp": SAVED_AT,
        }
    )


def add_note(db, title, *keywords):
    note_id = db.add_note(title=title, content="PRIVATE BODY")
    for keyword in keywords:
        row = db.get_keyword_by_text(keyword)
        keyword_id = row["id"] if row else db.add_keyword(keyword)
        db.link_note_to_keyword(note_id, keyword_id)
    return note_id


def statements_and_plans(db, read):
    """Run one read; return its SELECTs and the plan of each without statistics."""
    conn = db.get_connection()
    no_statistics = "SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'"
    assert conn.execute(no_statistics).fetchone() is None
    seen = []
    conn.set_trace_callback(seen.append)
    try:
        read()
    finally:
        conn.set_trace_callback(None)
    selects = [sql for sql in seen if sql.lstrip().upper().startswith("SELECT")]
    plans = [
        [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql)] for sql in selects
    ]
    return selects, plans


def test_reply_times_are_the_conversations_live_messages(db):
    here = db.add_conversation({"title": "here"})
    there = db.add_conversation({"title": "there"})
    add_message(db, here, "m1")
    add_message(db, here, "gone")
    add_message(db, there, "other")
    db.soft_delete_message("gone", 1)

    times = reply_times(db, here)

    assert list(times) == ["m1"]
    assert isinstance(times["m1"], str)
    assert as_utc(times["m1"]) == as_utc(SAVED_AT)


def test_every_linked_note_is_returned_with_its_message(db):
    titles = {f"note {n}" for n in range(63)}
    for title in titles:
        add_note(db, title, "console", "conversation:c1", f"message:{title}")

    rows = linked_notes(db, "c1")

    assert len(rows) == 63  # get_notes_for_keyword would stop at 50.
    assert {row["title"] for row in rows} == titles
    assert all(row["message_id"] == row["title"] for row in rows)
    assert all(set(row) == {"id", "title", "created_at", "message_id"} for row in rows)


def test_a_note_without_a_message_keyword_has_no_message(db):
    add_note(db, "selected text", "console", "conversation:c1")

    (row,) = linked_notes(db, "c1")

    assert row["message_id"] is None


def test_deleted_notes_and_other_conversations_are_not_linked(db):
    kept = add_note(db, "kept", "conversation:c1")
    deleted = add_note(db, "deleted", "conversation:c1")
    add_note(db, "longer id", "conversation:c1x")
    add_note(db, "message only", "message:c1")
    add_note(db, "wildcards are text", "conversation:c_")
    db.soft_delete_note(deleted, 1)

    assert [row["id"] for row in linked_notes(db, "c1")] == [kept]
    assert linked_notes(db, "c%") == []


def test_deleted_keywords_do_not_link(db):
    add_note(db, "note", "conversation:c1", "message:m1")
    message_keyword = db.get_keyword_by_text("message:m1")
    db.soft_delete_keyword(message_keyword["id"], message_keyword["version"])
    assert [row["message_id"] for row in linked_notes(db, "c1")] == [None]

    link = db.get_keyword_by_text("conversation:c1")
    db.soft_delete_keyword(link["id"], link["version"])
    assert linked_notes(db, "c1") == []


def test_reply_times_walk_the_conversation_index(db):
    selects, plans = statements_and_plans(db, lambda: reply_times(db, "c1"))

    assert len(selects) == 1
    assert any("USING INDEX idx_msgs_conv_ts" in step for step in plans[0]), plans
    assert len(plans[0]) == 1, plans  # No scan and no separate sort.


def test_linked_notes_walk_the_keyword_index_and_never_read_the_body(db):
    selects, plans = statements_and_plans(db, lambda: linked_notes(db, "c1"))

    assert len(selects) == 1
    assert "content" not in selects[0] and "*" not in selects[0]
    assert any("USING INDEX idx_notekw_kw" in step for step in plans[0]), plans
    assert not any(step.startswith("SCAN") for step in plans[0]), plans
