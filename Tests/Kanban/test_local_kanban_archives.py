"""Local board archives preserve complete content and commit as a unit."""

import sqlite3

import pytest

from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService


async def make_card(store, count=0):
    board = await store.create_board({"name": "Original", "client_id": "fixture"})
    column = await store.create_list(
        board["id"], {"name": "Doing", "client_id": "fixture"}
    )
    card = await store.create_card(
        column["id"],
        {
            "title": "Scheduled",
            "client_id": "fixture",
            "start_date": "2026-12-03T00:00:00Z",
            "due_date": "2026-12-10T00:00:00Z",
        },
    )
    await store.update_card(card["id"], {"due_complete": True})
    await store.add_card_link(
        card["id"], {"linked_type": "note", "linked_id": "existing-note"}
    )
    await store.add_card_link(card["id"], {"linked_type": "media", "linked_id": "12"})
    await store.create_card(
        column["id"], {"title": "Unscheduled", "client_id": "fixture"}
    )
    with store.transaction() as conn:
        conn.executemany(
            "INSERT INTO kanban_comments (uuid,card_id,content,created_at,updated_at) VALUES (?,?,?,'2026-12-01','2026-12-01')",
            [(f"fixture-{i}", card["id"], f"Comment {i}") for i in range(count)],
        )
    return board["id"]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_imported_card_links_to_an_existing_note_without_copying_it(tmp_path):
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    notes = CharactersRAGDB(str(tmp_path / "notes.db"), client_id="fixture")
    try:
        assert (
            notes.add_note("Existing", "Preserved", note_id="existing-note")
            == "existing-note"
        )
        store = LocalKanbanService(db_path=tmp_path / "kanban.db")
        board = await make_card(store)
        exported = await store.export_board(board)
        restored = await store.import_board({"data": exported})
        copied = (await store.export_board(restored["board"]["id"]))["lists"][0][
            "cards"
        ][0]
        note_link = next(
            link for link in copied["links"] if link["linked_type"] == "note"
        )
        assert notes.get_note_by_id(note_link["linked_id"])["content"] == "Preserved"
        assert notes.count_notes() == 1
    finally:
        notes.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 100, 105])
async def test_archive_round_trip_preserves_all_comments_and_card_fields(
    tmp_path, count, monkeypatch
):
    store = LocalKanbanService(db_path=tmp_path / "archive.db")
    board_id = await make_card(store, count)
    statements = []
    connect = store.connect

    def trace():
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "connect", trace)
    archive = await store.export_board(board_id)
    first, second = archive["lists"][0]["cards"]
    expected_comments = [f"Comment {i}" for i in range(count)]
    assert [row["content"] for row in first["comments"]] == expected_comments
    comment_reads = [
        sql
        for sql in statements
        if sql.lstrip().upper().startswith("SELECT")
        and "FROM KANBAN_COMMENTS" in sql.upper()
    ]
    assert len(comment_reads) <= 2 + 2 * (count // 100 + 2)
    result = await store.import_board({"data": archive, "board_name": "Restored"})
    restored = await store.export_board(result["board"]["id"])
    copied, unscheduled = restored["lists"][0]["cards"]
    assert copied["id"] != first["id"]
    for key in ("start_date", "due_date", "due_complete"):
        assert copied[key] == first[key]
        assert unscheduled[key] == second[key]
    assert [
        (link["linked_type"], link["linked_id"], link["card_id"])
        for link in copied["links"]
    ] == [("note", "existing-note", copied["id"]), ("media", "12", copied["id"])]
    assert [(row["content"], row["card_id"]) for row in copied["comments"]] == [
        (content, copied["id"]) for content in expected_comments
    ]


@pytest.mark.asyncio
async def test_failed_archive_import_rolls_back_children_and_corrected_retry_imports_once(
    tmp_path,
):
    path = tmp_path / "store.db"
    store = LocalKanbanService(db_path=path)
    board_id = await make_card(store)
    archive = await store.export_board(board_id)
    cards = archive["lists"][0]["cards"]
    cards.append({"description": "missing title"})

    def counts():
        with sqlite3.connect(path) as conn:
            return tuple(
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in (
                    "kanban_boards",
                    "kanban_lists",
                    "kanban_cards",
                    "kanban_card_links",
                    "kanban_activities",
                )
            )

    before = counts()
    with pytest.raises((ValueError, KeyError)):
        await store.import_board({"data": archive, "board_name": "Retry"})
    assert counts() == before
    cards[-1]["title"] = "Corrected"
    reopened = LocalKanbanService(db_path=path)
    await reopened.import_board({"data": archive, "board_name": "Retry"})
    assert [item["name"] for item in (await reopened.list_boards())["boards"]].count(
        "Retry"
    ) == 1
