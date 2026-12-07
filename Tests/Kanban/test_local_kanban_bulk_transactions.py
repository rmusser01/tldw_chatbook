"""Atomic bulk operations preserve card state and activity across a failed request."""

import sqlite3

import pytest

from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService


def read_store(path):
    with sqlite3.connect(path) as conn:
        return (
            conn.execute(
                "SELECT id,list_id,position,is_archived,is_deleted,version FROM kanban_cards ORDER BY id"
            ).fetchall(),
            conn.execute(
                "SELECT card_id,label_id FROM kanban_card_labels ORDER BY card_id,label_id"
            ).fetchall(),
            conn.execute(
                "SELECT id,action_type,card_id FROM kanban_activities ORDER BY id"
            ).fetchall(),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["move", "archive", "unarchive", "delete", "label"]
)
async def test_failed_bulk_write_rolls_back_and_valid_retry_writes_every_card(
    tmp_path, operation
):
    path = tmp_path / "bulk.db"
    service = LocalKanbanService(db_path=path)
    board = await service.create_board({"name": "Project", "client_id": "fixture"})
    origin = await service.create_list(
        board["id"], {"name": "Original", "client_id": "fixture"}
    )
    target = await service.create_list(
        board["id"], {"name": "Target", "client_id": "fixture"}
    )
    ids = [
        (
            await service.create_card(
                origin["id"], {"title": title, "client_id": "fixture"}
            )
        )["id"]
        for title in ("First", "Second")
    ]
    args = {}
    if operation == "move":
        args["target_list_id"] = target["id"]
    if operation == "unarchive":
        for card in ids:
            await service.archive_card(card)
    if operation == "label":
        label = await service.create_label(
            board["id"], {"name": "Today", "color": "red"}
        )
        args["add_label_ids"] = [label["id"]]
    mutate = getattr(service, f"bulk_{operation}_cards")
    before = read_store(path)
    with pytest.raises(ValueError, match="not_found"):
        await mutate({"card_ids": [ids[0], 999_999], **args})
    assert read_store(path) == before
    assert (await mutate({"card_ids": ids, **args}))["success"] is True
    cards, labels, activities = read_store(path)
    assert [row[2] for row in activities[len(before[2]) :]] == ids
    if operation == "move":
        assert [row[1] for row in cards] == [target["id"], target["id"]]
    elif operation == "archive":
        assert [row[3] for row in cards] == [1, 1]
    elif operation == "unarchive":
        assert [row[3] for row in cards] == [0, 0]
    elif operation == "delete":
        assert [row[4] for row in cards] == [1, 1]
    else:
        assert labels == [(card, label["id"]) for card in ids]
