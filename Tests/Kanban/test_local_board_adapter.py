"""Tests for KanbanBoardSource protocol and LocalKanbanBoardAdapter."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from tldw_chatbook.Kanban_Interop.board_source import (
    CardCreatePayload,
    CardUpdatePayload,
    KanbanBoardSource,
    ReadOnlyBoardError,
    StaleCardConflictError,
)
from tldw_chatbook.Kanban_Interop.local_board_adapter import (
    DEFAULT_LABEL_COLOR,
    DEFAULT_LOCAL_BOARD_NAME,
    DEFAULT_LOCAL_COLUMNS,
    LOCAL_PRIORITIES,
    LocalKanbanBoardAdapter,
)
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.UI.Kanban.board_models import BoardCapabilities, BoardRef


@pytest.mark.asyncio
async def test_local_db_exists_and_lazy_skip_do_not_create_db_file(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tldw_chatbook_kanban.db"
    service = LocalKanbanService(db_path=db_path)
    adapter = LocalKanbanBoardAdapter(service)

    assert adapter.local_db_exists() is False
    assert await adapter.list_boards(allow_lazy_skip=True) == []
    assert not db_path.exists()

    # Lazy getter must not be invoked when db_path is absent on disk.
    getter_calls: list[int] = []

    def _fail_if_called() -> LocalKanbanService:
        getter_calls.append(1)
        raise AssertionError("service_getter should not be called on lazy skip")

    lazy_db_path = tmp_path / "lazy_kanban.db"
    lazy_adapter = LocalKanbanBoardAdapter(
        db_path=lazy_db_path,
        service_getter=_fail_if_called,
    )
    assert lazy_adapter.local_db_exists() is False
    assert await lazy_adapter.list_boards(allow_lazy_skip=True) == []
    assert getter_calls == []
    assert not lazy_db_path.exists()

    # In-memory services report local_db_exists() == True.
    mem_service = LocalKanbanService(db_path=":memory:")
    mem_adapter = LocalKanbanBoardAdapter(mem_service)
    assert mem_adapter.local_db_exists() is True

    # Protocol & error hierarchy sanity.
    assert isinstance(adapter, KanbanBoardSource)
    assert issubclass(ReadOnlyBoardError, PermissionError)
    assert issubclass(StaleCardConflictError, RuntimeError)

    # Boot import budget (ADR-097 / TASK-21107): importing board_source and
    # local_board_adapter must NOT pull in tldw_api.kanban_schemas.
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import tldw_chatbook.Kanban_Interop.board_source; "
                "import tldw_chatbook.Kanban_Interop.local_board_adapter; "
                "assert 'tldw_chatbook.tldw_api.kanban_schemas' not in sys.modules, "
                "'kanban_schemas must not be imported at module top level'"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.asyncio
async def test_bootstrap_board_column_management_and_disambiguation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "kanban.db"
    service = LocalKanbanService(db_path=db_path)
    adapter = LocalKanbanBoardAdapter(service)

    board_ref = await adapter.bootstrap_default_board()
    assert board_ref.source_kind == "local"
    assert board_ref.origin == "local_db"
    assert board_ref.name == DEFAULT_LOCAL_BOARD_NAME
    assert board_ref.board_key.startswith("local:")
    assert adapter.local_db_exists() is True

    # Idempotent bootstrap returns existing board rather than duplicating.
    second_bootstrap = await adapter.bootstrap_default_board()
    assert second_bootstrap.board_key == board_ref.board_key

    snapshot = await adapter.load_snapshot(board_ref)
    assert snapshot.board_name == DEFAULT_LOCAL_BOARD_NAME
    assert snapshot.statuses == DEFAULT_LOCAL_COLUMNS
    assert snapshot.available_priorities == LOCAL_PRIORITIES
    assert snapshot.capabilities == BoardCapabilities.local_default()
    assert snapshot.board_ref == board_ref
    assert set(snapshot.column_ids.keys()) == set(DEFAULT_LOCAL_COLUMNS)

    # Create, rename, and archive a second board.
    other = await adapter.create_board("Work", columns=("Backlog", "Active"))
    assert other.name == "Work"
    renamed_other = await adapter.rename_board(other, "Engineering")
    assert renamed_other.name == "Engineering"
    boards = await adapter.list_boards()
    assert {b.name for b in boards} == {DEFAULT_LOCAL_BOARD_NAME, "Engineering"}
    await adapter.archive_board(renamed_other)
    boards_after_archive = await adapter.list_boards()
    assert [b.name for b in boards_after_archive] == [DEFAULT_LOCAL_BOARD_NAME]

    # Column management: create, rename, reorder, archive.
    upcoming_id = await adapter.create_column(board_ref, "Upcoming")
    await adapter.rename_column(board_ref, upcoming_id, "Next Up")
    snap = await adapter.load_snapshot(board_ref)
    assert snap.statuses == ("To Do", "Doing", "Done", "Next Up")

    reordered_ids = [
        snap.list_ids["Next Up"],
        snap.list_ids["To Do"],
        snap.list_ids["Doing"],
        snap.list_ids["Done"],
    ]
    await adapter.reorder_columns(board_ref, reordered_ids)
    snap_reordered = await adapter.load_snapshot(board_ref)
    assert snap_reordered.statuses == ("Next Up", "To Do", "Doing", "Done")

    await adapter.archive_column(board_ref, upcoming_id)
    snap_after_archive = await adapter.load_snapshot(board_ref)
    assert snap_after_archive.statuses == ("To Do", "Doing", "Done")

    # Duplicate column name disambiguation preserves exact literal-name rules:
    # Existing "Done", plus duplicate "Done", plus literal "Done (2)" ->
    # duplicate skips reserved "Done (2)" and becomes "Done (3)".
    dup_board = await adapter.create_board(
        "Dupes", columns=("Done", "Done", "Done (2)")
    )
    dup_snap = await adapter.load_snapshot(dup_board)
    assert dup_snap.statuses == ("Done", "Done (3)", "Done (2)")

    simple_dup_board = await adapter.create_board("SimpleDup", columns=("Done", "Done"))
    simple_dup_snap = await adapter.load_snapshot(simple_dup_board)
    assert simple_dup_snap.statuses == ("Done", "Done (2)")

    # Read-only BoardRef refuses mutations with ReadOnlyBoardError.
    ro_ref = BoardRef(
        board_key=board_ref.board_key,
        source_kind="local",
        name=board_ref.name,
        read_only=True,
    )
    with pytest.raises(ReadOnlyBoardError):
        await adapter.create_column(ro_ref, "Blocked")
    with pytest.raises(ReadOnlyBoardError):
        await adapter.create_card(
            ro_ref, CardCreatePayload(title="Nope", status="To Do")
        )


@pytest.mark.asyncio
async def test_full_card_crud_labels_checklists_reorder_move_archive_delete(
    tmp_path: Path,
) -> None:
    service = LocalKanbanService(db_path=tmp_path / "kanban.db")
    adapter = LocalKanbanBoardAdapter(service)
    board_ref = await adapter.bootstrap_default_board()

    # Create card with rich metadata and auto-created labels.
    card1 = await adapter.create_card(
        board_ref,
        CardCreatePayload(
            title="Implement adapter",
            status="To Do",
            description="Write unified local adapter",
            priority="high",
            due_date="2026-12-31",
            labels=("backend", "kanban"),
        ),
    )
    assert card1.title == "Implement adapter"
    assert card1.status == "To Do"
    assert card1.description == "Write unified local adapter"
    assert card1.priority == "high"
    assert card1.due_date is not None and card1.due_date.startswith("2026-12-31")
    assert set(card1.labels) == {"backend", "kanban"}

    # Verify auto-created labels received DEFAULT_LABEL_COLOR.
    board_id = int(board_ref.board_key.split(":", 1)[1])
    raw_labels = (await service.list_labels(board_id))["labels"]
    assert {lbl["name"]: lbl["color"] for lbl in raw_labels} == {
        "backend": DEFAULT_LABEL_COLOR,
        "kanban": DEFAULT_LABEL_COLOR,
    }

    # Update card: change title, description, priority, due_date, sync labels.
    updated = await adapter.update_card(
        board_ref,
        card1.id,
        CardUpdatePayload(
            title="Implement local adapter",
            description="Updated description",
            priority="urgent",
            due_date="2027-01-15",
            labels=("kanban", "shipping"),
        ),
    )
    assert updated.title == "Implement local adapter"
    assert updated.description == "Updated description"
    assert updated.priority == "urgent"
    assert updated.due_date is not None and updated.due_date.startswith("2027-01-15")
    assert set(updated.labels) == {"kanban", "shipping"}

    # Explicitly clear priority and due_date (COALESCE trap regression check!).
    cleared = await adapter.update_card(
        board_ref,
        card1.id,
        CardUpdatePayload(clear_priority=True, clear_due_date=True),
    )
    assert cleared.priority is None
    assert cleared.due_date is None

    # Add checklist items (auto-creating default "Checklist") and toggle one.
    with_item1 = await adapter.add_checklist_item(
        board_ref, card1.id, "Write unit tests"
    )
    assert len(with_item1.checklists) == 1
    assert with_item1.checklist_total == 1
    assert with_item1.checklist_done == 0
    item1 = with_item1.checklists[0]
    assert item1.text == "Write unit tests"
    assert item1.checked is False

    with_item2 = await adapter.add_checklist_item(
        board_ref,
        card1.id,
        "Run targeted pytest",
        checklist_id=item1.checklist_id,
    )
    assert len(with_item2.checklists) == 2
    assert with_item2.checklist_total == 2
    assert with_item2.checklist_done == 0

    toggled = await adapter.toggle_checklist_item(
        board_ref,
        card1.id,
        item1.checklist_id,
        item1.item_id,
        True,
    )
    assert toggled.checklist_done == 1
    assert toggled.checklist_total == 2
    assert toggled.details_loaded is True
    assert [it.checked for it in toggled.checklists] == [True, False]

    # load_card_detail returns full checklist items and labels.
    detail = await adapter.load_card_detail(board_ref, card1.id)
    assert detail is not None
    assert detail.details_loaded is True
    assert detail.checklist_done == 1
    assert detail.checklist_total == 2
    assert len(detail.checklists) == 2
    assert set(detail.labels) == {"kanban", "shipping"}

    # Snapshot carries batched labels and checklist progress counts.
    snap = await adapter.load_snapshot(board_ref)
    snap_card = snap.columns["To Do"][0]
    assert snap_card.id == card1.id
    assert snap_card.checklist_done == 1
    assert snap_card.checklist_total == 2
    assert set(snap_card.labels) == {"kanban", "shipping"}
    assert set(snap.available_labels) == {"backend", "kanban", "shipping"}

    # Create second card in "To Do" and reorder cards within column.
    card2 = await adapter.create_card(
        board_ref, CardCreatePayload(title="Second card", status="To Do")
    )
    snap_before_reorder = await adapter.load_snapshot(board_ref)
    assert [c.id for c in snap_before_reorder.columns["To Do"]] == [card1.id, card2.id]

    await adapter.reorder_cards(board_ref, "To Do", [card2.id, card1.id])
    snap_after_reorder = await adapter.load_snapshot(board_ref)
    assert [c.id for c in snap_after_reorder.columns["To Do"]] == [card2.id, card1.id]

    # Move card1 to "Doing".
    moved = await adapter.move_card(board_ref, card1.id, "Doing")
    assert moved.status == "Doing"
    snap_after_move = await adapter.load_snapshot(board_ref)
    assert [c.id for c in snap_after_move.columns["To Do"]] == [card2.id]
    assert [c.id for c in snap_after_move.columns["Doing"]] == [card1.id]

    # Archive card2 -> disappears from active snapshot.
    await adapter.archive_card(board_ref, card2.id)
    snap_after_archive = await adapter.load_snapshot(board_ref)
    assert snap_after_archive.columns["To Do"] == ()

    # Delete card1 -> disappears from active snapshot and load_card_detail returns None.
    await adapter.delete_card(board_ref, card1.id)
    snap_after_delete = await adapter.load_snapshot(board_ref)
    assert snap_after_delete.columns["Doing"] == ()
    assert await adapter.load_card_detail(board_ref, card1.id) is None


@pytest.mark.asyncio
async def test_load_snapshot_batches_labels_and_checklist_counts_without_n_plus_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = LocalKanbanService(db_path=tmp_path / "batch.db")
    adapter = LocalKanbanBoardAdapter(service)
    board_ref = await adapter.bootstrap_default_board()

    # Populate 15 cards across 3 columns with labels and checklists.
    created_ids: list[str] = []
    for idx in range(15):
        status = DEFAULT_LOCAL_COLUMNS[idx % 3]
        card = await adapter.create_card(
            board_ref,
            CardCreatePayload(
                title=f"Card {idx}",
                status=status,
                labels=(f"lbl-{idx % 4}", "shared"),
            ),
        )
        created_ids.append(card.id)
        updated = await adapter.add_checklist_item(board_ref, card.id, f"Step A {idx}")
        item_a = updated.checklists[0]
        await adapter.add_checklist_item(
            board_ref, card.id, f"Step B {idx}", checklist_id=item_a.checklist_id
        )
        if idx % 2 == 0:
            await adapter.toggle_checklist_item(
                board_ref, card.id, item_a.checklist_id, item_a.item_id, True
            )

    # Instrument service.connect to verify O(lists) connections (zero N+1 per card)
    # and confirm every opened connection is closed cleanly.
    opened_connections: list[sqlite3.Connection] = []
    real_connect = service.connect

    def _counting_connect() -> sqlite3.Connection:
        conn = real_connect()
        opened_connections.append(conn)
        return conn

    monkeypatch.setattr(service, "connect", _counting_connect)

    snapshot = await adapter.load_snapshot(board_ref)

    # 3 columns: get_board (1) + list_lists (1) + 3x list_cards (3) + 1 batched conn = 6.
    # Must be strictly far below card count (15) to prove zero N+1 per card.
    assert len(opened_connections) <= 6, (
        f"Expected batched snapshot loading (<= 6 connections), "
        f"got {len(opened_connections)} for 15 cards"
    )

    # Verify every connection opened during load_snapshot was closed.
    for conn in opened_connections:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    # Verify all 15 cards have accurate batched labels and checklist progress.
    all_cards = [
        card
        for status in snapshot.statuses
        for card in snapshot.columns[status]
    ]
    assert len(all_cards) == 15
    cards_by_id = {card.id: card for card in all_cards}
    for idx, cid in enumerate(created_ids):
        card = cards_by_id[cid]
        assert set(card.labels) == {f"lbl-{idx % 4}", "shared"}
        assert card.checklist_total == 2
        assert card.checklist_done == (1 if idx % 2 == 0 else 0)
