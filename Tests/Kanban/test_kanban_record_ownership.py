"""The owning backend participates in every generated Kanban record ID."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_chatbook.Kanban_Interop.kanban_scope_service import KanbanScopeService
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService


@pytest.mark.bootstrap_profile
async def test_public_scope_distinguishes_equal_board_ids_and_nested_local_rows(
    tmp_path,
):
    remote = {"id": 1, "name": "Remote"}
    scope = KanbanScopeService(
        local_service=LocalKanbanService(db_path=tmp_path / "kanban.db"),
        server_service=SimpleNamespace(
            create_board=AsyncMock(return_value=remote),
            get_board=AsyncMock(return_value=remote),
            list_boards=AsyncMock(return_value={"boards": [remote]}),
        ),
    )
    for backend in ("local", "server"):
        board = await scope.create_board(
            {"name": backend, "client_id": backend}, mode=backend
        )
        detail = await scope.get_board(board["id"], mode=backend)
        listing = await scope.list_boards(mode=backend)
        for item in (board, detail, listing["boards"][0]):
            assert item["backend"] == backend
            assert item["record_id"] == f"{backend}:kanban_board:1"
    column = await scope.create_list(
        1, {"name": "Todo", "client_id": "column"}, mode="local"
    )
    card = await scope.create_card(
        column["id"], {"title": "Local card", "client_id": "card"}, mode="local"
    )
    exported = await scope.export_board(1, {}, mode="local")
    assert exported["board"]["record_id"] == "local:kanban_board:1"
    assert (
        exported["lists"][0]["record_id"]
        == column["record_id"]
        == "local:kanban_list:1"
    )
    assert (
        exported["lists"][0]["cards"][0]["record_id"]
        == card["record_id"]
        == "local:kanban_card:1"
    )


async def test_adapter_supplied_custom_record_identity_is_preserved():
    service = SimpleNamespace(
        get_board=AsyncMock(return_value={"id": 1, "record_id": "external-ref"})
    )
    result = await KanbanScopeService(local_service=service).get_board(1, mode="local")
    assert result["record_id"] == "external-ref"
    assert result["backend"] == "local"
