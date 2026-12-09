"""Kanban board view-models, widgets, and screen (TASK-18934).

Pins the ported-from-backlog-md-py pure logic: filtering, selection
preservation across refreshes, and column/row movement math — plus the
screen's registration contract (shell destination, lockstep shortcut,
route resolution).
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Input

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.UI.Kanban.board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
    FilterState,
    SelectionState,
    filter_snapshot,
    select_after_refresh,
)
from tldw_chatbook.UI.Kanban.kanban_board_screen import (
    KanbanBoardScreen,
    SnapshotLoader,
)


@pytest.mark.asyncio
async def test_default_snapshot_only_loads_the_selected_boards_children(
    tmp_path, monkeypatch
):
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService

    store = LocalKanbanService(db_path=tmp_path / "kanban.db")
    app = _FakeAppInstance()
    app.local_kanban_service = store
    screen = KanbanBoardScreen(app)
    assert (await screen._default_snapshot_loader()).board_id is None
    selected = await store.create_board({"name": "Selected", "client_id": "fixture"})
    column = await store.create_list(
        selected["id"], {"name": "Doing", "client_id": "fixture"}
    )
    await store.create_card(column["id"], {"title": "Visible", "client_id": "fixture"})
    statements = []
    connect = store.connect

    def trace():
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(store, "connect", trace)
    for target in (1, 100):
        with store.transaction() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO kanban_boards (uuid, name, created_at, updated_at) VALUES (?, 'Earlier', '2000', '2000')",
                [(f"earlier-{i}",) for i in range(target)],
            )
        statements.clear()
        snapshot = await screen._default_snapshot_loader()
        assert snapshot.board_id == selected["id"]
        assert [card.title for card in snapshot.columns["Doing"]] == ["Visible"]
        counts = [sql for sql in statements if "COUNT(*)" in sql.upper()]
        if target == 1:
            first_counts = counts
        else:
            assert counts == first_counts
    summary = (await store.list_boards(limit=1))["boards"][0]
    assert (summary["list_count"], summary["card_count"]) == (1, 1)


def _card(card_id: int | str, title: str = "Card", description: str = "") -> CardView:
    return CardView(
        id=card_id, list_id=0, title=title, status="", description=description
    )


def _snapshot(
    columns: dict[str, tuple[CardView, ...]],
    *,
    board_name: str = "Personal",
    list_ids: dict[str, int] | None = None,
) -> BoardSnapshot:
    # Match the real loader's contract: a card's ``status`` IS its column.
    normalized = {
        status: tuple(replace(card, status=status) for card in cards)
        for status, cards in columns.items()
    }
    return BoardSnapshot(
        board_id=1,
        board_name=board_name,
        statuses=tuple(normalized),
        columns=normalized,
        list_ids=list_ids or {},
    )


class TestFilterSnapshot:
    def test_text_filter_matches_id_title_and_description(self) -> None:
        snapshot = _snapshot(
            {
                "To Do": (
                    _card("task-1", "Alpha search"),
                    _card("task-2", "Beta"),
                    _card("task-3", "Gamma", description="mentions search term"),
                )
            }
        )

        visible = filter_snapshot(snapshot, FilterState(text="search"))

        assert [card.id for card in visible.columns["To Do"]] == ["task-1", "task-3"]

    def test_empty_filter_returns_everything(self) -> None:
        snapshot = _snapshot({"To Do": (_card("task-1"),)})

        visible = filter_snapshot(snapshot, FilterState())

        assert visible.columns == snapshot.columns

    def test_filter_snapshot_narrows_by_priority_label_assignee_milestone_and_display_id(
        self,
    ) -> None:
        c1 = CardView(
            id="TASK-1",
            list_id="To Do",
            title="Auth fix",
            status="To Do",
            priority="High",
            labels=("Security", "Backend"),
            assignees=("@alice",),
            milestone="v1.2",
        )
        c2 = CardView(
            id=42,
            list_id=1,
            title="Docs",
            status="To Do",
            priority="low",
            labels=("docs",),
        )
        snap = _snapshot({"To Do": (c1, c2)})

        by_prio = filter_snapshot(snap, FilterState(priority="high"))
        assert [c.id for c in by_prio.columns["To Do"]] == ["TASK-1"]

        by_label = filter_snapshot(snap, FilterState(label="DOCS"))
        assert [c.id for c in by_label.columns["To Do"]] == ["42"]

        by_assignee = filter_snapshot(snap, FilterState(text="@ALICE"))
        assert [c.id for c in by_assignee.columns["To Do"]] == ["TASK-1"]

        by_milestone = filter_snapshot(snap, FilterState(text="V1.2"))
        assert [c.id for c in by_milestone.columns["To Do"]] == ["TASK-1"]

        by_display_id = filter_snapshot(snap, FilterState(text="#42"))
        assert [c.id for c in by_display_id.columns["To Do"]] == ["42"]

        combined = filter_snapshot(
            snap, FilterState(text="auth", priority="high", label="backend")
        )
        assert [c.id for c in combined.columns["To Do"]] == ["TASK-1"]

        mismatch = filter_snapshot(
            snap, FilterState(text="auth", priority="low")
        )
        assert mismatch.columns["To Do"] == ()


class TestViewModels:
    def test_card_view_normalizes_int_and_string_ids(self) -> None:
        local_card = CardView(id=42, list_id=1, title="Local", status="To Do")
        md_card = CardView(id="TASK-38697", list_id="To Do", title="MD", status="To Do")
        assert local_card.id == "42"
        assert local_card.display_id == "#42"
        assert md_card.id == "TASK-38697"
        assert md_card.display_id == "TASK-38697"

    def test_selection_state_normalizes_non_none_card_id_to_str(self) -> None:
        sel = SelectionState(card_id=42, status="To Do", row=0)
        assert sel.card_id == "42"
        empty = SelectionState()
        assert empty.card_id is None

    def test_board_capabilities_local_default_vs_backlog_md(self) -> None:
        local_caps = BoardCapabilities.local_default()
        assert local_caps.can_manage_columns is True
        assert local_caps.can_edit_due_date is True
        assert local_caps.can_edit_assignees is False
        assert local_caps.can_edit_milestone is False
        assert local_caps.can_reorder_cards is True
        assert local_caps.can_delete_cards is True
        assert local_caps.can_add_checklist_items is True
        assert local_caps.read_only is False

        md_rw = BoardCapabilities.backlog_md()
        assert md_rw.can_manage_columns is False
        assert md_rw.can_edit_due_date is False
        assert md_rw.can_edit_assignees is True
        assert md_rw.can_edit_milestone is True
        assert md_rw.can_reorder_cards is True
        assert md_rw.can_delete_cards is False
        assert md_rw.can_add_checklist_items is True
        assert md_rw.read_only is False

        md_ro = BoardCapabilities.backlog_md(read_only=True)
        assert md_ro.can_manage_columns is False
        assert md_ro.can_edit_due_date is False
        assert md_ro.can_edit_assignees is False
        assert md_ro.can_edit_milestone is False
        assert md_ro.can_reorder_cards is False
        assert md_ro.can_delete_cards is False
        assert md_ro.can_add_checklist_items is False
        assert md_ro.read_only is True

    def test_board_ref_checklist_item_and_snapshot_defaults(self) -> None:
        ref = BoardRef(board_key="local:1", source_kind="local", name="Personal")
        assert ref.read_only is False
        assert ref.origin == "local_db"
        assert ref.project_root is None

        item = ChecklistItemView(
            checklist_id="AC",
            checklist_name="Acceptance Criteria",
            item_id="#1",
            text="Works",
            checked=True,
        )
        card = CardView(
            id="TASK-1",
            list_id="To Do",
            title="Test",
            status="To Do",
            checklists=(item,),
            checklist_done=1,
            checklist_total=1,
            position=1.5,
            source_path="backlog/tasks/task-1.md",
            details_loaded=False,
        )
        snap = BoardSnapshot(
            board_id=None,
            board_name="Repo",
            statuses=("To Do",),
            columns={"To Do": (card,)},
            board_ref=ref,
        )
        assert snap.column_ids == {}
        assert snap.available_labels == ()
        assert snap.available_priorities == ("low", "medium", "high", "urgent")
        assert snap.capabilities == BoardCapabilities.local_default()
        assert snap.parse_warnings == ()

    def test_kanban_nav_context_constants_exist(self) -> None:
        from tldw_chatbook.Constants import (
            KANBAN_NAV_CONTEXT_BOARD_KEY,
            KANBAN_NAV_CONTEXT_CARD_ID,
            KANBAN_NAV_CONTEXT_COLUMN,
        )

        assert KANBAN_NAV_CONTEXT_BOARD_KEY == "kanban_board_key"
        assert KANBAN_NAV_CONTEXT_COLUMN == "kanban_column"
        assert KANBAN_NAV_CONTEXT_CARD_ID == "kanban_card_id"


class TestSelectAfterRefresh:
    def test_selected_task_is_preserved_when_it_survives(self) -> None:
        before = _snapshot({"To Do": (_card("task-1"), _card("task-2"))})
        after = _snapshot({"To Do": (_card("task-2"), _card("task-3"))})

        selection = select_after_refresh(
            before, after, SelectionState(card_id="task-2", status="To Do", row=0)
        )

        assert selection == SelectionState(card_id="task-2", status="To Do", row=0)

    def test_vanished_task_falls_back_to_same_row_same_column(self) -> None:
        before = _snapshot({"To Do": (_card("task-1"), _card("task-2"))})
        after = _snapshot({"To Do": (_card("task-9", "a"), _card("task-8", "b"))})

        selection = select_after_refresh(
            before, after, SelectionState(card_id="task-2", status="To Do", row=1)
        )

        assert selection.card_id == "task-8"
        assert selection.row == 1

    def test_vanished_column_walks_forward_then_backward(self) -> None:
        before = _snapshot(
            {"To Do": (_card("task-1"),), "Doing": (), "Done": (_card("task-9"),)}
        )
        after = _snapshot(
            {"Other": (_card("task-5"),), "Doing": (), "Done": (_card("task-9"),)}
        )

        selection = select_after_refresh(
            before, after, SelectionState(card_id="task-1", status="To Do", row=0)
        )

        # "To Do" is gone; the walk finds the next column WITH a card.
        assert selection.card_id == "task-9"
        assert selection.status == "Done"


class TestColumnRowMath:
    def test_column_movement_skips_empty_columns(self) -> None:
        from tldw_chatbook.UI.Kanban.kanban_board_screen import next_column_selection

        snapshot = _snapshot(
            {
                "To Do": (_card("task-1"),),
                "Doing": (),
                "Done": (_card("task-9"),),
            }
        )

        selection = next_column_selection(
            snapshot, SelectionState(card_id="task-1", status="To Do", row=0), +1
        )

        assert selection is not None
        assert selection.status == "Done"
        assert selection.card_id == "task-9"

    def test_row_movement_clamps_to_column_bounds(self) -> None:
        from tldw_chatbook.UI.Kanban.kanban_board_screen import (
            moved_row_selection,
        )

        snapshot = _snapshot({"To Do": (_card("task-1"), _card("task-2"))})

        down = moved_row_selection(
            snapshot, SelectionState(card_id="task-1", status="To Do", row=0), +1
        )
        clamped = moved_row_selection(snapshot, down, +5)

        assert down.card_id == "task-2"
        assert clamped.card_id == "task-2"
        assert clamped.row == 1


class TestRegistration:
    def test_kanban_destination_is_registered_in_lockstep(self) -> None:
        from tldw_chatbook.UI.Navigation.shell_destinations import (
            SHELL_DESTINATION_ORDER,
            SHELL_DESTINATION_SHORTCUTS,
        )

        ids = [destination.destination_id for destination in SHELL_DESTINATION_ORDER]
        assert "kanban" in ids
        kanban_position = ids.index("kanban")
        # Keeps its lockstep slot right after Plugins (ADR-299/152/376/386).
        assert kanban_position == ids.index("plugins") + 1
        assert SHELL_DESTINATION_SHORTCUTS["kanban"] == "f9"
        # Lockstep: every destination has a shortcut and vice versa.
        assert set(ids) == set(SHELL_DESTINATION_SHORTCUTS)

    def test_route_resolves_to_the_kanban_screen_class(self) -> None:
        from tldw_chatbook.UI.Navigation.screen_registry import _SCREEN_ROUTES

        route = _SCREEN_ROUTES.get("kanban")
        assert route is not None
        assert route.module_path == "tldw_chatbook.UI.Kanban.kanban_board_screen"
        assert route.class_name == "KanbanBoardScreen"

    def test_tab_constant_exists_and_matches_route(self) -> None:
        from tldw_chatbook.Constants import TAB_KANBAN

        assert TAB_KANBAN == "kanban"


class _KanbanHarness(ConsolidatedCSSApp[None]):
    """Mounts the board screen with an injected snapshot loader."""

    def __init__(self, loader: SnapshotLoader) -> None:
        super().__init__()
        self._loader = loader

    def compose(self) -> ComposeResult:
        screen = KanbanBoardScreen(
            app_instance=_FakeAppInstance(), screen_name="kanban"
        )
        screen.snapshot_loader = self._loader
        yield screen


class _FakeAppInstance:
    """Minimal app stand-in: no kanban service (loader is injected)."""

    local_kanban_service = None


@pytest.mark.asyncio
@private_profile_test
async def test_board_screen_renders_columns_and_navigates_by_keyboard(
    request,
) -> None:
    """AC#2/AC#6: keyboard-first navigation with no mouse dependency —
    rows move within a column, column moves skip empty columns, and the
    inspector tracks the selection."""
    from textual.widgets import Static

    board = _snapshot(
        {
            "To Do": (_card(1, "first"), _card(2, "second")),
            "Doing": (),
            "Done": (_card(3, "Done card"),),
        }
    )

    async def loader() -> BoardSnapshot:
        return board

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.1)
        screen = app.query_one(KanbanBoardScreen)
        # Wait for the async load worker to apply its snapshot.
        for _ in range(50):
            if screen.visible_snapshot is not None:
                break
            await pilot.pause(0.05)
        assert screen.visible_snapshot is not None
        columns = app.query(".kanban-board-column")
        assert len(columns) == 3

        # Selection starts on the first card of the first column.
        assert screen.selection.card_id == "1"

        screen.action_cursor_down()
        await pilot.pause()
        assert screen.selection.card_id == "2"

        # "Doing" is empty: moving right skips it to "Done".
        screen.action_cursor_right()
        await pilot.pause()
        await pilot.pause()
        assert screen.selection.status == "Done"
        assert screen.selection.card_id == "3"

        inspector_text = str(
            app.query_one("#kanban-card-inspector-text", Static).renderable
        )
        assert "Done card" in inspector_text


@pytest.mark.asyncio
@private_profile_test
async def test_board_screen_moves_card_to_adjacent_column_via_store(
    request,
) -> None:
    """shift+h/shift+l move the selected card through the store."""
    moves: list[tuple[int, dict]] = []
    board = _snapshot(
        {
            "To Do": (_card(1, "first"),),
            "Doing": (_card(2, "second"),),
        },
        list_ids={"To Do": 70, "Doing": 71},
    )

    class _RecordingService:
        async def move_card(self, card_id: int, request_data: dict) -> dict:
            moves.append((card_id, dict(request_data)))
            return {"id": card_id}

        async def first_active_board(self) -> dict:
            return {"id": 7, "name": "Board"}

        async def list_lists(self, board_id: int) -> dict:
            return {
                "lists": [
                    {"id": 70, "name": "To Do", "position": 0},
                    {"id": 71, "name": "Doing", "position": 1},
                ]
            }

        async def list_cards(self, list_id: int) -> dict:
            if list_id == 70:
                return {"cards": [{"id": 1, "list_id": 70, "title": "first"}]}
            return {"cards": [{"id": 2, "list_id": 71, "title": "second"}]}

    service = _RecordingService()

    async def loader() -> BoardSnapshot:
        return board

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.1)
        screen = app.query_one(KanbanBoardScreen)
        for _ in range(50):
            if screen.visible_snapshot is not None:
                break
            await pilot.pause(0.05)
        # Swap in the recording service for the mutation path.
        screen.app_instance.local_kanban_service = service
        assert screen.selection.card_id == "1"

        screen.action_move_card_right()
        await pilot.pause(0.2)

        assert moves == [(1, {"target_list_id": 71})]


@pytest.mark.asyncio
@private_profile_test
async def test_new_card_flow_bootstraps_and_creates_through_the_store(request) -> None:
    """The honest-empty-start story end to end: on an empty store `n`
    bootstraps exactly one board (double-tap guarded), the next `n` opens
    the modal in the focused column, typing + Enter creates the card
    through the store, and the refreshed board shows it."""
    created_boards: list[dict] = []
    created_lists: list[tuple[int, dict]] = []
    created_cards: list[tuple[int, dict]] = []

    class _RecordingService:
        async def create_board(self, request_data: dict) -> dict:
            created_boards.append(dict(request_data))
            return {"id": 7, "name": request_data.get("name")}

        async def create_list(self, board_id: int, request_data: dict) -> dict:
            created_lists.append((board_id, dict(request_data)))
            return {"id": 70 + len(created_lists), "name": request_data.get("name")}

        async def create_card(self, list_id: int, request_data: dict) -> dict:
            created_cards.append((list_id, dict(request_data)))
            return {"id": 500 + len(created_cards), "title": request_data.get("title")}

    service = _RecordingService()

    def _snapshot() -> BoardSnapshot:
        if not created_boards:
            return BoardSnapshot(
                board_id=None, board_name="Kanban", statuses=(), columns={}
            )
        names = ("To Do", "Doing", "Done")
        list_ids = {name: 70 + index for index, name in enumerate(names)}
        columns = {name: () for name in names}
        todo_cards = list(columns["To Do"])
        for index, (list_id, data) in enumerate(created_cards):
            todo_cards.append(
                CardView(
                    id=500 + index,
                    list_id=list_id,
                    title=str(data.get("title") or ""),
                    status="To Do",
                )
            )
        columns["To Do"] = tuple(todo_cards)
        return BoardSnapshot(
            board_id=7,
            board_name="Personal",
            statuses=names,
            columns=columns,
            list_ids=list_ids,
        )

    async def loader() -> BoardSnapshot:
        return _snapshot()

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause(0.1)
        screen = app.query_one(KanbanBoardScreen)
        for _ in range(50):
            if screen.visible_snapshot is not None:
                break
            await pilot.pause(0.05)
        screen.app_instance.local_kanban_service = service

        # Empty store: n bootstraps; a double-tap must not create two boards.
        screen.action_new_card()
        screen.action_new_card()
        await pilot.pause(0.3)
        assert len(created_boards) == 1
        assert created_boards[0]["name"] == "Personal"
        assert created_boards[0]["client_id"]
        assert [data["name"] for _board, data in created_lists] == [
            "To Do",
            "Doing",
            "Done",
        ]
        # The post-bootstrap refresh landed the new board.
        for _ in range(50):
            if screen.visible_snapshot and screen.visible_snapshot.statuses:
                break
            await pilot.pause(0.05)
        assert screen.visible_snapshot is not None
        assert screen.visible_snapshot.statuses == ("To Do", "Doing", "Done")

        # Populated board: n opens the modal focused on the first column.
        screen.action_new_card()
        await pilot.pause(0.2)
        # The modal is the current screen now; query through it (an
        # app-level query_one resolves against the default screen).
        from tldw_chatbook.UI.Kanban.kanban_board_screen import NewCardModal

        modal = app.screen
        assert isinstance(modal, NewCardModal)
        assert modal.column_name == "To Do"
        modal.query_one("#kanban-new-card-input", Input).focus()
        await pilot.pause(0.1)
        for character in "Hello":
            await pilot.press(character)
        await pilot.press("enter")
        await pilot.pause(0.3)

        assert len(created_cards) == 1
        assert created_cards[0][0] == 70
        assert created_cards[0][1]["title"] == "Hello"
        assert created_cards[0][1]["client_id"]


@pytest.mark.asyncio
async def test_real_store_columns_keep_cards_when_names_and_suffixes_collide(tmp_path):
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService

    service = LocalKanbanService(db_path=tmp_path / "kanban.db")
    board = await service.create_board(
        {"name": "Personal", "client_id": "board-control"}
    )
    stored_lists = []
    stored_cards = []
    for position, name in enumerate(
        ("Done", "Done", "Done (2)", "Done (3)", "Done (2)")
    ):
        column = await service.create_list(
            board["id"],
            {"name": name, "position": position, "client_id": f"list-{position}"},
        )
        stored_lists.append(column)
        stored_cards.append(
            await service.create_card(
                column["id"],
                {"title": f"Card {position}", "client_id": f"card-{position}"},
            )
        )
    app_instance = _FakeAppInstance()
    app_instance.local_kanban_service = service
    screen = KanbanBoardScreen(app_instance)

    snapshot = await screen._default_snapshot_loader()

    assert len(snapshot.statuses) == len(stored_lists)
    assert list(snapshot.list_ids.values()) == [column["id"] for column in stored_lists]
    assert [snapshot.columns[label][0].id for label in snapshot.statuses] == [
        str(card["id"]) for card in stored_cards
    ]
    # A generated label cannot take a literal name owned by a later list.
    assert snapshot.list_ids["Done (2)"] == stored_lists[2]["id"]
    assert snapshot.list_ids["Done (3)"] == stored_lists[3]["id"]
    destination = snapshot.list_ids[snapshot.statuses[1]]
    await screen._move_card_operation(stored_cards[0]["id"], destination)
    await screen._create_card_operation(destination, "New in duplicate column")
    refreshed = await screen._default_snapshot_loader()
    assert {card.title for card in refreshed.columns[refreshed.statuses[1]]} == {
        "Card 0",
        "Card 1",
        "New in duplicate column",
    }


@pytest.mark.asyncio
@private_profile_test
async def test_new_card_modal_renders_the_column_name_literally(request):
    from textual.widgets import Static
    from tldw_chatbook.UI.Kanban.kanban_board_screen import NewCardModal

    app = App()
    async with app.run_test(size=(80, 24)) as pilot:
        app.push_screen(NewCardModal("[bold]Done[/bold]"))
        await pilot.pause()
        label = app.screen.query_one("#kanban-new-card-label", Static)
        assert label.visual.plain == "New card in [bold]Done[/bold]"


@pytest.mark.asyncio
@private_profile_test
async def test_keyboard_bootstrap_and_create_use_real_local_store(request, tmp_path):
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.kanban_board_screen import NewCardModal

    service = LocalKanbanService(db_path=tmp_path / "kanban.db")

    class RealKanbanApp(ConsolidatedCSSApp[None]):
        def compose(self):
            app_instance = _FakeAppInstance()
            app_instance.local_kanban_service = service
            yield KanbanBoardScreen(app_instance)

    app = RealKanbanApp()
    async with app.run_test(size=(120, 30)) as pilot:
        screen = app.query_one(KanbanBoardScreen)
        await screen.workers.wait_for_complete()
        await pilot.press("n")
        await screen.workers.wait_for_complete()
        await pilot.pause()
        boards = (await service.list_boards())["boards"]
        assert len(boards) == 1
        columns = (await service.list_lists(boards[0]["id"]))["lists"]
        assert [column["name"] for column in columns] == ["To Do", "Doing", "Done"]
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(app.screen, NewCardModal)
        app.screen.query_one(Input).value = "Real card"
        await pilot.press("enter")
        await screen.workers.wait_for_complete()
        await pilot.pause()
        cards = (await service.list_cards(columns[0]["id"]))["cards"]
        assert [card["title"] for card in cards] == ["Real card"]
        client_ids = [
            boards[0]["client_id"],
            *(column["client_id"] for column in columns),
            cards[0]["client_id"],
        ]
        assert len(set(client_ids)) == 5


class _PushedKanbanHarness(ConsolidatedCSSApp[None]):
    def __init__(self, board, service=None):
        super().__init__()
        self.board = board
        self.service = service

    def on_mount(self):
        app_instance = _FakeAppInstance()
        app_instance.local_kanban_service = self.service
        screen = KanbanBoardScreen(app_instance)

        async def loader():
            return self.board

        screen.snapshot_loader = loader
        self.push_screen(screen)


@pytest.mark.asyncio
@private_profile_test
async def test_terminal_uppercase_keys_move_selected_cards(request):
    moves = []

    class Service:
        async def move_card(self, card_id, data):
            moves.append((card_id, data["target_list_id"]))

    board = _snapshot(
        {"To Do": (_card(1),), "Done": (_card(2),)}, list_ids={"To Do": 10, "Done": 20}
    )
    app = _PushedKanbanHarness(board, Service())
    async with app.run_test(size=(80, 30)) as pilot:
        await app.screen.workers.wait_for_complete()
        await pilot.press("L")
        await app.screen.workers.wait_for_complete()
        assert moves == [(1, 20)]
        await pilot.press("l", "H")
        await app.screen.workers.wait_for_complete()
        assert moves[-1] == (2, 10)


@pytest.mark.asyncio
@private_profile_test
async def test_overflow_arrows_navigate_without_stealing_input_keys(request):
    board = _snapshot({f"Column {i}": (_card(i + 1),) for i in range(5)})
    app = _PushedKanbanHarness(board)
    async with app.run_test(size=(80, 30)) as pilot:
        screen = app.screen
        await screen.workers.wait_for_complete()
        await pilot.press("right")
        assert screen.selection.card_id == "2"
        search = screen.query_one(Input)
        search.focus()
        search.value = "abcdef"
        await pilot.pause()  # settle Input focus/select-all before placing the caret
        search.cursor_position = 4
        await pilot.press("left")
        assert search.cursor_position == 3
        assert screen.selection.card_id is None  # filter excludes all cards


@pytest.mark.asyncio
@private_profile_test
async def test_keyboard_selection_reveals_rows_and_overflow_columns(request):
    from tldw_chatbook.UI.Kanban.board_widgets import BoardColumn

    board = _snapshot(
        {
            "First": tuple(_card(i) for i in range(1, 13)),
            **{f"Column {i}": (_card(20 + i),) for i in range(5)},
        }
    )
    app = _PushedKanbanHarness(board)
    async with app.run_test(size=(80, 30)) as pilot:
        screen = app.screen
        await screen.workers.wait_for_complete()
        await pilot.press(*(["j"] * 11))
        await pilot.pause()
        card = screen.query_one("#kanban-card-12")
        column = next(node for node in card.ancestors if isinstance(node, BoardColumn))
        assert column.content_region.y <= card.region.y
        assert card.region.bottom <= column.content_region.bottom
        for _ in range(5):
            await pilot.press("l")
        await pilot.pause()
        last_card = screen.query_one("#kanban-card-24")
        viewport = screen.query_one("#kanban-board-columns").content_region
        assert viewport.x <= last_card.region.x
        assert last_card.region.right <= viewport.right


@pytest.mark.asyncio
@private_profile_test
async def test_focused_inspector_scrolls_to_last_description_line(request):
    from tldw_chatbook.UI.Kanban.board_widgets import CardInspector

    card = _card(1, "Detailed", "\n".join(f"Detail line {i}" for i in range(40)))
    app = _PushedKanbanHarness(_snapshot({"To Do": (card, _card(2))}))
    async with app.run_test(size=(80, 30)) as pilot:
        screen = app.screen
        await screen.workers.wait_for_complete()
        await pilot.press("enter", "end")
        await pilot.wait_for_scheduled_animations()
        inspector = screen.query_one(CardInspector)
        assert inspector.scroll_y > 0
        assert inspector.scroll_y == inspector.max_scroll_y
        await pilot.press("up")
        assert screen.selection.card_id == "1"
        await pilot.press("escape", "down")
        assert screen.selection.card_id == "2"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["load", "mutation"])
@private_profile_test
async def test_board_error_notification_renders_runtime_text_literally(
    request, operation: str,
) -> None:
    """Exception text cannot crash a toast, swallow brackets or add actions."""
    from textual.widgets._toast import Toast

    detail = "[PDF] [@click=app.quit]name[/] [/b]"
    board = _snapshot({"To Do": (_card(1, "first"),)})

    async def loader() -> BoardSnapshot:
        return board

    async def fail():
        raise RuntimeError(detail)

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 30), notifications=True) as pilot:
        await app.workers.wait_for_complete()
        screen = app.query_one(KanbanBoardScreen)
        if operation == "load":
            screen.snapshot_loader = fail
            worker = screen._load_and_apply()
            expected = f"Kanban board load failed: {detail}"
        else:
            screen._bootstrap_in_flight = True
            worker = screen._run_mutation_worker(fail(), None)
            expected = f"Kanban change failed: {detail}"
        await worker.wait()
        for _ in range(40):
            await pilot.pause(0.05)
            if app.screen.query(Toast):
                break
        (toast,) = app.screen.query(Toast)
        assert expected in str(toast.render())
        if operation == "mutation":
            assert not screen._bootstrap_in_flight
