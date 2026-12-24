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
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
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

        # Populated board: n opens CardEditorModal focused on the first column.
        screen.action_new_card()
        await pilot.pause(0.2)
        # The modal is the current screen now; query through it (an
        # app-level query_one resolves against the default screen).
        from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal

        modal = app.screen
        assert isinstance(modal, CardEditorModal)
        modal.query_one("#kanban-card-title-input", Input).focus()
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
async def test_card_editor_modal_renders_the_column_name_literally(request):
    from textual.widgets import Static
    from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal

    app = App()
    async with app.run_test(size=(100, 32)) as pilot:
        app.push_screen(
            CardEditorModal(
                statuses=("[bold]Done[/bold]",),
                default_status="[bold]Done[/bold]",
                capabilities=BoardCapabilities.local_default(),
                available_priorities=("low", "medium", "high", "urgent"),
            )
        )
        await pilot.pause()
        label = app.screen.query_one("#kanban-card-editor-title", Static)
        assert label.visual.plain == "New card in [bold]Done[/bold]"


@pytest.mark.asyncio
@private_profile_test
async def test_keyboard_bootstrap_and_create_use_real_local_store(request, tmp_path):
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal

    service = LocalKanbanService(db_path=tmp_path / "kanban.db")

    class RealKanbanApp(ConsolidatedCSSApp[None]):
        CSS_PATH = [
            BUNDLED_STYLESHEET,
            BUNDLED_STYLESHEET.parent / "screen_feature_kanban.tcss",
        ]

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
        assert isinstance(app.screen, CardEditorModal)
        app.screen.query_one("#kanban-card-title-input", Input).value = "Real card"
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


# -- Task 6: Fleshed-out KanbanBoardScreen & Widgets --------------------------


def _write_backlog_project(
    root,
    *,
    project_name: str = "Demo Backlog",
    statuses: tuple[str, ...] = ("To Do", "In Progress", "Done"),
    tasks: tuple[tuple[str, str, str, dict], ...] = (),
) -> None:
    """Create a minimal valid Backlog.md project tree under ``root``."""
    backlog_dir = root / "backlog"
    tasks_dir = backlog_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    status_lines = "\n".join(f"  - {status}" for status in statuses)
    (backlog_dir / "config.yml").write_text(
        f"project_name: {project_name}\n"
        f"statuses:\n{status_lines}\n"
        "default_status: To Do\n"
        "task_prefix: task\n"
        "priorities:\n  - high\n  - medium\n  - low\n",
        encoding="utf-8",
    )
    for task_id, title, status, extra in tasks:
        fm_lines = [
            "---",
            f"id: {task_id}",
            f"title: {title}",
            f"status: {status}",
        ]
        if extra.get("priority"):
            fm_lines.append(f"priority: {extra['priority']}")
        if extra.get("labels"):
            fm_lines.append("labels:")
            for lbl in extra["labels"]:
                fm_lines.append(f"  - {lbl}")
        if extra.get("assignee"):
            fm_lines.append("assignee:")
            for who in extra["assignee"]:
                fm_lines.append(f'  - "{who}"')
        if extra.get("milestone"):
            fm_lines.append(f"milestone: {extra['milestone']}")
        if extra.get("ordinal") is not None:
            fm_lines.append(f"ordinal: {extra['ordinal']}")
        fm_lines.append("---")
        desc = extra.get("description", "")
        ac_items = extra.get("ac", ())
        ac_lines = "\n".join(
            f"- [{'x' if checked else ' '}] #{idx} {text}"
            for idx, (text, checked) in enumerate(ac_items, start=1)
        )
        body = (
            "\n## Description\n\n"
            "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
            + (f"{desc}\n" if desc else "")
            + "<!-- SECTION:DESCRIPTION:END -->\n\n"
            "## Acceptance Criteria\n"
            "<!-- AC:BEGIN -->\n"
            + (f"{ac_lines}\n" if ac_lines else "")
            + "<!-- AC:END -->\n"
        )
        filename = f"{task_id.lower()} - task.md"
        (tasks_dir / filename).write_text("\n".join(fm_lines) + body, encoding="utf-8")


def _make_catalog(tmp_path, *, local_service=None, backlog_paths: list[str] | None = None):
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog

    cfg: dict[str, dict] = {
        "kanban": {
            "backlog_projects": list(backlog_paths or []),
            "last_board_key": "",
        }
    }

    def _save(section: str, key: str, value) -> bool:
        cfg.setdefault(section, {})[key] = list(value) if isinstance(value, list) else value
        return True

    catalog = KanbanBoardCatalog(
        local_service=local_service,
        app_config_getter=lambda: cfg,
        config_reader=lambda section: cfg.get(section, {}),
        config_saver=_save,
        lock_dir=tmp_path / "locks",
    )
    return catalog, cfg


class _CatalogKanbanApp(ConsolidatedCSSApp[None]):
    """Mounts KanbanBoardScreen backed by a real KanbanBoardCatalog."""

    CSS_PATH = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_kanban.tcss",
    ]

    def __init__(self, catalog, *, pre_mount_context: dict | None = None) -> None:
        super().__init__()
        self._catalog = catalog
        self._pre_mount_context = pre_mount_context

    def on_mount(self) -> None:
        app_instance = _FakeAppInstance()
        app_instance.kanban_board_catalog = self._catalog
        screen = KanbanBoardScreen(app_instance)
        if self._pre_mount_context is not None:
            screen.apply_navigation_context(self._pre_mount_context)
        self.push_screen(screen)


async def _wait_for_board(screen: KanbanBoardScreen, pilot) -> None:
    await screen.workers.wait_for_complete()
    await pilot.pause(0.05)
    await screen.workers.wait_for_complete()
    await pilot.pause(0.05)


@pytest.mark.asyncio
@private_profile_test
async def test_switch_between_local_and_backlog_md_boards_and_persist_last_board_key(
    request, tmp_path
) -> None:
    from textual.widgets import ListView, Static
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_modals import BoardSwitcherModal

    service = LocalKanbanService(db_path=tmp_path / "kanban.db")
    b = await service.create_board({"name": "Local [bold]One[/bold]", "client_id": "b1"})
    l1 = await service.create_list(b["id"], {"name": "To Do", "position": 0, "client_id": "l1"})
    await service.create_card(l1["id"], {"title": "Local card", "client_id": "c1"})

    repo = tmp_path / "demo_repo"
    _write_backlog_project(
        repo,
        project_name="Repo [red]Board[/red]",
        tasks=(
            (
                "TASK-1",
                "Markdown task",
                "To Do",
                {
                    "priority": "high",
                    "labels": ["tui"],
                    "assignee": ["@alice"],
                    "milestone": "v1",
                    "description": "Lazy body text from markdown",
                    "ac": [("First AC item", False), ("Done AC item", True)],
                },
            ),
        ),
    )
    # Add one malformed file so BoardHeader displays non-fatal parse_warnings badge.
    (repo / "backlog" / "tasks" / "task-bad.md").write_text("not frontmatter", encoding="utf-8")

    catalog, cfg = _make_catalog(tmp_path, local_service=service, backlog_paths=[str(repo)])
    app = _CatalogKanbanApp(catalog)
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        assert isinstance(screen, KanbanBoardScreen)
        await _wait_for_board(screen, pilot)

        assert screen.snapshot is not None
        assert screen.snapshot.board_name == "Local [bold]One[/bold]"
        meta_text = str(screen.query_one("#kanban-board-meta", Static).render())
        assert "Local" in meta_text

        # Press b to open BoardSwitcherModal and pick the Backlog.md board (index 1).
        await pilot.press("b")
        await _wait_for_board(screen, pilot)
        assert isinstance(app.screen, BoardSwitcherModal)
        app.screen.query_one("#kanban-board-list", ListView).index = 1
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause(0.1)
        await _wait_for_board(screen, pilot)

        assert isinstance(app.screen, KanbanBoardScreen)
        assert screen.snapshot is not None
        assert screen.snapshot.board_ref is not None
        assert screen.snapshot.board_ref.source_kind == "backlog_md"
        assert cfg["kanban"]["last_board_key"] == screen.snapshot.board_ref.board_key
        assert "Backlog.md" in str(screen.query_one("#kanban-board-meta", Static).render())
        assert "warning" in str(
            screen.query_one("#kanban-board-warnings", Static).render()
        ).lower()

        # Lazy detail load populated CardInspector without remounting columns!
        inspector_text = str(
            screen.query_one("#kanban-card-inspector-text", Static).render()
        )
        assert "Lazy body text from markdown" in inspector_text
        assert "[ ] First AC item" in inspector_text
        assert "[x] Done AC item" in inspector_text
        assert "@alice" in inspector_text
        assert "v1" in inspector_text


@pytest.mark.asyncio
@private_profile_test
async def test_card_crud_move_reorder_checklist_archive_delete_and_conflict(
    request, tmp_path
) -> None:
    from textual.widgets import Button, ListView, Static, TextArea
    from textual.widgets._toast import Toast
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_modals import (
        CardEditorModal,
        ChecklistModal,
        MoveCardModal,
    )
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    # --- Part A: Local board CRUD, move (m), reorder (J/K), checklist (x), archive (a), delete (d) ---
    service = LocalKanbanService(db_path=tmp_path / "local.db")
    b = await service.create_board({"name": "Work", "client_id": "bw"})
    todo = await service.create_list(b["id"], {"name": "To Do", "position": 0, "client_id": "lt"})
    doing = await service.create_list(b["id"], {"name": "Doing", "position": 1, "client_id": "ld"})
    await service.create_card(todo["id"], {"title": "First", "client_id": "c1"})
    await service.create_card(todo["id"], {"title": "Second", "client_id": "c2"})

    catalog, _ = _make_catalog(tmp_path, local_service=service)
    app = _CatalogKanbanApp(catalog)
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)

        # Create a 3rd card via n -> CardEditorModal.
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(app.screen, CardEditorModal)
        app.screen.query_one("#kanban-card-title-input", Input).value = "Third"
        await pilot.click("#kanban-card-save")
        await _wait_for_board(screen, pilot)
        assert [c.title for c in screen.snapshot.columns["To Do"]] == [
            "First",
            "Second",
            "Third",
        ]

        # Edit selected card ("Third") via e -> CardEditorModal.
        await pilot.press("e")
        await _wait_for_board(screen, pilot)
        assert isinstance(app.screen, CardEditorModal)
        app.screen.query_one("#kanban-card-title-input", Input).value = "Third Edited"
        app.screen.query_one("#kanban-card-description-input", TextArea).text = "Updated desc"
        await pilot.click("#kanban-card-save")
        await _wait_for_board(screen, pilot)
        assert [c.title for c in screen.snapshot.columns["To Do"]] == [
            "First",
            "Second",
            "Third Edited",
        ]

        # Reorder up with Shift+K (K) then down with Shift+J (J).
        await pilot.press("K")
        await _wait_for_board(screen, pilot)
        assert [c.title for c in screen.snapshot.columns["To Do"]] == [
            "First",
            "Third Edited",
            "Second",
        ]
        await pilot.press("J")
        await _wait_for_board(screen, pilot)
        assert [c.title for c in screen.snapshot.columns["To Do"]] == [
            "First",
            "Second",
            "Third Edited",
        ]

        # Checklist modal (x): add item, toggle it, close.
        await pilot.press("x")
        await _wait_for_board(screen, pilot)
        assert isinstance(app.screen, ChecklistModal)
        app.screen.query_one("#kanban-checklist-add-input", Input).value = "Verify build"
        await pilot.click("#kanban-checklist-add-button")
        await pilot.pause(0.1)
        chk_list = app.screen.query_one("#kanban-checklist-list", ListView)
        chk_list.focus()
        chk_list.index = 0
        await pilot.press("space")
        await pilot.pause(0.1)
        await pilot.click("#kanban-checklist-close")
        await _wait_for_board(screen, pilot)
        selected = screen._selected_card()
        assert selected is not None
        assert selected.checklist_done == 1
        assert selected.checklist_total == 1

        # Move via m (MoveCardModal) -> default next column is "Doing".
        await pilot.press("m")
        await pilot.pause()
        assert isinstance(app.screen, MoveCardModal)
        await pilot.press("enter")
        await _wait_for_board(screen, pilot)
        assert [c.title for c in screen.snapshot.columns["Doing"]] == ["Third Edited"]

        # Archive via a -> ConfirmationDialog -> confirm.
        await pilot.press("a")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _wait_for_board(screen, pilot)
        assert screen.snapshot.columns["Doing"] == ()

        # Delete via d -> ConfirmationDialog -> confirm.
        assert screen.selection.card_id is not None
        before_count = len(screen.snapshot.columns["To Do"])
        await pilot.press("d")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        await pilot.click("#confirm-button")
        await _wait_for_board(screen, pilot)
        assert len(screen.snapshot.columns["To Do"]) == before_count - 1

    # --- Part B: Backlog.md optimistic conflict on e (Edit) ---
    repo = tmp_path / "conflict_repo"
    _write_backlog_project(
        repo,
        project_name="Conflict Repo",
        tasks=(("TASK-1", "Original Title", "To Do", {"description": "v1"}),),
    )
    md_catalog, _ = _make_catalog(tmp_path, local_service=None, backlog_paths=[str(repo)])
    md_app = _CatalogKanbanApp(md_catalog)
    async with md_app.run_test(size=(120, 34), notifications=True) as pilot:
        await pilot.pause(0.1)
        screen = md_app.screen
        await _wait_for_board(screen, pilot)

        await pilot.press("e")
        await _wait_for_board(screen, pilot)
        assert isinstance(md_app.screen, CardEditorModal)

        # Simulate external disk modification while editor modal is open.
        task_file = repo / "backlog" / "tasks" / "task-1 - task.md"
        task_file.write_text(
            task_file.read_text(encoding="utf-8").replace(
                "Original Title", "External Disk Title"
            )
            + "\n<!-- extra bytes -->\n",
            encoding="utf-8",
        )

        md_app.screen.query_one("#kanban-card-title-input", Input).value = "My Stale Edit"
        await pilot.click("#kanban-card-save")
        await _wait_for_board(screen, pilot)
        for _ in range(20):
            if md_app.screen.query(Toast):
                break
            await pilot.pause(0.05)

        toasts = [str(t.render()) for t in md_app.screen.query(Toast)]
        assert any("Task changed on disk" in text for text in toasts)
        # Board reloaded latest version from disk.
        assert screen.snapshot.columns["To Do"][0].title == "External Disk Title"


@pytest.mark.asyncio
@private_profile_test
async def test_check_action_guards_for_focus_backlog_md_and_read_only(
    request,
) -> None:
    from textual.widgets import Select
    from tldw_chatbook.UI.Kanban.board_widgets import CardInspector

    md_rw_snap = BoardSnapshot(
        board_id=None,
        board_name="Repo",
        statuses=("To Do", "Done"),
        columns={"To Do": (_card("TASK-1", "One"),), "Done": ()},
        board_ref=BoardRef(
            board_key="backlog_md:/tmp/r",
            source_kind="backlog_md",
            name="Repo",
            read_only=False,
            origin="config",
            project_root="/tmp/r",
        ),
        capabilities=BoardCapabilities.backlog_md(read_only=False),
    )
    md_ro_snap = replace(
        md_rw_snap,
        board_ref=replace(md_rw_snap.board_ref, read_only=True, origin="workspace"),
        capabilities=BoardCapabilities.backlog_md(read_only=True),
    )
    empty_local_snap = BoardSnapshot(
        board_id=1,
        board_name="Empty",
        statuses=("To Do",),
        columns={"To Do": ()},
        list_ids={"To Do": 1},
        capabilities=BoardCapabilities.local_default(),
    )

    state = {"snap": md_rw_snap}

    async def loader() -> BoardSnapshot:
        return state["snap"]

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.query_one(KanbanBoardScreen)
        await _wait_for_board(screen, pilot)

        # Backlog.md writable: blocks manage_columns (c) and delete_card (d), allows edit/archive/new/reorder.
        assert screen.check_action("manage_columns", ()) is False
        assert screen.check_action("delete_card", ()) is False
        assert screen.check_action("new_card", ()) is True
        assert screen.check_action("edit_card", ()) is True
        assert screen.check_action("archive_card", ()) is True
        assert screen.check_action("reorder_card_up", ()) is True

        # Filter Input focus blocks ALL single-letter/navigation/mutation board actions.
        screen.query_one("#kanban-filter-text", Input).focus()
        await pilot.pause()
        for act in (
            "cursor_left",
            "cursor_down",
            "switch_board",
            "new_card",
            "edit_card",
            "move_card_modal",
            "move_card_right",
            "reorder_card_down",
            "checklist",
            "archive_card",
            "refresh_board",
            "focus_filter",
        ):
            assert screen.check_action(act, ()) is False, f"{act} should be blocked on Input focus"

        # Filter Select focus also blocks all board actions.
        screen.query_one("#kanban-filter-priority", Select).focus()
        await pilot.pause()
        for act in ("cursor_right", "switch_board", "new_card", "edit_card", "refresh_board"):
            assert screen.check_action(act, ()) is False, f"{act} should be blocked on Select focus"

        # CardInspector focus blocks navigation and move/reorder.
        screen.query_one(CardInspector).focus()
        await pilot.pause()
        for act in ("cursor_up", "cursor_down", "move_card_left", "reorder_card_up"):
            assert screen.check_action(act, ()) is False

        # Return focus to board and switch to read-only Backlog.md snapshot.
        screen.action_focus_board()
        await pilot.pause()
        state["snap"] = md_ro_snap
        screen.refresh_board()
        await _wait_for_board(screen, pilot)

        for act in (
            "new_card",
            "edit_card",
            "move_card_modal",
            "move_card_left",
            "move_card_right",
            "reorder_card_up",
            "reorder_card_down",
            "checklist",
            "archive_card",
            "delete_card",
            "manage_columns",
        ):
            assert screen.check_action(act, ()) is False, f"{act} must be blocked when read_only"

        # Local board with no cards selected: new_card & manage_columns allowed, card mutations blocked.
        state["snap"] = empty_local_snap
        screen.refresh_board()
        await _wait_for_board(screen, pilot)
        assert screen.check_action("new_card", ()) is True
        assert screen.check_action("manage_columns", ()) is True
        for act in (
            "edit_card",
            "move_card_modal",
            "move_card_left",
            "move_card_right",
            "reorder_card_up",
            "reorder_card_down",
            "checklist",
            "archive_card",
            "delete_card",
        ):
            assert screen.check_action(act, ()) is False, f"{act} must be blocked with no card selected"


@pytest.mark.asyncio
@private_profile_test
async def test_column_dom_windowing_show_more_and_filter_finds_card_75(
    request,
) -> None:
    from textual.widgets import Button, Static
    from tldw_chatbook.UI.Kanban.board_widgets import CardWidget

    cards = tuple(
        CardView(
            id=i,
            list_id=1,
            title=f"Item {i}" if i != 75 else "Needle Seventy-Five",
            status="To Do",
            priority="high" if i == 75 else "low",
            labels=("target",) if i == 75 else ("batch",),
        )
        for i in range(1, 76)
    )
    snap = BoardSnapshot(
        board_id=1,
        board_name="Large Board",
        statuses=("To Do",),
        columns={"To Do": cards},
        list_ids={"To Do": 1},
        available_labels=("batch", "target"),
        available_priorities=("low", "medium", "high", "urgent"),
    )

    async def loader() -> BoardSnapshot:
        return snap

    app = _KanbanHarness(loader)
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.query_one(KanbanBoardScreen)
        await _wait_for_board(screen, pilot)

        # Header shows total (75), only 50 cards mounted + Show more button.
        col_title = str(screen.query_one(".kanban-column-title", Static).render())
        assert col_title == "To Do (75)"
        assert len(screen.query(CardWidget)) == 50
        show_more = screen.query_one(".kanban-show-more", Button)
        assert "25" in str(show_more.label)

        # Filter finds card #75 even while windowed!
        filter_input = screen.query_one("#kanban-filter-text", Input)
        filter_input.value = "Seventy-Five"
        await pilot.pause(0.25)  # allow 0.12s debounce to fire
        assert len(screen.query(CardWidget)) == 1
        assert screen.selection.card_id == "75"
        assert str(screen.query_one(".kanban-column-title", Static).render()) == "To Do (1/75)"

        # Clearing filter preserves selection on card #75 (auto-expanding window so it stays mounted).
        filter_input.value = ""
        await pilot.pause(0.25)
        assert screen.selection.card_id == "75"
        assert len(screen.query(CardWidget)) == 75

    # Separate windowed mount: clicking "Show more" expands from 50 to all 75 cards.
    app2 = _KanbanHarness(loader)
    async with app2.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen2 = app2.query_one(KanbanBoardScreen)
        await _wait_for_board(screen2, pilot)
        assert len(screen2.query(CardWidget)) == 50
        show_more = screen2.query_one(".kanban-show-more", Button)
        assert "25" in str(show_more.label)
        show_more.press()
        await pilot.pause(0.15)
        assert len(screen2.query(CardWidget)) == 75
        assert len(screen2.query(".kanban-show-more")) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_apply_navigation_context_deep_links_pre_mount_and_mounted_past_window(
    request, tmp_path
) -> None:
    from tldw_chatbook.Constants import (
        KANBAN_NAV_CONTEXT_BOARD_KEY,
        KANBAN_NAV_CONTEXT_CARD_ID,
        KANBAN_NAV_CONTEXT_COLUMN,
    )
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_widgets import BoardColumn, CardWidget

    service = LocalKanbanService(db_path=tmp_path / "deep.db")
    b1 = await service.create_board({"name": "Board One", "client_id": "b1"})
    l1 = await service.create_list(b1["id"], {"name": "To Do", "position": 0, "client_id": "l1"})
    await service.create_card(l1["id"], {"title": "B1 Card", "client_id": "b1c1"})

    b2 = await service.create_board({"name": "Board Two", "client_id": "b2"})
    l2 = await service.create_list(b2["id"], {"name": "Backlog", "position": 0, "client_id": "l2"})
    created_ids: list[str] = []
    for i in range(1, 66):
        c = await service.create_card(
            l2["id"], {"title": f"Deep Card {i}", "client_id": f"b2c{i}"}
        )
        created_ids.append(str(c["id"]))

    target_card_id = created_ids[60]  # index 60 (> 50 default window!)
    catalog, _ = _make_catalog(tmp_path, local_service=service)

    # 1. Pre-mount deep link to Board Two, card at index 60.
    app = _CatalogKanbanApp(
        catalog,
        pre_mount_context={
            KANBAN_NAV_CONTEXT_BOARD_KEY: f"local:{b2['id']}",
            KANBAN_NAV_CONTEXT_COLUMN: "Backlog",
            KANBAN_NAV_CONTEXT_CARD_ID: target_card_id,
        },
    )
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)

        assert screen.snapshot is not None
        assert screen.snapshot.board_name == "Board Two"
        assert screen.selection.card_id == target_card_id
        # Window auto-expanded so target card is mounted and scrolled into view.
        target_widget = screen.query_one(f"#kanban-card-{target_card_id}", CardWidget)
        assert target_widget.has_class("selected")
        column = next(node for node in target_widget.ancestors if isinstance(node, BoardColumn))
        assert column.content_region.y <= target_widget.region.y
        assert target_widget.region.bottom <= column.content_region.bottom

        # 2. Mounted deep link switches to Board One and selects its card immediately.
        b1_cards = (await service.list_cards(l1["id"]))["cards"]
        b1_card_id = str(b1_cards[0]["id"])
        screen.apply_navigation_context(
            {
                KANBAN_NAV_CONTEXT_BOARD_KEY: f"local:{b1['id']}",
                KANBAN_NAV_CONTEXT_COLUMN: "To Do",
                KANBAN_NAV_CONTEXT_CARD_ID: b1_card_id,
            }
        )
        await _wait_for_board(screen, pilot)
        assert screen.snapshot.board_name == "Board One"
        assert screen.selection.card_id == b1_card_id


@pytest.mark.asyncio
@private_profile_test
async def test_column_manager_non_empty_confirmation_and_select_filters(
    request, tmp_path
) -> None:
    from textual.widgets import ListView, Select
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_modals import ColumnManagerModal
    from tldw_chatbook.UI.Kanban.board_widgets import CardWidget
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    service = LocalKanbanService(db_path=tmp_path / "cols.db")
    b = await service.create_board({"name": "Cols", "client_id": "bc"})
    l1 = await service.create_list(b["id"], {"name": "To Do", "position": 0, "client_id": "l1"})
    await service.create_list(b["id"], {"name": "Empty", "position": 1, "client_id": "l2"})
    await service.create_card(
        l1["id"], {"title": "Urgent Bug", "priority": "urgent", "client_id": "c1"}
    )
    await service.create_card(
        l1["id"], {"title": "Low Chore", "priority": "low", "client_id": "c2"}
    )

    catalog, _ = _make_catalog(tmp_path, local_service=service)
    app = _CatalogKanbanApp(catalog)
    async with app.run_test(size=(120, 34)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)

        # Priority Select filters immediately without waiting for debounce.
        prio_select = screen.query_one("#kanban-filter-priority", Select)
        prio_select.value = "urgent"
        await pilot.pause(0.05)
        cards = list(screen.query(CardWidget))
        assert [w.card_view.title for w in cards] == ["Urgent Bug"]
        prio_select.value = ""
        await pilot.pause(0.05)
        assert len(screen.query(CardWidget)) == 2

        # Press c -> ColumnManagerModal -> add a new column "Review".
        screen.action_focus_board()
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert isinstance(app.screen, ColumnManagerModal)
        app.screen.query_one("#kanban-column-name-input", Input).value = "Review"
        await pilot.click("#kanban-col-add")
        await _wait_for_board(screen, pilot)
        assert "Review" in screen.snapshot.statuses

        # Archiving non-empty column "To Do" (index 0) prompts ConfirmationDialog.
        await pilot.press("c")
        await pilot.pause()
        assert isinstance(app.screen, ColumnManagerModal)
        app.screen.query_one("#kanban-column-list", ListView).index = 0
        await pilot.pause()
        await pilot.click("#kanban-col-archive")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmationDialog)
        # Cancel keeps column intact.
        await pilot.click("#cancel-button")
        await _wait_for_board(screen, pilot)
        assert "To Do" in screen.snapshot.statuses


@pytest.mark.asyncio
@private_profile_test
async def test_board_only_deep_link_allows_subsequent_board_switch_and_missing_board_clears_targets(
    request, tmp_path
) -> None:
    from textual.widgets import ListView
    from tldw_chatbook.Constants import (
        KANBAN_NAV_CONTEXT_BOARD_KEY,
        KANBAN_NAV_CONTEXT_CARD_ID,
        KANBAN_NAV_CONTEXT_COLUMN,
    )
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Kanban.board_modals import BoardSwitcherModal

    service = LocalKanbanService(db_path=tmp_path / "board_only_link.db")
    b1 = await service.create_board({"name": "Alpha", "client_id": "ba"})
    l1 = await service.create_list(b1["id"], {"name": "To Do", "position": 0, "client_id": "la"})
    c1 = await service.create_card(l1["id"], {"title": "Alpha Card 1", "client_id": "ca1"})
    c2 = await service.create_card(l1["id"], {"title": "Alpha Card 2", "client_id": "ca2"})

    b2 = await service.create_board({"name": "Beta", "client_id": "bb"})
    l2 = await service.create_list(b2["id"], {"name": "Doing", "position": 0, "client_id": "lb"})
    cb1 = await service.create_card(l2["id"], {"title": "Beta Card 1", "client_id": "cb1"})
    cb2 = await service.create_card(l2["id"], {"title": "Beta Card 2", "client_id": "cb2"})

    catalog, cfg = _make_catalog(tmp_path, local_service=service)
    # Board-only deep-link (NO column or card_id).
    app = _CatalogKanbanApp(
        catalog,
        pre_mount_context={KANBAN_NAV_CONTEXT_BOARD_KEY: f"local:{b2['id']}"},
    )
    async with app.run_test(size=(120, 34), notifications=True) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)
        assert screen.snapshot is not None
        assert screen.snapshot.board_name == "Beta"
        assert screen._pending_nav_board_key is None

        # Switching via `b` to Alpha must NOT be overridden by stale _pending_nav_board_key.
        await pilot.press("b")
        await _wait_for_board(screen, pilot)
        assert isinstance(app.screen, BoardSwitcherModal)
        board_list = app.screen.query_one("#kanban-board-list", ListView)
        alpha_index = next(
            idx
            for idx, item in enumerate(board_list.children)
            if item.board_ref.board_key == f"local:{b1['id']}"
        )
        board_list.index = alpha_index
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause(0.1)
        await _wait_for_board(screen, pilot)

        assert isinstance(app.screen, KanbanBoardScreen)
        assert screen.snapshot.board_name == "Alpha"
        assert cfg["kanban"]["last_board_key"] == f"local:{b1['id']}"

        # Missing-board deep link carrying the 2nd card ID of boards[0] clears stale targets
        # so fallback to boards[0] lands on its 1st card instead of mis-selecting the 2nd card.
        boards_order = await catalog.list_boards(allow_lazy_local_skip=True)
        fallback_second_card = (
            c2 if boards_order[0].board_key == f"local:{b1['id']}" else cb2
        )
        fallback_first_card = (
            c1 if boards_order[0].board_key == f"local:{b1['id']}" else cb1
        )
        screen.apply_navigation_context(
            {
                KANBAN_NAV_CONTEXT_BOARD_KEY: "local:99999",
                KANBAN_NAV_CONTEXT_COLUMN: "Doing",
                KANBAN_NAV_CONTEXT_CARD_ID: str(fallback_second_card["id"]),
            }
        )
        await _wait_for_board(screen, pilot)
        assert screen.selection.card_id == str(fallback_first_card["id"])
        assert screen._pending_nav_board_key is None
        assert screen._pending_nav_column is None
        assert screen._pending_nav_card_id is None


@pytest.mark.asyncio
@private_profile_test
async def test_missing_card_detail_and_fingerprint_error_toast_and_refresh_without_opening_modal(
    request, tmp_path, monkeypatch
) -> None:
    from textual.widgets._toast import Toast
    from tldw_chatbook.UI.Kanban.board_modals import CardEditorModal, ChecklistModal

    repo = tmp_path / "missing_detail_repo"
    _write_backlog_project(
        repo,
        project_name="Missing Detail Repo",
        tasks=(
            ("TASK-1", "Will Vanish", "To Do", {"description": "gone soon"}),
            ("TASK-2", "Still Here", "To Do", {"description": "stays"}),
        ),
    )
    catalog, _ = _make_catalog(tmp_path, local_service=None, backlog_paths=[str(repo)])
    app = _CatalogKanbanApp(catalog)
    async with app.run_test(size=(120, 34), notifications=True) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)

        # Force currently selected card back to details_loaded=False and simulate load_card_detail -> None
        # for both `e` (edit) and `x` (checklist).
        orig_load_detail = catalog.load_card_detail
        missing_calls: list[str] = []

        async def _missing_detail(board_ref, card_id):
            missing_calls.append(card_id)
            return None

        monkeypatch.setattr(catalog, "load_card_detail", _missing_detail)

        # 1. Missing card on `e` -> warning toast + refresh, no CardEditorModal.
        selected = screen._selected_card()
        assert selected is not None
        screen._replace_card_in_snapshots(replace(selected, details_loaded=False))
        await pilot.press("e")
        await _wait_for_board(screen, pilot)
        assert not isinstance(app.screen, CardEditorModal)
        assert isinstance(app.screen, KanbanBoardScreen)
        assert selected.id in missing_calls
        for _ in range(20):
            if app.screen.query(Toast):
                break
            await pilot.pause(0.05)
        toasts = [str(t.render()) for t in app.screen.query(Toast)]
        assert any("no longer available" in t for t in toasts)

        # 2. Missing card on `x` -> warning toast + refresh, no ChecklistModal.
        selected = screen._selected_card()
        assert selected is not None
        screen._replace_card_in_snapshots(replace(selected, details_loaded=False))
        await pilot.press("x")
        await _wait_for_board(screen, pilot)
        assert not isinstance(app.screen, ChecklistModal)
        assert isinstance(app.screen, KanbanBoardScreen)

        # 3. Fingerprint read failure on `e` -> literal error toast + refresh, no CardEditorModal.
        monkeypatch.setattr(catalog, "load_card_detail", orig_load_detail)
        board_ref = screen._current_board_ref()
        assert board_ref is not None
        adapter = catalog.adapter_for(board_ref)

        def _boom_fingerprint(card_id: str):
            raise OSError("[IO] disk unreadable [/b]")

        monkeypatch.setattr(adapter, "get_card_fingerprint", _boom_fingerprint)
        await pilot.press("e")
        await _wait_for_board(screen, pilot)
        assert not isinstance(app.screen, CardEditorModal)
        assert isinstance(app.screen, KanbanBoardScreen)
        for _ in range(20):
            toasts = [str(t.render()) for t in app.screen.query(Toast)]
            if any("[IO] disk unreadable [/b]" in t for t in toasts):
                break
            await pilot.pause(0.05)
        assert any("[IO] disk unreadable [/b]" in t for t in toasts)


@pytest.mark.asyncio
@private_profile_test
async def test_filter_bar_selects_render_single_line_without_wrapping(
    request, tmp_path
) -> None:
    from rich.text import Text as RichText
    from textual.widgets import Select, Static
    from textual.widgets._select import SelectCurrent
    from tldw_chatbook.Kanban_Interop.board_source import CardCreatePayload
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService

    service = LocalKanbanService(db_path=tmp_path / "filter_wrap.db")
    catalog, _ = _make_catalog(tmp_path, local_service=service)
    board_ref = await catalog.local_adapter.create_board(
        "Filter Wrap", columns=("To Do",)
    )
    await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(
            title="Urgent task",
            status="To Do",
            priority="urgent",
            labels=("frontend",),
        ),
    )
    await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(
            title="Medium task",
            status="To Do",
            priority="medium",
            labels=("backend",),
        ),
    )

    app = _CatalogKanbanApp(catalog)
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause(0.1)
        screen = app.screen
        await _wait_for_board(screen, pilot)

        prio_select = screen.query_one("#kanban-filter-priority", Select)
        label_select = screen.query_one("#kanban-filter-label", Select)

        prio_label = prio_select.query_one(SelectCurrent).query_one("#label", Static)
        label_label = label_select.query_one(SelectCurrent).query_one("#label", Static)

        def _plain(w: Static) -> str:
            rendered = w.render()
            return rendered.plain if isinstance(rendered, RichText) else str(rendered)

        assert _plain(prio_label) == "Priority"
        assert _plain(label_label) == "Label"
        assert prio_select.region.width == 18
        assert label_select.region.width == 18
        assert prio_select.region.height == 3
        assert label_select.region.height == 3

        # Selected values ("urgent", "medium", "frontend") also stay on one line.
        for prio in ("urgent", "medium"):
            prio_select.value = prio
            await pilot.pause(0.05)
            assert prio_select.region.height == 3

        label_select.value = "frontend"
        await pilot.pause(0.05)
        assert label_select.region.height == 3


@pytest.mark.asyncio
@private_profile_test
async def test_pre_mount_missing_board_deep_link_on_pushed_screen_shows_warning_and_keeps_fallback_selection(
    request, tmp_path, monkeypatch
) -> None:
    import asyncio

    from textual.widgets._toast import Toast
    from tldw_chatbook.Constants import (
        KANBAN_NAV_CONTEXT_BOARD_KEY,
        KANBAN_NAV_CONTEXT_CARD_ID,
    )
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService

    service = LocalKanbanService(db_path=tmp_path / "pushed_missing.db")
    b1 = await service.create_board({"name": "Fallback Board", "client_id": "fb1"})
    l1 = await service.create_list(
        b1["id"], {"name": "To Do", "position": 0, "client_id": "fl1"}
    )
    c1 = await service.create_card(
        l1["id"], {"title": "Fallback First", "client_id": "fc1"}
    )
    c2 = await service.create_card(
        l1["id"], {"title": "Fallback Second", "client_id": "fc2"}
    )
    assert str(c1["id"]) == "1"
    assert str(c2["id"]) == "2"

    catalog, _ = _make_catalog(tmp_path, local_service=service)
    orig_resolve = catalog.resolve_board
    first_resolve_entered = asyncio.Event()
    first_resolve_can_finish = asyncio.Event()
    resolve_calls = 0

    async def _yielding_resolve(board_key: str, *, allow_lazy_local_skip: bool = False):
        nonlocal resolve_calls
        resolve_calls += 1
        if resolve_calls == 1:
            first_resolve_entered.set()
            await first_resolve_can_finish.wait()
        return await orig_resolve(
            board_key, allow_lazy_local_skip=allow_lazy_local_skip
        )

    monkeypatch.setattr(catalog, "resolve_board", _yielding_resolve)

    app = _CatalogKanbanApp(
        catalog,
        pre_mount_context={
            KANBAN_NAV_CONTEXT_BOARD_KEY: "backlog_md:/nonexistent",
            KANBAN_NAV_CONTEXT_CARD_ID: "2",
        },
    )
    async with app.run_test(size=(120, 34), notifications=True) as pilot:
        await asyncio.wait_for(first_resolve_entered.wait(), timeout=2.0)
        screen = app.screen
        assert isinstance(screen, KanbanBoardScreen)
        # Simulate ScreenResume arriving while on_mount's exclusive worker is
        # suspended inside `await catalog.resolve_board(...)`.
        screen.on_screen_resume()
        first_resolve_can_finish.set()
        await pilot.pause(0.1)
        for _ in range(40):
            if screen.snapshot is not None and not any(
                w.is_running for w in screen.workers
            ):
                break
            await pilot.pause(0.05)

        assert screen.snapshot is not None
        assert screen.snapshot.board_name == "Fallback Board"
        # Must NOT mis-select card "2" on fallback boards[0]; selects card "1".
        assert screen.selection.card_id == "1"
        assert screen._pending_nav_board_key is None
        assert screen._pending_nav_column is None
        assert screen._pending_nav_card_id is None

        for _ in range(20):
            if app.screen.query(Toast):
                break
            await pilot.pause(0.05)
        toasts = [str(t.render()) for t in app.screen.query(Toast)]
        assert any(
            "Kanban board not found: backlog_md:/nonexistent" in t for t in toasts
        )


def test_select_after_refresh_clamps_when_switching_to_narrower_board() -> None:
    """Switching from a 5-column board (col index 4) to a 3-column board never raises IndexError."""
    wide = BoardSnapshot(
        board_id=1,
        board_name="Wide",
        statuses=("Backlog", "To Do", "In Progress", "Review", "Archived"),
        columns={
            "Backlog": (),
            "To Do": (),
            "In Progress": (),
            "Review": (),
            "Archived": (_card("TASK-9", "Old"),),
        },
    )
    narrow = BoardSnapshot(
        board_id=2,
        board_name="Narrow",
        statuses=("Plan", "Build", "Ship"),
        columns={
            "Plan": (_card("10", "First"),),
            "Build": (),
            "Ship": (),
        },
    )
    sel = select_after_refresh(
        wide, narrow, SelectionState(card_id="TASK-9", status="Archived", row=0)
    )
    assert sel == SelectionState(card_id="10", status="Plan", row=0)

    # Also verify empty narrow board returns empty SelectionState without raising.
    empty_narrow = BoardSnapshot(
        board_id=3,
        board_name="Empty",
        statuses=(),
        columns={},
    )
    assert (
        select_after_refresh(
            wide,
            empty_narrow,
            SelectionState(card_id="TASK-9", status="Archived", row=0),
        )
        == SelectionState()
    )
