"""Pilot tests for Kanban board modals (Task 5)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Input, ListView, Select, Static, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.UI.Kanban.board_modals import (
    BoardSwitcherAction,
    BoardSwitcherModal,
    CardEditorModal,
    CardEditorResult,
    ChecklistModal,
    ColumnManagerAction,
    ColumnManagerModal,
    MoveCardModal,
)
from tldw_chatbook.UI.Kanban.board_models import (
    BoardCapabilities,
    BoardRef,
    CardView,
    ChecklistItemView,
)


class _ModalHostApp(ConsolidatedCSSApp[None]):
    """Lightweight host app that opens one modal and captures its dismissed result."""

    CSS_PATH = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_kanban.tcss",
    ]

    def __init__(self, modal: Any) -> None:
        super().__init__()
        self._modal = modal
        self.dismissed: list[Any] = []

    def compose(self) -> ComposeResult:
        yield Static("host", id="modal-host-anchor")

    def on_mount(self) -> None:
        self.push_screen(self._modal, callback=self.dismissed.append)


def _rendered_text(widget: Static) -> str:
    rendered = widget.render()
    return rendered.plain if hasattr(rendered, "plain") else str(rendered)


@pytest.mark.asyncio
@private_profile_test
async def test_card_editor_create_literal_title_quick_add_and_empty_error(request) -> None:
    modal = CardEditorModal(
        statuses=("To Do", "[bold]Done[/bold]"),
        default_status="[bold]Done[/bold]",
        capabilities=BoardCapabilities.local_default(),
        available_priorities=("low", "medium", "high", "urgent"),
        available_labels=("ui", "bug"),
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()

        title_widget = modal.query_one("#kanban-card-editor-title", Static)
        assert _rendered_text(title_widget) == "New card in [bold]Done[/bold]"

        title_input = modal.query_one("#kanban-card-title-input", Input)
        assert modal.focused is title_input

        # Empty title + Enter shows inline error without dismissing.
        await pilot.press("enter")
        await pilot.pause()
        assert app.dismissed == []
        err = modal.query_one("#kanban-card-editor-error", Static)
        assert _rendered_text(err).strip() != ""

        # Typing title + Enter immediately quick-adds.
        title_input.value = "Ship [red]kanban[/red] modals"
        await pilot.press("enter")
        await pilot.pause()

    assert len(app.dismissed) == 1
    result = app.dismissed[0]
    assert isinstance(result, CardEditorResult)
    assert result.title == "Ship [red]kanban[/red] modals"
    assert result.status == "[bold]Done[/bold]"
    assert result.priority is None
    assert result.clear_priority is False
    assert result.labels == ()
    assert result.due_date is None
    assert result.clear_due_date is False
    assert result.assignees == ()
    assert result.milestone is None
    assert result.clear_milestone is False
    assert result.description == ""


@pytest.mark.asyncio
@private_profile_test
async def test_card_editor_edit_local_vs_backlog_md_fields(request) -> None:
    local_card = CardView(
        id=42,
        list_id=1,
        title="Local task",
        status="Doing",
        description="Existing local notes",
        priority="high",
        due_date="2026-12-31",
        labels=("alpha", "beta"),
    )
    local_modal = CardEditorModal(
        statuses=("To Do", "Doing", "Done"),
        default_status="Doing",
        capabilities=BoardCapabilities.local_default(),
        available_priorities=("low", "medium", "high", "urgent"),
        available_labels=("alpha", "beta", "gamma"),
        card=local_card,
    )
    app = _ModalHostApp(local_modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()

        assert _rendered_text(
            local_modal.query_one("#kanban-card-editor-title", Static)
        ) == "Edit #42"
        assert local_modal.query_one("#kanban-card-title-input", Input).value == "Local task"
        assert local_modal.query_one("#kanban-card-status-select", Select).value == "Doing"
        assert local_modal.query_one("#kanban-card-priority-select", Select).value == "high"
        assert local_modal.query_one("#kanban-card-labels-input", Input).value == "alpha, beta"
        assert local_modal.query_one("#kanban-card-due-input", Input).value == "2026-12-31"
        assert (
            local_modal.query_one("#kanban-card-description-input", TextArea).text
            == "Existing local notes"
        )
        assert list(local_modal.query("#kanban-card-assignees-input")) == []
        assert list(local_modal.query("#kanban-card-milestone-input")) == []

        # Clear priority and due date, update labels and description, save.
        local_modal.query_one("#kanban-card-priority-select", Select).value = ""
        local_modal.query_one("#kanban-card-due-input", Input).value = ""
        local_modal.query_one("#kanban-card-labels-input", Input).value = "alpha, gamma"
        local_modal.query_one("#kanban-card-description-input", TextArea).text = "Updated notes"
        await pilot.click("#kanban-card-save")
        await pilot.pause()

    assert len(app.dismissed) == 1
    res = app.dismissed[0]
    assert isinstance(res, CardEditorResult)
    assert res.title == "Local task"
    assert res.status == "Doing"
    assert res.priority is None
    assert res.clear_priority is True
    assert res.due_date is None
    assert res.clear_due_date is True
    assert res.labels == ("alpha", "gamma")
    assert res.description == "Updated notes"

    # Backlog.md card exposes assignees and milestone, hides due date.
    md_card = CardView(
        id="TASK-12",
        list_id="To Do",
        title="MD task",
        status="To Do",
        description="Spec body",
        priority="medium",
        labels=("tui",),
        assignees=("@alice", "@bob"),
        milestone="v2.0",
    )
    md_modal = CardEditorModal(
        statuses=("To Do", "In Progress", "Done"),
        default_status="To Do",
        capabilities=BoardCapabilities.backlog_md(read_only=False),
        available_priorities=("low", "medium", "high"),
        available_labels=("tui", "backend"),
        card=md_card,
    )
    md_app = _ModalHostApp(md_modal)
    async with md_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()

        assert _rendered_text(
            md_modal.query_one("#kanban-card-editor-title", Static)
        ) == "Edit TASK-12"
        assert list(md_modal.query("#kanban-card-due-input")) == []
        assert (
            md_modal.query_one("#kanban-card-assignees-input", Input).value
            == "@alice, @bob"
        )
        assert md_modal.query_one("#kanban-card-milestone-input", Input).value == "v2.0"

        md_modal.query_one("#kanban-card-assignees-input", Input).value = "@alice, @carol"
        md_modal.query_one("#kanban-card-milestone-input", Input).value = ""
        md_modal.query_one("#kanban-card-status-select", Select).value = "In Progress"
        await pilot.click("#kanban-card-save")
        await pilot.pause()

    assert len(md_app.dismissed) == 1
    md_res = md_app.dismissed[0]
    assert isinstance(md_res, CardEditorResult)
    assert md_res.status == "In Progress"
    assert md_res.assignees == ("@alice", "@carol")
    assert md_res.milestone is None
    assert md_res.clear_milestone is True
    assert md_res.clear_due_date is False


@pytest.mark.asyncio
@private_profile_test
async def test_card_editor_escape_cancels(request) -> None:
    modal = CardEditorModal(
        statuses=("To Do", "Done"),
        default_status="To Do",
        capabilities=BoardCapabilities.local_default(),
        available_priorities=("low", "high"),
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

    assert app.dismissed == [None]


@pytest.mark.asyncio
@private_profile_test
async def test_board_switcher_badges_select_and_actions(request) -> None:
    boards = (
        BoardRef(
            board_key="local:1",
            source_kind="local",
            name="Personal [bold]Board[/bold]",
            origin="local_db",
        ),
        BoardRef(
            board_key="backlog:/tmp/saved",
            source_kind="backlog_md",
            name="Saved Repo",
            origin="config",
            project_root="/tmp/saved",
        ),
        BoardRef(
            board_key="backlog:/tmp/ws",
            source_kind="backlog_md",
            name="Workspace Repo",
            read_only=True,
            origin="workspace",
            project_root="/tmp/ws",
        ),
    )

    # 1. Badges + Enter select on current board.
    modal = BoardSwitcherModal(boards, current_board_key="backlog:/tmp/saved")
    app = _ModalHostApp(modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        list_view = modal.query_one("#kanban-board-list", ListView)
        row_texts = [
            _rendered_text(item.query_one(Static)) for item in list_view.children
        ]
        assert "Personal [bold]Board[/bold]" in row_texts[0]
        assert "Local" in row_texts[0]
        assert "Backlog.md" in row_texts[1]
        assert "Backlog.md · Workspace" in row_texts[2]
        assert "RO" in row_texts[2]
        assert list_view.index == 1

        await pilot.press("enter")
        await pilot.pause()

    assert app.dismissed == [
        BoardSwitcherAction(
            kind="select",
            board_key="backlog:/tmp/saved",
            name="Saved Repo",
            path="/tmp/saved",
        )
    ]

    # 2. Create local board.
    create_modal = BoardSwitcherModal(boards, current_board_key="local:1")
    create_app = _ModalHostApp(create_modal)
    async with create_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        create_modal.query_one("#kanban-new-board-name", Input).value = "Sprint 7"
        await pilot.click("#kanban-create-local-board")
        await pilot.pause()

    assert create_app.dismissed == [
        BoardSwitcherAction(kind="create_local", name="Sprint 7")
    ]

    # 3. Rename & Archive local board.
    rename_modal = BoardSwitcherModal(boards, current_board_key="local:1")
    rename_app = _ModalHostApp(rename_modal)
    async with rename_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        rename_modal.query_one("#kanban-new-board-name", Input).value = "Personal Renamed"
        await pilot.click("#kanban-rename-local-board")
        await pilot.pause()

    assert rename_app.dismissed == [
        BoardSwitcherAction(
            kind="rename_local",
            board_key="local:1",
            name="Personal Renamed",
        )
    ]

    archive_modal = BoardSwitcherModal(boards, current_board_key="local:1")
    archive_app = _ModalHostApp(archive_modal)
    async with archive_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#kanban-archive-local-board")
        await pilot.pause()

    assert archive_app.dismissed == [
        BoardSwitcherAction(
            kind="archive_local",
            board_key="local:1",
            name="Personal [bold]Board[/bold]",
        )
    ]

    # 4. Add Backlog.md folder.
    add_modal = BoardSwitcherModal(boards, current_board_key="local:1")
    add_app = _ModalHostApp(add_modal)
    async with add_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        add_modal.query_one("#kanban-backlog-path-input", Input).value = "/projects/demo"
        add_modal.query_one("#kanban-add-backlog-folder", Button).scroll_visible(
            animate=False
        )
        await pilot.pause()
        await pilot.click("#kanban-add-backlog-folder")
        await pilot.pause()

    assert add_app.dismissed == [
        BoardSwitcherAction(kind="add_backlog", path="/projects/demo")
    ]

    # 5. Remove saved (origin == "config") Backlog.md folder.
    remove_modal = BoardSwitcherModal(boards, current_board_key="backlog:/tmp/saved")
    remove_app = _ModalHostApp(remove_modal)
    async with remove_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        remove_modal.query_one("#kanban-remove-backlog-folder", Button).scroll_visible(
            animate=False
        )
        await pilot.pause()
        await pilot.click("#kanban-remove-backlog-folder")
        await pilot.pause()

    assert remove_app.dismissed == [
        BoardSwitcherAction(
            kind="remove_backlog",
            board_key="backlog:/tmp/saved",
            name="Saved Repo",
            path="/tmp/saved",
        )
    ]

    # 6. Workspace-origin Backlog.md disables remove button; Escape cancels.
    ws_modal = BoardSwitcherModal(boards, current_board_key="backlog:/tmp/ws")
    ws_app = _ModalHostApp(ws_modal)
    async with ws_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        assert ws_modal.query_one("#kanban-remove-backlog-folder", Button).disabled is True
        await pilot.press("escape")
        await pilot.pause()

    assert ws_app.dismissed == [None]


@pytest.mark.asyncio
@private_profile_test
async def test_column_manager_modal_actions(request) -> None:
    columns = (
        (10, "To Do", 3),
        (20, "[bold]Doing[/bold]", 1),
        (30, "Done", 5),
    )

    # Add
    add_modal = ColumnManagerModal(columns)
    add_app = _ModalHostApp(add_modal)
    async with add_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        list_view = add_modal.query_one("#kanban-column-list", ListView)
        rows = [_rendered_text(item.query_one(Static)) for item in list_view.children]
        assert "To Do (3)" in rows[0]
        assert "[bold]Doing[/bold] (1)" in rows[1]
        assert "Done (5)" in rows[2]

        add_modal.query_one("#kanban-column-name-input", Input).value = "Review"
        await pilot.click("#kanban-col-add")
        await pilot.pause()
    assert add_app.dismissed == [ColumnManagerAction(kind="create", name="Review")]

    # Rename
    rename_modal = ColumnManagerModal(columns)
    rename_app = _ModalHostApp(rename_modal)
    async with rename_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        rename_modal.query_one("#kanban-column-list", ListView).index = 1
        await pilot.pause()
        rename_modal.query_one("#kanban-column-name-input", Input).value = "In Progress"
        await pilot.click("#kanban-col-rename")
        await pilot.pause()
    assert rename_app.dismissed == [
        ColumnManagerAction(kind="rename", list_id=20, name="In Progress")
    ]

    # Move Up (from index 1)
    up_modal = ColumnManagerModal(columns)
    up_app = _ModalHostApp(up_modal)
    async with up_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        up_modal.query_one("#kanban-column-list", ListView).index = 1
        await pilot.pause()
        await pilot.click("#kanban-col-up")
        await pilot.pause()
    assert up_app.dismissed == [
        ColumnManagerAction(kind="move_up", list_id=20, name="[bold]Doing[/bold]")
    ]

    # Move Down (from index 0)
    down_modal = ColumnManagerModal(columns)
    down_app = _ModalHostApp(down_modal)
    async with down_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#kanban-col-down")
        await pilot.pause()
    assert down_app.dismissed == [
        ColumnManagerAction(kind="move_down", list_id=10, name="To Do")
    ]

    # Archive
    archive_modal = ColumnManagerModal(columns)
    archive_app = _ModalHostApp(archive_modal)
    async with archive_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        archive_modal.query_one("#kanban-column-list", ListView).index = 2
        await pilot.pause()
        await pilot.click("#kanban-col-archive")
        await pilot.pause()
    assert archive_app.dismissed == [
        ColumnManagerAction(kind="archive", list_id=30, name="Done")
    ]

    # Close button -> None
    close_modal = ColumnManagerModal(columns)
    close_app = _ModalHostApp(close_modal)
    async with close_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        await pilot.click("#kanban-col-close")
        await pilot.pause()
    assert close_app.dismissed == [None]


@pytest.mark.asyncio
@private_profile_test
async def test_move_card_modal_default_next_column_and_escape(request) -> None:
    statuses = ("To Do", "[bold]Doing[/bold]", "Done")

    # Selecting default next column ("Doing") with Enter
    modal = MoveCardModal(
        statuses=statuses,
        current_status="To Do",
        card_title="Fix [red]parser[/red]",
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        list_view = modal.query_one("#kanban-move-column-list", ListView)
        assert list_view.index == 1
        await pilot.press("enter")
        await pilot.pause()
    assert app.dismissed == ["[bold]Doing[/bold]"]

    # Last column defaults to current column; Escape cancels to None
    last_modal = MoveCardModal(
        statuses=statuses,
        current_status="Done",
        card_title="Shipped",
    )
    last_app = _ModalHostApp(last_modal)
    async with last_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        assert last_modal.query_one("#kanban-move-column-list", ListView).index == 2
        await pilot.press("escape")
        await pilot.pause()
    assert last_app.dismissed == [None]


@pytest.mark.asyncio
@private_profile_test
async def test_checklist_modal_toggle_add_and_read_only(request) -> None:
    initial_card = CardView(
        id="TASK-9",
        list_id="Doing",
        title="Checklist test",
        status="Doing",
        checklists=(
            ChecklistItemView(
                checklist_id="ac",
                checklist_name="Acceptance Criteria",
                item_id="1",
                text="Write [bold]tests[/bold]",
                checked=False,
            ),
            ChecklistItemView(
                checklist_id="ac",
                checklist_name="Acceptance Criteria",
                item_id="2",
                text="Rebuild CSS",
                checked=True,
            ),
        ),
        checklist_done=1,
        checklist_total=2,
    )
    state = {"card": initial_card}
    toggled: list[tuple[str, str, bool]] = []
    added: list[str] = []

    async def on_toggle(checklist_id: str, item_id: str, checked: bool) -> CardView:
        toggled.append((checklist_id, item_id, checked))
        new_items = tuple(
            replace(item, checked=checked)
            if item.checklist_id == checklist_id and item.item_id == item_id
            else item
            for item in state["card"].checklists
        )
        done = sum(1 for item in new_items if item.checked)
        state["card"] = replace(
            state["card"],
            checklists=new_items,
            checklist_done=done,
            checklist_total=len(new_items),
        )
        return state["card"]

    async def on_add(text: str) -> CardView:
        added.append(text)
        new_item = ChecklistItemView(
            checklist_id="ac",
            checklist_name="Acceptance Criteria",
            item_id=str(len(state["card"].checklists) + 1),
            text=text,
            checked=False,
        )
        new_items = (*state["card"].checklists, new_item)
        done = sum(1 for item in new_items if item.checked)
        state["card"] = replace(
            state["card"],
            checklists=new_items,
            checklist_done=done,
            checklist_total=len(new_items),
        )
        return state["card"]

    modal = ChecklistModal(
        card=initial_card,
        read_only=False,
        on_toggle=on_toggle,
        on_add=on_add,
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()

        list_view = modal.query_one("#kanban-checklist-list", ListView)
        rows = [_rendered_text(item.query_one(Static)) for item in list_view.children]
        assert "[ ] Write [bold]tests[/bold]" in rows[0]
        assert "[x] Rebuild CSS" in rows[1]

        # Toggle first item with Space.
        await pilot.press("space")
        await pilot.pause()
        assert toggled == [("ac", "1", True)]
        rows_after_toggle = [
            _rendered_text(item.query_one(Static)) for item in list_view.children
        ]
        assert "[x] Write [bold]tests[/bold]" in rows_after_toggle[0]

        # Add a new item.
        modal.query_one("#kanban-checklist-add-input", Input).value = "Verify governance"
        await pilot.click("#kanban-checklist-add-button")
        await pilot.pause()
        assert added == ["Verify governance"]
        rows_after_add = [
            _rendered_text(item.query_one(Static)) for item in list_view.children
        ]
        assert len(rows_after_add) == 3
        assert "[ ] Verify governance" in rows_after_add[2]

        # Escape dismisses True because changes occurred.
        await pilot.press("escape")
        await pilot.pause()

    assert app.dismissed == [True]

    # Read-only mode hides add input, ignores toggles, and returns False.
    ro_toggles: list[tuple[str, str, bool]] = []

    async def ro_toggle(cid: str, iid: str, checked: bool) -> CardView:
        ro_toggles.append((cid, iid, checked))
        return initial_card

    ro_modal = ChecklistModal(
        card=initial_card,
        read_only=True,
        on_toggle=ro_toggle,
        on_add=on_add,
    )
    ro_app = _ModalHostApp(ro_modal)
    async with ro_app.run_test(size=(110, 40)) as pilot:
        await pilot.pause()
        assert list(ro_modal.query("#kanban-checklist-add-input")) == []
        await pilot.press("enter")
        await pilot.pause()
        assert ro_toggles == []
        await pilot.press("escape")
        await pilot.pause()

    assert ro_app.dismissed == [False]


@pytest.mark.asyncio
@private_profile_test
async def test_modals_compact_viewport_and_error_handling(request) -> None:
    # CardEditorModal keeps Save/Cancel visible on a compact 80x24 terminal.
    editor = CardEditorModal(
        statuses=("To Do", "Done"),
        default_status="To Do",
        capabilities=BoardCapabilities.local_default(),
        available_priorities=("low", "high"),
    )
    editor_app = _ModalHostApp(editor)
    async with editor_app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        save_btn = editor.query_one("#kanban-card-save", Button)
        assert save_btn.region.y + save_btn.region.height <= 24
        editor.query_one("#kanban-card-title-input", Input).value = "Compact ok"
        await pilot.click("#kanban-card-save")
        await pilot.pause()
    assert len(editor_app.dismissed) == 1
    assert editor_app.dismissed[0].title == "Compact ok"

    # ChecklistModal surfaces callback failures inline without marking changed.
    card = CardView(
        id="TASK-99",
        list_id="To Do",
        title="Error test",
        status="To Do",
        checklists=(
            ChecklistItemView(
                checklist_id="ac",
                checklist_name="AC",
                item_id="1",
                text="Fails on toggle",
                checked=False,
            ),
        ),
    )

    async def failing_toggle(cid: str, iid: str, checked: bool) -> CardView:
        raise RuntimeError("disk conflict")

    async def noop_add(text: str) -> CardView:
        return card

    err_modal = ChecklistModal(
        card=card,
        read_only=False,
        on_toggle=failing_toggle,
        on_add=noop_add,
    )
    err_app = _ModalHostApp(err_modal)
    async with err_app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert "disk conflict" in _rendered_text(
            err_modal.query_one("#kanban-checklist-error", Static)
        )
        # Typing space in add input is NOT hijacked by checklist list toggle.
        add_input = err_modal.query_one("#kanban-checklist-add-input", Input)
        add_input.focus()
        await pilot.pause()
        await pilot.press("a", "space", "b")
        await pilot.pause()
        assert add_input.value == "a b"

        await pilot.click("#kanban-checklist-close")
        await pilot.pause()

    assert err_app.dismissed == [False]


@pytest.mark.asyncio
@private_profile_test
async def test_list_modals_keep_actions_visible_at_80x24_with_15_items(request) -> None:
    # 1. ColumnManagerModal with 15 columns on 80x24 keeps primary & secondary buttons visible.
    many_columns = tuple((i + 1, f"Column {i + 1}", i) for i in range(15))
    col_modal = ColumnManagerModal(many_columns)
    col_app = _ModalHostApp(col_modal)
    async with col_app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        for btn_id in ("#kanban-col-add", "#kanban-col-archive", "#kanban-col-close"):
            btn = col_modal.query_one(btn_id, Button)
            assert btn.region.height > 0
            assert 0 <= btn.region.y and btn.region.y + btn.region.height <= 24
        await pilot.click("#kanban-col-close")
        await pilot.pause()
    assert col_app.dismissed == [None]

    # 2. MoveCardModal with 15 statuses on 80x24 keeps Cancel & Move visible.
    many_statuses = tuple(f"Stage {i + 1}" for i in range(15))
    move_modal = MoveCardModal(
        statuses=many_statuses,
        current_status="Stage 1",
        card_title="Compact move test",
    )
    move_app = _ModalHostApp(move_modal)
    async with move_app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        for btn_id in ("#kanban-move-cancel", "#kanban-move-confirm"):
            btn = move_modal.query_one(btn_id, Button)
            assert btn.region.height > 0
            assert 0 <= btn.region.y and btn.region.y + btn.region.height <= 24
        await pilot.click("#kanban-move-confirm")
        await pilot.pause()
    assert move_app.dismissed == ["Stage 2"]

    # 3. ChecklistModal with 15 items on 80x24 keeps Close button visible.
    many_items = tuple(
        ChecklistItemView(
            checklist_id="ac",
            checklist_name="AC",
            item_id=str(i + 1),
            text=f"Checklist item {i + 1}",
            checked=(i % 2 == 0),
        )
        for i in range(15)
    )
    many_card = CardView(
        id="TASK-15",
        list_id="Doing",
        title="Long checklist",
        status="Doing",
        checklists=many_items,
        checklist_done=8,
        checklist_total=15,
    )

    async def noop_toggle(cid: str, iid: str, checked: bool) -> CardView:
        return many_card

    async def noop_add(text: str) -> CardView:
        return many_card

    chk_modal = ChecklistModal(
        card=many_card,
        read_only=False,
        on_toggle=noop_toggle,
        on_add=noop_add,
    )
    chk_app = _ModalHostApp(chk_modal)
    async with chk_app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        close_btn = chk_modal.query_one("#kanban-checklist-close", Button)
        assert close_btn.region.height > 0
        assert 0 <= close_btn.region.y and close_btn.region.y + close_btn.region.height <= 24
        await pilot.click("#kanban-checklist-close")
        await pilot.pause()
    assert chk_app.dismissed == [False]
