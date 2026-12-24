"""Unit, Pilot, and import-purity tests for Home Kanban state & widget (Task 7)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Select, Static

from Tests.private_profile import private_profile_test
from Tests.UI.consolidated_css import BUNDLED_STYLESHEET, ConsolidatedCSSApp
from tldw_chatbook.Home.home_kanban_state import (
    HOME_KANBAN_DEFAULT_MAX_ITEMS,
    HOME_KANBAN_MAX_ITEMS,
    HOME_KANBAN_MIN_ITEMS,
    PREFERRED_DEFAULT_COLUMNS,
    HomeKanbanCardSummary,
    HomeKanbanColumnState,
    HomeKanbanPreferences,
    coerce_home_kanban_preferences,
    pick_default_column_name,
    serialize_home_kanban_preferences,
)
from tldw_chatbook.Widgets.Home.home_kanban_widget import (
    HomeKanbanBoardOption,
    HomeKanbanCardSelected,
    HomeKanbanColumnWidget,
    HomeKanbanConfigureRequested,
    HomeKanbanOpenBoardRequested,
    HomeKanbanPickerModal,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rendered_text(widget: Static | Button) -> str:
    rendered = widget.render()
    return rendered.plain if hasattr(rendered, "plain") else str(rendered)


class _ColumnHostApp(ConsolidatedCSSApp[None]):
    """Host app mounting HomeKanbanColumnWidget and spying on all bubbled events."""

    CSS_PATH = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_home.tcss",
    ]

    def __init__(self, state: HomeKanbanColumnState) -> None:
        super().__init__()
        self._initial_state = state
        self.leaked_buttons: list[str] = []
        self.card_selected: list[HomeKanbanCardSelected] = []
        self.configure_requested: list[HomeKanbanConfigureRequested] = []
        self.open_board_requested: list[HomeKanbanOpenBoardRequested] = []

    def compose(self) -> ComposeResult:
        yield HomeKanbanColumnWidget(self._initial_state, id="home-kanban-column")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.leaked_buttons.append(event.button.id or "")

    def on_home_kanban_card_selected(self, event: HomeKanbanCardSelected) -> None:
        self.card_selected.append(event)

    def on_home_kanban_configure_requested(
        self, event: HomeKanbanConfigureRequested
    ) -> None:
        self.configure_requested.append(event)

    def on_home_kanban_open_board_requested(
        self, event: HomeKanbanOpenBoardRequested
    ) -> None:
        self.open_board_requested.append(event)


class _ModalHostApp(ConsolidatedCSSApp[None]):
    """Host app that pushes HomeKanbanPickerModal and records dismissed results."""

    CSS_PATH = [
        BUNDLED_STYLESHEET,
        BUNDLED_STYLESHEET.parent / "screen_feature_home.tcss",
    ]

    def __init__(self, modal: HomeKanbanPickerModal) -> None:
        super().__init__()
        self._modal = modal
        self.dismissed: list[Any] = []

    def compose(self) -> ComposeResult:
        yield Static("host", id="home-kanban-modal-host")

    def on_mount(self) -> None:
        self.push_screen(self._modal, callback=self.dismissed.append)


def test_home_kanban_preferences_coercion_clamping_and_serialization() -> None:
    assert HOME_KANBAN_DEFAULT_MAX_ITEMS == 8
    assert HOME_KANBAN_MIN_ITEMS == 1
    assert HOME_KANBAN_MAX_ITEMS == 25
    assert PREFERRED_DEFAULT_COLUMNS == ("to do", "upcoming")

    defaults = HomeKanbanPreferences()
    assert defaults == HomeKanbanPreferences(board_key="", column_name="", max_items=8)

    # Non-mapping inputs fall back to defaults.
    for bad in (None, "local:1", 42, ["local:1"]):
        assert coerce_home_kanban_preferences(bad) == defaults

    # Strings stripped, valid int accepted.
    coerced = coerce_home_kanban_preferences(
        {
            "board_key": "  local:7  ",
            "column_name": "  To Do  ",
            "max_items": 12,
        }
    )
    assert coerced == HomeKanbanPreferences(
        board_key="local:7",
        column_name="To Do",
        max_items=12,
    )

    # Clamping into 1..25 (int and numeric string).
    assert coerce_home_kanban_preferences({"max_items": 0}).max_items == 1
    assert coerce_home_kanban_preferences({"max_items": -10}).max_items == 1
    assert coerce_home_kanban_preferences({"max_items": 25}).max_items == 25
    assert coerce_home_kanban_preferences({"max_items": 999}).max_items == 25
    assert coerce_home_kanban_preferences({"max_items": "15"}).max_items == 15
    assert coerce_home_kanban_preferences({"max_items": "0"}).max_items == 1
    assert coerce_home_kanban_preferences({"max_items": "50"}).max_items == 25

    # Bools, floats, None, and garbage strings fall back to 8.
    for invalid_max in (True, False, None, 3.5, "not-a-number", "", []):
        assert (
            coerce_home_kanban_preferences({"max_items": invalid_max}).max_items
            == HOME_KANBAN_DEFAULT_MAX_ITEMS
        )

    # Non-string board_key / column_name become "".
    non_str = coerce_home_kanban_preferences(
        {"board_key": 123, "column_name": None, "max_items": 5}
    )
    assert non_str == HomeKanbanPreferences(board_key="", column_name="", max_items=5)

    # Serialization normalizes and round-trips cleanly.
    serialized = serialize_home_kanban_preferences(
        HomeKanbanPreferences(board_key="  backlog:/tmp  ", column_name="  Doing ", max_items=99)
    )
    assert serialized == {
        "board_key": "backlog:/tmp",
        "column_name": "Doing",
        "max_items": 25,
    }
    assert coerce_home_kanban_preferences(serialized) == HomeKanbanPreferences(
        board_key="backlog:/tmp",
        column_name="Doing",
        max_items=25,
    )


def test_pick_default_column_name_prefers_todo_and_upcoming() -> None:
    # Prefers "to do" even when "upcoming" appears first.
    assert pick_default_column_name(("Done", "Upcoming", "To Do")) == "To Do"
    assert pick_default_column_name(("Backlog", "  to do  ", "Done")) == "to do"

    # Falls back to "upcoming" when "to do" is absent.
    assert pick_default_column_name(("Backlog", "UPCOMING", "In Progress")) == "UPCOMING"

    # Falls back to first non-empty status otherwise.
    assert pick_default_column_name(("Backlog", "In Progress", "Done")) == "Backlog"
    assert pick_default_column_name(("", "   ", "Review")) == "Review"

    # Empty or blank sequences return "".
    assert pick_default_column_name(()) == ""
    assert pick_default_column_name(("", "   ")) == ""


@pytest.mark.asyncio
@private_profile_test
async def test_home_kanban_widget_renders_markup_safe_cards_stops_button_events_and_skips_unchanged_sync(
    request,
) -> None:
    initial_state = HomeKanbanColumnState(
        status="ready",
        board_key="backlog:/repo/backlog",
        board_name="[bold]Ops[/bold]",
        source_kind="backlog_md",
        read_only=False,
        column_name="[red]To Do[/red]",
        total_count=5,
        cards=(
            HomeKanbanCardSummary(
                card_id="TASK-101",
                display_id="TASK-101",
                title="[WIP] [bold]Fix[/bold] parser",
                priority="high",
                due_date="2026-12-31",
                checklist_done=2,
                checklist_total=3,
            ),
            HomeKanbanCardSummary(
                card_id="TASK-102",
                display_id="TASK-102",
                title="Ship [italic]widget[/italic]",
                priority=None,
            ),
        ),
    )

    app = _ColumnHostApp(initial_state)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        widget = app.query_one("#home-kanban-column", HomeKanbanColumnWidget)

        # Header renders literal brackets without markup parsing.
        title = widget.query_one("#home-kanban-title", Static)
        assert _rendered_text(title) == "[bold]Ops[/bold] · [red]To Do[/red] (5)"

        # Card rows render literal brackets, metadata, and expose card_id.
        card0 = widget.query_one("#home-kanban-card-0", Button)
        card1 = widget.query_one("#home-kanban-card-1", Button)
        assert getattr(card0, "card_id", None) == "TASK-101"
        assert getattr(card1, "card_id", None) == "TASK-102"
        card0_text = _rendered_text(card0)
        assert "TASK-101" in card0_text
        assert "[high]" in card0_text
        assert "[WIP] [bold]Fix[/bold] parser" in card0_text
        assert "2026-12-31" in card0_text
        assert "[✓ 2/3]" in card0_text
        assert "[italic]widget[/italic]" in _rendered_text(card1)

        # Overflow hint appears when total_count > len(cards).
        more_hint = widget.query_one("#home-kanban-more-hint", Static)
        assert _rendered_text(more_hint) == "+3 more in Kanban"

        # Clicking card, Select, and Open emits typed messages and stops Button.Pressed.
        await pilot.click("#home-kanban-card-0")
        await pilot.pause()
        assert len(app.card_selected) == 1
        assert app.card_selected[0].board_key == "backlog:/repo/backlog"
        assert app.card_selected[0].column_name == "[red]To Do[/red]"
        assert app.card_selected[0].card_id == "TASK-101"

        await pilot.click("#home-kanban-configure")
        await pilot.pause()
        assert len(app.configure_requested) == 1

        await pilot.click("#home-kanban-open-board")
        await pilot.pause()
        assert len(app.open_board_requested) == 1
        assert app.open_board_requested[0].board_key == "backlog:/repo/backlog"
        assert app.open_board_requested[0].column_name == "[red]To Do[/red]"

        # Zero Button.Pressed events leaked to host screen/app.
        assert app.leaked_buttons == []

        # Equality-gated sync_state skips refresh(recompose=True) on identical state.
        recompose_calls = 0
        original_refresh = widget.refresh

        def _counting_refresh(*args: Any, **kwargs: Any) -> Any:
            nonlocal recompose_calls
            if kwargs.get("recompose"):
                recompose_calls += 1
            return original_refresh(*args, **kwargs)

        widget.refresh = _counting_refresh  # type: ignore[method-assign]
        existing_card0 = widget.query_one("#home-kanban-card-0", Button)

        widget.sync_state(
            HomeKanbanColumnState(
                status="ready",
                board_key="backlog:/repo/backlog",
                board_name="[bold]Ops[/bold]",
                source_kind="backlog_md",
                read_only=False,
                column_name="[red]To Do[/red]",
                total_count=5,
                cards=initial_state.cards,
            )
        )
        await pilot.pause()
        assert recompose_calls == 0
        assert widget.query_one("#home-kanban-card-0", Button) is existing_card0

        # Changed state triggers exactly one recompose and updates the DOM.
        updated_state = HomeKanbanColumnState(
            status="ready",
            board_key="backlog:/repo/backlog",
            board_name="Ops",
            column_name="Done",
            total_count=1,
            cards=(
                HomeKanbanCardSummary(
                    card_id="TASK-200",
                    display_id="TASK-200",
                    title="Completed item",
                ),
            ),
        )
        widget.sync_state(updated_state)
        await pilot.pause()
        assert recompose_calls == 1
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == "Ops · Done (1)"
        assert len(list(widget.query("Button.home-kanban-card-row"))) == 1
        assert len(list(widget.query("#home-kanban-more-hint"))) == 0


@pytest.mark.asyncio
@private_profile_test
async def test_home_kanban_widget_empty_unconfigured_and_unavailable_states(
    request,
) -> None:
    app = _ColumnHostApp(HomeKanbanColumnState(status="loading"))
    async with app.run_test(size=(90, 28)) as pilot:
        await pilot.pause()
        widget = app.query_one("#home-kanban-column", HomeKanbanColumnWidget)

        # Loading state
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == "Kanban"
        assert _rendered_text(widget.query_one("#home-kanban-empty-copy", Static)).strip() != ""
        assert list(widget.query("Button.home-kanban-card-row")) == []

        # Empty state with board/column name
        widget.sync_state(
            HomeKanbanColumnState(
                status="empty",
                board_key="local:1",
                board_name="Sprint [Q4]",
                column_name="To Do",
                total_count=0,
            )
        )
        await pilot.pause()
        assert (
            _rendered_text(widget.query_one("#home-kanban-title", Static))
            == "Sprint [Q4] · To Do (0)"
        )
        assert _rendered_text(widget.query_one("#home-kanban-empty-copy", Static)).strip() != ""
        assert list(widget.query("Button.home-kanban-card-row")) == []

        # Unconfigured state
        widget.sync_state(HomeKanbanColumnState(status="unconfigured"))
        await pilot.pause()
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == "Kanban"
        assert _rendered_text(widget.query_one("#home-kanban-empty-copy", Static)).strip() != ""

        # Unavailable state with markup-hostile custom message
        widget.sync_state(
            HomeKanbanColumnState(
                status="unavailable",
                message="[err] Folder [missing] cannot be read",
            )
        )
        await pilot.pause()
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == "Kanban"
        assert (
            _rendered_text(widget.query_one("#home-kanban-empty-copy", Static))
            == "[err] Folder [missing] cannot be read"
        )


@pytest.mark.asyncio
@private_profile_test
async def test_home_kanban_picker_modal_cascades_columns_and_returns_preferences(
    request,
) -> None:
    requested_boards: list[str] = []
    columns_by_board = {
        "local:1": ("Backlog", "To Do", "In Progress", "Done"),
        "backlog:/repo": ("Inbox", "Upcoming", "[bold]Review[/bold]"),
    }

    async def _load_columns(board_key: str) -> tuple[str, ...]:
        requested_boards.append(board_key)
        await asyncio.sleep(0)
        return columns_by_board[board_key]

    modal = HomeKanbanPickerModal(
        boards=(
            HomeKanbanBoardOption(board_key="local:1", label="[Local] Main"),
            HomeKanbanBoardOption(board_key="backlog:/repo", label="Backlog [bold]Repo[/bold]"),
        ),
        current=HomeKanbanPreferences(
            board_key="local:1",
            column_name="In Progress",
            max_items=8,
        ),
        load_columns=_load_columns,
    )

    app = _ModalHostApp(modal)
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        await pilot.pause()

        board_select = modal.query_one("#home-kanban-picker-board", Select)
        column_select = modal.query_one("#home-kanban-picker-column", Select)
        max_select = modal.query_one("#home-kanban-picker-max", Select)
        save_btn = modal.query_one("#home-kanban-picker-save", Button)

        assert requested_boards == ["local:1"]
        assert board_select.value == "local:1"
        assert column_select.value == "In Progress"
        assert max_select.value == 8
        assert not save_btn.disabled

        # Switch board -> cascades to load_columns("backlog:/repo") and picks "Upcoming".
        board_select.value = "backlog:/repo"
        await pilot.pause()
        await pilot.pause()

        assert requested_boards == ["local:1", "backlog:/repo"]
        assert column_select.value == "Upcoming"

        # Change column to markup-hostile column and max items to 12, then Save.
        column_select.value = "[bold]Review[/bold]"
        max_select.value = 12
        await pilot.pause()

        await pilot.click("#home-kanban-picker-save")
        await pilot.pause()

    assert app.dismissed == [
        HomeKanbanPreferences(
            board_key="backlog:/repo",
            column_name="[bold]Review[/bold]",
            max_items=12,
        )
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_home_kanban_picker_modal_empty_boards_and_cancel(request) -> None:
    async def _never_called(board_key: str) -> tuple[str, ...]:
        raise AssertionError(f"Should not load columns for {board_key}")

    modal = HomeKanbanPickerModal(
        boards=(),
        current=HomeKanbanPreferences(),
        load_columns=_never_called,
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()

        save_btn = modal.query_one("#home-kanban-picker-save", Button)
        assert save_btn.disabled is True

        empty_msg = modal.query_one("#home-kanban-picker-empty", Static)
        assert (
            _rendered_text(empty_msg)
            == "No Kanban boards available yet — open Kanban (F9) to create one or add a Backlog.md folder."
        )

        # Cancel dismisses with None.
        await pilot.click("#home-kanban-picker-cancel")
        await pilot.pause()

    assert app.dismissed == [None]


@pytest.mark.asyncio
@private_profile_test
async def test_home_kanban_picker_modal_handles_load_failure_and_80x24_escape(
    request,
) -> None:
    async def _failing_loader(board_key: str) -> tuple[str, ...]:
        raise RuntimeError(f"[boom] failed for {board_key}")

    modal = HomeKanbanPickerModal(
        boards=(HomeKanbanBoardOption(board_key="local:1", label="Main"),),
        current=HomeKanbanPreferences(board_key="local:1", column_name="To Do", max_items=8),
        load_columns=_failing_loader,
    )
    app = _ModalHostApp(modal)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await pilot.pause()

        save_btn = modal.query_one("#home-kanban-picker-save", Button)
        assert save_btn.disabled is True
        status = modal.query_one("#home-kanban-picker-status", Static)
        assert "[boom] failed for local:1" in _rendered_text(status)

        # Escape safely cancels and dismisses with None.
        await pilot.press("escape")
        await pilot.pause()

    assert app.dismissed == [None]


def test_home_kanban_modules_import_purity() -> None:
    """Neither home_kanban_state nor home_kanban_widget may import Kanban_Interop or tldw_api."""
    code = (
        "import json, sys\n"
        "import tldw_chatbook.Home.home_kanban_state\n"
        "import tldw_chatbook.Widgets.Home.home_kanban_widget\n"
        "forbidden = [m for m in sys.modules if "
        "m == 'tldw_chatbook.Kanban_Interop' or m.startswith('tldw_chatbook.Kanban_Interop.') "
        "or m == 'tldw_chatbook.tldw_api' or m.startswith('tldw_chatbook.tldw_api.') "
        "or 'LocalKanbanService' in m]\n"
        "print(json.dumps(sorted(forbidden)))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    forbidden_loaded = json.loads(proc.stdout.strip())
    assert forbidden_loaded == [], f"Unexpected heavy Kanban imports on boot: {forbidden_loaded}"


# ===========================================================================
# Task 8: HomeScreen integration, responsive layout, lazy DB & import purity
# ===========================================================================


def _make_backlog_project_for_home(
    root: Path,
    *,
    project_name: str = "Home Backlog",
    statuses: tuple[str, ...] = ("Backlog", "To Do", "In Progress"),
    tasks: dict[str, str] | None = None,
) -> Path:
    backlog_dir = root / "backlog"
    tasks_dir = backlog_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    statuses_yaml = "\n".join(f"  - {status}" for status in statuses)
    (backlog_dir / "config.yml").write_text(
        f"project_name: {project_name}\n"
        f"statuses:\n{statuses_yaml}\n"
        f"default_status: {statuses[0]}\n",
        encoding="utf-8",
    )
    if tasks:
        for filename, content in tasks.items():
            (tasks_dir / filename).write_text(content, encoding="utf-8")
    return root.resolve()


async def _wait_for_widget_predicate(pilot, predicate, *, steps: int = 80) -> None:
    for _ in range(steps):
        if predicate():
            return
        await pilot.pause(0.05)
    assert predicate()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_local_kanban_board_renders_cards_and_navigates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Constants import (
        KANBAN_NAV_CONTEXT_BOARD_KEY,
        KANBAN_NAV_CONTEXT_CARD_ID,
        KANBAN_NAV_CONTEXT_COLUMN,
        TAB_KANBAN,
    )
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.Kanban_Interop.board_source import CardCreatePayload
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )

    db_path = tmp_path / "tldw_chatbook_kanban.db"
    service = LocalKanbanService(db_path=db_path)
    app_config: dict[str, Any] = {}
    catalog = KanbanBoardCatalog(
        local_service=service,
        local_db_path=db_path,
        app_config_getter=lambda: app_config,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )
    board_ref = await catalog.local_adapter.create_board(
        "Personal", columns=("To Do", "Doing", "Done")
    )
    card1 = await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(title="Write Task 8 tests", status="To Do", priority="high"),
    )
    await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(title="Rebuild CSS bundle", status="To Do"),
    )
    await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(title="In progress item", status="Doing"),
    )

    app_config["home"] = {
        "kanban_widget": {
            "selection": {
                "board_key": board_ref.board_key,
                "column_name": "To Do",
                "max_items": 8,
            }
        }
    }

    app = _build_test_app()
    app.app_config = app_config
    app._kanban_board_catalog = catalog
    host = HomeHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host)
        await _wait_for_widget_predicate(
            pilot,
            lambda: len(list(home.query("#home-kanban-card-0"))) == 1,
        )

        widget = home.query_one("#home-kanban-widget", HomeKanbanColumnWidget)
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == (
            "Personal · To Do (2)"
        )
        card0 = widget.query_one("#home-kanban-card-0", Button)
        assert "Write Task 8 tests" in _rendered_text(card0)

        await pilot.click("#home-kanban-card-0")
        await pilot.pause()

        assert host.seen_routes[-1] == TAB_KANBAN
        assert host.seen_contexts[-1] == {
            KANBAN_NAV_CONTEXT_BOARD_KEY: board_ref.board_key,
            KANBAN_NAV_CONTEXT_COLUMN: "To Do",
            KANBAN_NAV_CONTEXT_CARD_ID: card1.id,
        }

        await pilot.click("#home-kanban-open-board")
        await pilot.pause()

        assert host.seen_routes[-1] == TAB_KANBAN
        assert host.seen_contexts[-1] == {
            KANBAN_NAV_CONTEXT_BOARD_KEY: board_ref.board_key,
            KANBAN_NAV_CONTEXT_COLUMN: "To Do",
        }


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_backlog_md_displays_todo_and_picker_persists_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    saved_calls: list[tuple[str, str, Any]] = []

    def _fake_save(section: str, key: str, value: Any) -> bool:
        saved_calls.append((section, key, value))
        return True

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(home_screen_module, "save_setting_to_cli_config", _fake_save)

    proj = _make_backlog_project_for_home(
        tmp_path / "demo_repo",
        project_name="Demo Repo",
        statuses=("Backlog", "To Do", "In Progress"),
        tasks={
            "task-1 - ship-home.md": (
                "---\n"
                "id: TASK-1\n"
                "title: Ship Home Kanban widget\n"
                "status: To Do\n"
                "priority: high\n"
                "---\n"
            ),
            "task-2 - polish-css.md": (
                "---\n"
                "id: TASK-2\n"
                "title: Polish responsive CSS\n"
                "status: In Progress\n"
                "---\n"
            ),
        },
    )

    app_config: dict[str, Any] = {"kanban": {"backlog_projects": [str(proj)]}}
    catalog = KanbanBoardCatalog(
        local_db_path=tmp_path / "nonexistent_kanban.db",
        app_config_getter=lambda: app_config,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )

    app = _build_test_app()
    app.app_config = app_config
    app._kanban_board_catalog = catalog
    host = HomeHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host)
        await _wait_for_widget_predicate(
            pilot,
            lambda: len(list(home.query("#home-kanban-card-0"))) == 1,
        )

        widget = home.query_one("#home-kanban-widget", HomeKanbanColumnWidget)
        assert _rendered_text(widget.query_one("#home-kanban-title", Static)) == (
            "Demo Repo · To Do (1)"
        )
        assert "Ship Home Kanban widget" in _rendered_text(
            widget.query_one("#home-kanban-card-0", Button)
        )

        # Open picker modal via Select button and switch column to "In Progress".
        # Settle layout after the widget recompose so click hits the new button region.
        await pilot.pause()
        await pilot.click("#home-kanban-configure")
        await _wait_for_widget_predicate(
            pilot,
            lambda: isinstance(host.screen, HomeKanbanPickerModal),
        )
        modal = host.screen
        assert isinstance(modal, HomeKanbanPickerModal)
        await _wait_for_widget_predicate(
            pilot,
            lambda: not modal.query_one("#home-kanban-picker-save", Button).disabled,
        )

        column_select = modal.query_one("#home-kanban-picker-column", Select)
        column_select.value = "In Progress"
        await pilot.pause()

        await pilot.click("#home-kanban-picker-save")
        await _wait_for_widget_predicate(
            pilot,
            lambda: (
                not isinstance(host.screen, HomeKanbanPickerModal)
                and len(saved_calls) == 1
                and _rendered_text(widget.query_one("#home-kanban-title", Static))
                == "Demo Repo · In Progress (1)"
            ),
        )

        expected_selection = {
            "board_key": f"backlog_md:{proj}",
            "column_name": "In Progress",
            "max_items": 8,
        }
        assert saved_calls == [("home.kanban_widget", "selection", expected_selection)]
        assert app_config["home"]["kanban_widget"]["selection"] == expected_selection
        assert "Polish responsive CSS" in _rendered_text(
            widget.query_one("#home-kanban-card-0", Button)
        )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_fresh_profile_never_creates_local_kanban_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )

    db_path = tmp_path / "tldw_chatbook_kanban.db"

    def _forbid_local_service() -> Any:
        raise AssertionError("Fresh Home mount must never open LocalKanbanService")

    app_config: dict[str, Any] = {}
    catalog = KanbanBoardCatalog(
        local_db_path=db_path,
        local_service_getter=_forbid_local_service,
        app_config_getter=lambda: app_config,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )

    app = _build_test_app()
    app.app_config = app_config
    app._kanban_board_catalog = catalog
    host = HomeHarness(app)

    async with host.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host)
        await _wait_for_widget_predicate(
            pilot,
            lambda: (
                home.query_one("#home-kanban-widget", HomeKanbanColumnWidget).state.status
                == "unconfigured"
            ),
        )
        widget = home.query_one("#home-kanban-widget", HomeKanbanColumnWidget)
        assert "No Kanban board yet" in _rendered_text(
            widget.query_one("#home-kanban-empty-copy", Static)
        )

    assert not db_path.exists()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_responsive_layout_wide_horizontal_and_narrow_stacked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Home.dashboard_state import HomeDashboardInput
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )

    # Wide viewport (140x42): rail, canvas, and kanban widget side-by-side.
    app_wide = _build_test_app()
    app_wide._home_dashboard_test_input = HomeDashboardInput(model_ready=False)
    host_wide = HomeHarness(app_wide)
    async with host_wide.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host_wide)
        await _wait_for_widget_predicate(
            pilot,
            lambda: len(list(home.query("#home-kanban-widget"))) == 1,
        )
        await pilot.pause()

        main_region = home.query_one("#home-main-region")
        rail = home.query_one("#home-rail")
        canvas = home.query_one("#home-canvas")
        kanban = home.query_one("#home-kanban-widget")

        assert not main_region.has_class("home-main-stacked")
        assert rail.region.y == canvas.region.y == kanban.region.y
        assert rail.region.x < canvas.region.x < kanban.region.x
        assert rail.region.width > 0 and canvas.region.width > 0 and kanban.region.width > 0

    # Narrow viewport (80x24): rail + canvas side-by-side, kanban stacked below canvas.
    app_narrow = _build_test_app()
    app_narrow._home_dashboard_test_input = HomeDashboardInput(model_ready=False)
    host_narrow = HomeHarness(app_narrow)
    async with host_narrow.run_test(size=(80, 24)) as pilot:
        home = _active_home_screen(host_narrow)
        await _wait_for_widget_predicate(
            pilot,
            lambda: len(list(home.query("#home-kanban-widget"))) == 1,
        )
        await pilot.pause()

        main_region = home.query_one("#home-main-region")
        rail = home.query_one("#home-rail")
        canvas = home.query_one("#home-canvas")
        kanban = home.query_one("#home-kanban-widget")
        primary_action = home.query_one("#home-primary-action")

        assert main_region.has_class("home-main-stacked")
        assert rail.region.y == canvas.region.y
        assert rail.region.x < canvas.region.x
        assert kanban.region.x == canvas.region.x
        assert kanban.region.y >= canvas.region.y + canvas.region.height
        assert kanban.region.height > 0
        assert kanban.region.y + kanban.region.height <= 24
        assert primary_action.region.y + primary_action.region.height <= 24


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_unavailable_board_and_deleted_column_degrade_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )

    proj = _make_backlog_project_for_home(
        tmp_path / "repo_missing_col",
        project_name="Repo",
        statuses=("To Do", "Done"),
    )

    # 1. Missing board_key -> unavailable with clear guidance.
    app_config_missing: dict[str, Any] = {
        "kanban": {"backlog_projects": [str(proj)]},
        "home": {
            "kanban_widget": {
                "selection": {
                    "board_key": "local:999",
                    "column_name": "To Do",
                    "max_items": 8,
                }
            }
        },
    }
    catalog_missing = KanbanBoardCatalog(
        local_db_path=tmp_path / "no_db.db",
        app_config_getter=lambda: app_config_missing,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )
    app1 = _build_test_app()
    app1.app_config = app_config_missing
    app1._kanban_board_catalog = catalog_missing
    host1 = HomeHarness(app1)

    async with host1.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host1)
        await _wait_for_widget_predicate(
            pilot,
            lambda: (
                home.query_one("#home-kanban-widget", HomeKanbanColumnWidget).state.status
                == "unavailable"
            ),
        )
        widget = home.query_one("#home-kanban-widget", HomeKanbanColumnWidget)
        assert (
            _rendered_text(widget.query_one("#home-kanban-empty-copy", Static))
            == "Selected board is unavailable — click Select to choose another."
        )

    # 2. Existing board but deleted/renamed column -> unavailable.
    app_config_bad_col: dict[str, Any] = {
        "kanban": {"backlog_projects": [str(proj)]},
        "home": {
            "kanban_widget": {
                "selection": {
                    "board_key": f"backlog_md:{proj}",
                    "column_name": "Deleted Column",
                    "max_items": 8,
                }
            }
        },
    }
    catalog_bad_col = KanbanBoardCatalog(
        local_db_path=tmp_path / "no_db.db",
        app_config_getter=lambda: app_config_bad_col,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )
    app2 = _build_test_app()
    app2.app_config = app_config_bad_col
    app2._kanban_board_catalog = catalog_bad_col
    host2 = HomeHarness(app2)

    async with host2.run_test(size=(140, 42)) as pilot:
        home = _active_home_screen(host2)
        await _wait_for_widget_predicate(
            pilot,
            lambda: (
                home.query_one("#home-kanban-widget", HomeKanbanColumnWidget).state.status
                == "unavailable"
            ),
        )


def test_home_screen_import_purity() -> None:
    """Importing HomeScreen must NOT import Kanban_Interop, LocalKanbanService, or tldw_api.kanban_schemas."""
    code = (
        "import json, sys\n"
        "import tldw_chatbook.UI.Screens.home_screen\n"
        "forbidden = [m for m in sys.modules if "
        "m == 'tldw_chatbook.Kanban_Interop' or m.startswith('tldw_chatbook.Kanban_Interop.') "
        "or m == 'tldw_chatbook.tldw_api.kanban_schemas' "
        "or 'LocalKanbanService' in m]\n"
        "print(json.dumps(sorted(forbidden)))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    forbidden_loaded = json.loads(proc.stdout.strip())
    assert forbidden_loaded == [], (
        f"Unexpected heavy Kanban imports from home_screen: {forbidden_loaded}"
    )


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_home_screen_kanban_header_stacks_title_above_compact_actions_without_truncating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.containers import Horizontal
    from Tests.UI.app_factory import _build_test_app
    from Tests.UI.test_home_screen import HomeHarness, _active_home_screen
    from tldw_chatbook.Kanban_Interop.board_catalog import KanbanBoardCatalog
    from tldw_chatbook.Kanban_Interop.board_source import CardCreatePayload
    from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
    from tldw_chatbook.UI.Screens import home_screen as home_screen_module

    monkeypatch.setattr(
        home_screen_module, "get_cli_setting", lambda *args, **kwargs: None
    )

    db_path = tmp_path / "header_home_kanban.db"
    service = LocalKanbanService(db_path=db_path)
    app_config: dict[str, Any] = {}
    catalog = KanbanBoardCatalog(
        local_service=service,
        local_db_path=db_path,
        app_config_getter=lambda: app_config,
        config_reader=lambda _section: {},
        config_saver=lambda _s, _k, _v: True,
        lock_dir=tmp_path / "locks",
    )
    board_ref = await catalog.local_adapter.create_board(
        "Personal", columns=("To Do", "Doing", "Done")
    )
    await catalog.local_adapter.create_card(
        board_ref,
        CardCreatePayload(title="Write docs", status="To Do"),
    )
    app_config["home"] = {
        "kanban_widget": {
            "selection": {
                "board_key": board_ref.board_key,
                "column_name": "To Do",
                "max_items": 8,
            }
        }
    }

    app = _build_test_app()
    app.app_config = app_config
    app._kanban_board_catalog = catalog
    host = HomeHarness(app)

    async with host.run_test(size=(140, 40)) as pilot:
        home = _active_home_screen(host)
        await _wait_for_widget_predicate(
            pilot,
            lambda: len(list(home.query("#home-kanban-card-0"))) == 1,
        )
        await pilot.pause()

        widget = home.query_one("#home-kanban-widget", HomeKanbanColumnWidget)
        title = widget.query_one("#home-kanban-title", Static)
        actions = widget.query_one(".home-kanban-header-actions", Horizontal)
        configure_btn = actions.query_one("#home-kanban-configure", Button)
        open_btn = actions.query_one("#home-kanban-open-board", Button)

        # Title sits on line 1 across the full inner width; actions sit in a 1-row bar beneath it.
        assert title.region.width == widget.content_region.width
        assert title.region.bottom <= actions.region.y
        assert actions.region.height == 1
        assert configure_btn.region.y == open_btn.region.y
        assert configure_btn.region.right < open_btn.region.x

        # "Personal · To Do (1)" fits cleanly on 1 line with zero ellipsis truncation.
        assert title.region.height == 1
        rendered_lines = [title.render_line(y).text for y in range(title.size.height)]
        assert "…" not in "".join(rendered_lines)
        assert "Personal · To Do (1)" in "".join(rendered_lines)

        # Longer board + column title also renders completely without ellipsis truncation.
        widget.sync_state(
            HomeKanbanColumnState(
                status="ready",
                board_key="backlog_md:/tmp/uat",
                board_name="UAT Demo Backlog",
                column_name="In Progress",
                total_count=3,
                cards=(
                    HomeKanbanCardSummary(
                        card_id="TASK-1",
                        display_id="TASK-1",
                        title="Check header",
                    ),
                ),
            )
        )
        await pilot.pause()

        title = widget.query_one("#home-kanban-title", Static)
        actions = widget.query_one(".home-kanban-header-actions", Horizontal)
        assert title.region.bottom <= actions.region.y
        rendered_long = " ".join(
            title.render_line(y).text.strip() for y in range(title.size.height)
        )
        assert "…" not in rendered_long
        assert "UAT Demo Backlog" in rendered_long
        assert "In Progress (3)" in rendered_long
