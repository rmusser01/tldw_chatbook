"""Regression tests for Tier 4 · Workflow #18 (Productivity Surfaces & Shell Coherence)."""

from __future__ import annotations

from collections import deque
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import ComposeResult
from textual.binding import Binding
from textual.widgets import Button, Input, RichLog, Static

from Tests.Calendar.fixtures.pr3019_responses import CALENDAR_RESPONSE
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook import app as app_module
from tldw_chatbook.Calendar_Interop import CalendarScopeService, LocalCalendarService
from tldw_chatbook.Home.dashboard_state import HomeDashboardInput
from tldw_chatbook.UI.Calendar.calendar_modals import CalendarItemModal
from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
from tldw_chatbook.UI.Kanban.board_models import BoardSnapshot, CardView
from tldw_chatbook.UI.Kanban.kanban_board_screen import KanbanBoardScreen
from tldw_chatbook.UI.Logs_Window import LogsWindow
from tldw_chatbook.UI.Screens.home_screen import HomeScreen
from tldw_chatbook.UI.Screens.logs_screen import LogsScreen
from tldw_chatbook.UI.Screens.writing_screen import WritingScreen
from tldw_chatbook.UI.Workbench.help import WorkbenchHelpPanel
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService
from tldw_chatbook.tldw_api.calendar_schemas import CalendarResponse

pytestmark = pytest.mark.bootstrap_profile


# ---------------------------------------------------------------------------
# WF18-01: Humanized F1 Help titles + F6 pane cycling on all 5 screens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls_name", "screen_name", "expected_title"),
    [
        ("HomeScreen", "home", "Home Shortcuts"),
        ("KanbanBoardScreen", "kanban", "Kanban Shortcuts"),
        ("CalendarScreen", "calendar", "Calendar Shortcuts"),
        ("WritingScreen", "writing", "Writing Shortcuts"),
        ("LogsScreen", "logs", "Logs Shortcuts"),
    ],
)
def test_f1_help_humanizes_screen_titles(
    cls_name: str, screen_name: str, expected_title: str
) -> None:
    screen_cls = type(
        cls_name,
        (),
        {
            "screen_name": screen_name,
            "BINDINGS": [Binding("r", "refresh", "Refresh")],
        },
    )
    pushed: list[object] = []
    ctx = SimpleNamespace(
        screen=screen_cls(),
        current_tab=screen_name,
        push_screen=pushed.append,
    )

    app_module.TldwCli._show_generic_screen_help(ctx)

    assert len(pushed) == 1
    panel = pushed[0]
    assert isinstance(panel, WorkbenchHelpPanel)
    assert panel.state.title == expected_title


def test_f1_help_honors_explicit_screen_help_title() -> None:
    class CustomScreen:
        screen_name = "home"
        SCREEN_HELP_TITLE = "Custom Productivity Shortcuts"
        BINDINGS = [Binding("r", "refresh", "Refresh")]

    pushed: list[object] = []
    ctx = SimpleNamespace(
        screen=CustomScreen(),
        current_tab="home",
        push_screen=pushed.append,
    )

    app_module.TldwCli._show_generic_screen_help(ctx)

    assert len(pushed) == 1
    panel = pushed[0]
    assert isinstance(panel, WorkbenchHelpPanel)
    assert panel.state.title == "Custom Productivity Shortcuts"


class _HomePaneHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self) -> None:
        super().__init__()
        self._home_dashboard_test_input = HomeDashboardInput(
            runtime_source="local",
            model_ready=True,
        )
        self.app_config: dict = {}
        self.providers_models: dict = {}

    def on_mount(self) -> None:
        self.push_screen(HomeScreen(self))


@pytest.mark.asyncio
async def test_home_f6_cycles_all_four_panes() -> None:
    app = _HomePaneHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.15)
        screen = app.screen
        assert isinstance(screen, HomeScreen)

        visited_containers: list[str] = []
        pane_ids = (
            "home-rail",
            "home-canvas",
            "home-kanban-widget",
            "home-calendar-upcoming",
        )
        for _ in range(5):
            screen.action_focus_next_workbench_pane()
            await pilot.pause(0.05)
            focused = screen.focused
            assert focused is not None
            owner = next(
                (
                    pid
                    for pid in pane_ids
                    if focused.id == pid
                    or any(a.id == pid for a in getattr(focused, "ancestors", ()))
                ),
                None,
            )
            assert owner is not None, f"Unexpected F6 target: {focused!r}"
            visited_containers.append(owner)

        assert visited_containers == [
            "home-rail",
            "home-canvas",
            "home-kanban-widget",
            "home-calendar-upcoming",
            "home-rail",
        ]


# ---------------------------------------------------------------------------
# WF18-02: Kanban visible empty board, compact empty inspector, truthful footer
# ---------------------------------------------------------------------------


class _KanbanStyledHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self, snapshot: BoardSnapshot) -> None:
        super().__init__()
        self._snapshot = snapshot
        self.board_screen: KanbanBoardScreen | None = None

    def on_mount(self) -> None:
        screen = KanbanBoardScreen(self)

        async def _loader() -> BoardSnapshot:
            return self._snapshot

        screen.snapshot_loader = _loader
        self.board_screen = screen
        self.push_screen(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_kanban_empty_board_visible_compact_inspector_and_truthful_footer(
    size: tuple[int, int],
) -> None:
    empty_snap = BoardSnapshot(board_id=None, board_name="Kanban", statuses=(), columns={})
    app = _KanbanStyledHarness(empty_snap)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.2)
        screen = app.board_screen
        assert screen is not None

        loading = screen.query_one("#kanban-board-loading", Static)
        assert loading.region.width > 0, f"Empty Kanban hint collapsed: {loading.region}"
        assert loading.region.height > 0, f"Empty Kanban hint collapsed: {loading.region}"
        assert "No kanban board yet" in str(loading.render())

        inspector = screen.query_one("#kanban-card-inspector")
        assert inspector.has_class("kanban-inspector-compact")
        assert inspector.region.height == 3

        footer = screen._footer_status()
        assert footer is not None
        assert "n new" in footer.shortcut_text
        assert "b boards" in footer.shortcut_text
        assert "/ filter" in footer.shortcut_text
        assert "c columns" not in footer.shortcut_text
        assert "Enter detail" not in footer.shortcut_text

        # F6 cycles filter -> columns -> inspector -> filter
        screen.set_focus(screen.query_one("#kanban-board-columns"))
        await pilot.pause()
        screen.action_focus_next_workbench_pane()
        await pilot.pause()
        assert screen.focused is screen.query_one("#kanban-card-inspector")
        screen.action_focus_next_workbench_pane()
        await pilot.pause()
        assert screen.focused is screen.query_one("#kanban-filter-text")
        screen.action_focus_next_workbench_pane()
        await pilot.pause()
        assert screen.focused is screen.query_one("#kanban-board-columns")


@pytest.mark.asyncio
async def test_kanban_selected_card_expands_inspector_and_footer_shortcuts() -> None:
    card = CardView(id="1", list_id=10, title="Ship WF18", status="To Do")
    snap = BoardSnapshot(
        board_id=1,
        board_name="Personal",
        statuses=("To Do", "Done"),
        columns={"To Do": (card,), "Done": ()},
        list_ids={"To Do": 10, "Done": 11},
    )
    app = _KanbanStyledHarness(snap)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause(0.2)
        screen = app.board_screen
        assert screen is not None

        inspector = screen.query_one("#kanban-card-inspector")
        assert not inspector.has_class("kanban-inspector-compact")
        assert inspector.region.height == 10

        footer = screen._footer_status()
        assert footer is not None
        assert "n new" in footer.shortcut_text
        assert "c columns" in footer.shortcut_text
        assert "Enter detail" in footer.shortcut_text


# ---------------------------------------------------------------------------
# WF18-03: Writing empty 80x24 focus, footer, status strip, F6 cycling
# ---------------------------------------------------------------------------


class _WritingStyledHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self, scope: WritingScopeService) -> None:
        super().__init__()
        self.writing_scope_service = scope
        self.app_config: dict = {}
        self.writing_screen: WritingScreen | None = None

    def on_mount(self) -> None:
        screen = WritingScreen(self, writing_scope_service=self.writing_scope_service)
        self.writing_screen = screen
        self.push_screen(screen)


async def _wait_until(pilot, predicate, steps: int = 80) -> None:
    for _ in range(steps):
        if predicate():
            await pilot.pause()
            return
        await pilot.pause(0.05)
    raise AssertionError("Timed out waiting for condition")


@pytest.mark.asyncio
async def test_writing_empty_80x24_focuses_create_project_and_omits_dead_outline_keys(
    tmp_path: Path,
) -> None:
    local_svc = LocalWritingService(db_path=tmp_path / "writing.db")
    scope = WritingScopeService(local_service=local_svc, server_service=None)
    app = _WritingStyledHarness(scope)
    async with app.run_test(size=(80, 24)) as pilot:
        screen = app.writing_screen
        assert screen is not None
        await _wait_until(pilot, lambda: screen._initial_load_done)

        create_btn = screen.query_one("#writing-empty-create-project", Button)
        assert screen.focused is create_btn
        assert screen._focus_zone() == "empty"

        footer = screen._footer_status()
        assert footer is not None
        assert "Shift+Up/Dn" not in footer.shortcut_text
        assert "r Rename" not in footer.shortcut_text

        status = str(screen.query_one("#writing-status-strip", Static).render())
        assert "No project" in status
        assert "Saved | 0 w" not in status

        composer = screen.query_one("#writing-agent-composer", Input)
        assert composer.disabled is True
        assert "Ask about this scene" not in composer.placeholder


@pytest.mark.asyncio
async def test_writing_f6_cycles_visible_panes_in_workbench(tmp_path: Path) -> None:
    local_svc = LocalWritingService(db_path=tmp_path / "writing_f6.db")
    scope = WritingScopeService(local_service=local_svc, server_service=None)
    app = _WritingStyledHarness(scope)
    async with app.run_test(size=(120, 40)) as pilot:
        screen = app.writing_screen
        assert screen is not None
        await _wait_until(pilot, lambda: screen._initial_load_done)
        assert screen.has_class("-writing-workbench")

        # Empty workspace starts on #writing-empty-create-project -> agent -> create
        # (empty outline rail is gated until a project exists).
        assert screen.focused is screen.query_one("#writing-empty-create-project", Button)

        screen.action_focus_next_workbench_pane()
        await pilot.pause(0.05)
        agent = screen.query_one("#writing-agent-panel")
        assert screen.focused is agent or agent in getattr(screen.focused, "ancestors", ())

        screen.action_focus_next_workbench_pane()
        await pilot.pause(0.05)
        assert screen.focused is screen.query_one("#writing-empty-create-project", Button)


# ---------------------------------------------------------------------------
# WF18-04 & WF18-06: Calendar Month wrapping, auto-collapse, sticky modal footer
# ---------------------------------------------------------------------------


class _CalendarStyledHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self, scope: CalendarScopeService) -> None:
        super().__init__()
        self.calendar_scope_service = scope
        self.cal_screen: CalendarScreen | None = None

    def on_mount(self) -> None:
        screen = CalendarScreen(
            self,
            scope_service=self.calendar_scope_service,
            initial_date=date(2026, 12, 25),
        )
        self.cal_screen = screen
        self.push_screen(screen)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_calendar_month_view_collapses_inspector_and_no_date_wrap(
    tmp_path: Path, size: tuple[int, int]
) -> None:
    local = LocalCalendarService(db_path=tmp_path / f"cal_{size[0]}.db")
    try:
        await local.ensure_default_calendar(timezone="UTC")
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarStyledHarness(scope)
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.25)
            screen = app.cal_screen
            assert screen is not None

            if size[0] < 110:
                assert screen.filter_rail_open is False
                assert screen.inspector_open is False

            await pilot.press("4")  # Month view
            await pilot.pause(0.25)
            assert screen.view_mode == "month"
            assert screen.inspector_open is False

            # Every Month day cell must be wide enough for ">30" (content_width >= 4)
            cells = list(screen.query(".calendar-month-cell"))
            assert len(cells) >= 28
            for cell in cells:
                assert cell.content_region.width >= 4, (
                    f"Month cell too narrow ({cell.content_region}) at {size}"
                )

            # F6 moves focus without error
            before_focus = screen.focused
            screen.action_focus_next_workbench_pane()
            await pilot.pause(0.05)
            assert screen.focused is not None
            assert screen.focused is not before_focus
    finally:
        local.close()


class _ModalHostHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def compose(self) -> ComposeResult:
        yield Static("host")


@pytest.mark.asyncio
async def test_calendar_item_modal_pins_cancel_and_create_visible_at_80x24() -> None:
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    app = _ModalHostHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        modal = CalendarItemModal(calendars=[cal], default_calendar_id=1)
        app.push_screen(modal)
        await pilot.pause(0.2)

        cancel_btn = modal.query_one("#calendar-item-cancel", Button)
        save_btn = modal.query_one("#calendar-item-save", Button)
        fields = modal.query_one("#calendar-item-fields")

        assert fields not in cancel_btn.ancestors
        assert fields not in save_btn.ancestors
        assert cancel_btn.region.width > 0 and cancel_btn.region.height > 0
        assert save_btn.region.width > 0 and save_btn.region.height > 0
        assert cancel_btn.region.bottom <= 24
        assert save_btn.region.bottom <= 24


# ---------------------------------------------------------------------------
# WF18-05 & WF18-07: Logs delegation, no duplicate line 1, live errors, empty height
# ---------------------------------------------------------------------------


class _LogsScreenHarness(ConsolidatedCSSApp):
    CSS_PATH = [str(p) for p in APP_STYLESHEETS]

    def __init__(self) -> None:
        super().__init__()
        self._log_records: deque = deque(maxlen=10000)
        self._log_buffer: deque = deque(maxlen=10000)
        self._log_records_seq = 0
        self.logs_screen: LogsScreen | None = None
        self.notifications: list[str] = []

    def notify(self, message: str, *args, **kwargs) -> None:  # type: ignore[override]
        self.notifications.append(str(message))
        super().notify(message, *args, **kwargs)

    def on_mount(self) -> None:
        screen = LogsScreen(self)
        self.logs_screen = screen
        self.push_screen(screen)


@pytest.mark.asyncio
async def test_logs_no_duplicate_first_line_live_next_error_and_empty_height() -> None:
    app = _LogsScreenHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        screen = app.logs_screen
        assert screen is not None
        win = screen.logs_window
        assert isinstance(win, LogsWindow)

        # Empty state fills vertical height so status + action bar stay at bottom
        empty = win.query_one("#logs-empty-state")
        action_bar = win.query_one("#logs-action-bar")
        assert empty.display is True
        assert empty.region.height >= 20
        assert action_bar.region.bottom >= 30

        # Stream 4 live records starting from empty (3 INFO + 1 ERROR)
        win.append_record("INFO", "app.one", "2026-12-25 10:00:00 - app.one - INFO - first line")
        win.append_record("INFO", "app.two", "2026-12-25 10:00:01 - app.two - INFO - second line")
        win.append_record("WARNING", "app.three", "2026-12-25 10:00:02 - app.three - WARNING - third line")
        win.append_record("ERROR", "app.four", "2026-12-25 10:00:03 - app.four - ERROR - boom error")
        await pilot.pause(0.1)

        log_display = win.query_one("#app-log-display", RichLog)
        assert len(log_display.lines) == 4
        assert "Showing 4 of 4 lines" in str(win.query_one("#logs-status-line", Static).render())
        assert win._error_row_indices() == [3]

        # Pressing 'n' from landed state (nav bar focused) delegates to LogsWindow
        app.notifications.clear()
        screen.action_next_error()
        await pilot.pause(0.05)
        assert not any("No errors" in msg for msg in app.notifications)

        # F6 cycles filter -> log display -> copy visible button -> filter
        screen.action_focus_next_workbench_pane()
        await pilot.pause(0.05)
        assert screen.focused is win.query_one("#logs-filter-text", Input)
        screen.action_focus_next_workbench_pane()
        await pilot.pause(0.05)
        assert screen.focused is log_display
        screen.action_focus_next_workbench_pane()
        await pilot.pause(0.05)
        assert screen.focused is win.query_one("#copy-visible-logs-button", Button)


@pytest.mark.asyncio
async def test_calendar_inspector_auto_collapse_restores_across_140_120_100_140_and_manual_toggle_overrides(
    tmp_path: Path,
) -> None:
    """Widening back 140->120->100->140 restores an auto-collapsed Inspector; manual 'i' overrides auto-restore."""
    local = LocalCalendarService(db_path=tmp_path / "cal_resize.db")
    try:
        await local.ensure_default_calendar(timezone="UTC")
        scope = CalendarScopeService(
            local_service=local,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app = _CalendarStyledHarness(scope)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause(0.2)
            screen = app.cal_screen
            assert screen is not None

            await pilot.press("4")  # Month view (grid mode)
            await pilot.pause(0.2)
            assert screen.view_mode == "month"
            assert screen.inspector_open is True

            await pilot.resize_terminal(120, 40)
            await pilot.pause(0.1)
            assert screen.inspector_open is False

            await pilot.resize_terminal(100, 40)
            await pilot.pause(0.1)
            assert screen.inspector_open is False
            assert screen.filter_rail_open is False

            await pilot.resize_terminal(140, 40)
            await pilot.pause(0.1)
            assert screen.inspector_open is True

            # Explicit manual 'i' toggle closes Inspector and prevents auto-restore on resize.
            await pilot.press("i")
            await pilot.pause(0.1)
            assert screen.inspector_open is False
            await pilot.resize_terminal(120, 40)
            await pilot.pause(0.1)
            await pilot.resize_terminal(140, 40)
            await pilot.pause(0.1)
            assert screen.inspector_open is False
    finally:
        local.close()


@pytest.mark.asyncio
async def test_logs_multiline_max_lines_eviction_error_y_offset_and_visible_total_across_maxlen_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-line records stay aligned with RichLog(max_lines) for _error_row_indices and _visible_total tracks maxlen/pause."""
    from tldw_chatbook.UI import Logs_Window as logs_window_mod

    monkeypatch.setattr(logs_window_mod, "MAX_RENDERED_LINES", 6)
    app = _LogsScreenHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause(0.15)
        screen = app.logs_screen
        assert screen is not None
        win = screen.logs_window
        assert isinstance(win, LogsWindow)
        log_display = win.query_one("#app-log-display", RichLog)

        # 3 lines + 2 lines + 2-line ERROR = 7 lines -> trims 1 line from head; ERROR starts at y=4.
        win.append_record("INFO", "a", "r0-a\nr0-b\nr0-c")
        win.append_record("INFO", "b", "r1-a\nr1-b")
        win.append_record("ERROR", "c", "err2-a\nerr2-b")
        await pilot.pause(0.05)

        assert len(log_display.lines) == 6
        assert win._error_row_indices() == [4]
        assert "err2-a" in log_display.lines[4].text

        # Append 3 more lines -> trims 3 lines from head (all 2 remaining of r0 + 1 of r1); ERROR shifts to y=1.
        win.append_record("INFO", "d", "r3-a\nr3-b\nr3-c")
        await pilot.pause(0.05)

        assert len(log_display.lines) == 6
        assert win._error_row_indices() == [1]
        assert "err2-a" in log_display.lines[1].text

        # _visible_total eviction across maxlen and pause/resume.
        win._level_chip = "info"
        win._records = deque(maxlen=4)
        win._level_counts.clear()
        win._render_view()
        for i in range(4):
            win.append_record("INFO", "m", f"info-{i}")
        assert win._visible_total == 4
        # Appending an INFO at maxlen keeps _visible_total at 4.
        win.append_record("INFO", "m", "info-4")
        assert win._visible_total == 4
        # Appending a DEBUG (filtered out by default 'info' chip) evicts an INFO -> drops to 3.
        win.append_record("DEBUG", "m", "dbg-5")
        assert win._visible_total == 3

        # Pause, overflow maxlen, then resume -> _visible_total matches buffer exactly.
        win._set_paused(True)
        win.append_record("INFO", "m", "paused-6")
        win.append_record("INFO", "m", "paused-7")
        assert win._pending_while_paused == 2
        win._set_paused(False)
        await pilot.pause(0.05)
        assert win._pending_while_paused == 0
        assert win._visible_total == len(win._visible_records()) == 3


@pytest.mark.asyncio
async def test_writing_resize_collapsing_focused_outline_or_agent_returns_focus(
    tmp_path: Path,
) -> None:
    """Resizing narrow while Outline or Agent holds focus moves focus off the hidden pane."""
    local_svc = LocalWritingService(db_path=tmp_path / "writing_resize.db")
    proj = local_svc.create_project(title="Novel")
    ms = local_svc.create_manuscript(proj["id"], title="Book 1")
    ch = local_svc.create_chapter(proj["id"], title="Ch 1", manuscript_id=ms["id"])
    local_svc.create_scene(ch["id"], title="Scene 1", content_markdown="Hello world.")
    scope = WritingScopeService(local_service=local_svc, server_service=None)
    app = _WritingStyledHarness(scope)
    async with app.run_test(size=(130, 36)) as pilot:
        screen = app.writing_screen
        assert screen is not None
        await _wait_until(pilot, lambda: screen._initial_load_done)

        # Focus Agent panel, then shrink narrow so Agent collapses -> focus leaves Agent.
        agent = screen.query_one("#writing-agent-panel")
        agent.focus()
        await pilot.pause(0.05)
        assert screen.focused is agent or agent in getattr(screen.focused, "ancestors", ())

        await pilot.resize_terminal(80, 24)
        await pilot.pause(0.1)
        assert screen.focused is not agent
        assert agent not in getattr(screen.focused, "ancestors", ())

        # Re-widen, focus Outline rail, then shrink narrow -> focus leaves Outline.
        await pilot.resize_terminal(130, 36)
        await pilot.pause(0.1)
        outline = screen.query_one("#writing-outline-rail")
        outline.focus()
        await pilot.pause(0.05)
        assert screen.focused is outline or outline in getattr(screen.focused, "ancestors", ())

        await pilot.resize_terminal(80, 24)
        await pilot.pause(0.1)
        assert screen.focused is not outline
        assert outline not in getattr(screen.focused, "ancestors", ())
