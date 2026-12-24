"""Tests for Task 6 Calendar lazy app wiring, shell destination, CSS split, and Schedules deep-link."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from textual.widgets import DataTable

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from Tests.UI.schedules_test_helpers import MockSchedulingServiceMixin
from Tests.private_profile import private_profile_test
from tldw_chatbook.Scheduling.models import ReminderTask, ScheduleKind


@private_profile_test
def test_calendar_constants_and_shell_destination_lockstep(request) -> None:
    from tldw_chatbook.Constants import (
        SCHEDULES_NAV_CONTEXT_TASK_ID,
        TAB_CALENDAR,
        TAB_DISPLAY_LABELS,
    )
    from tldw_chatbook.UI.Navigation.screen_registry import (
        _SCREEN_OWNED_ROUTE_CSS,
        _SCREEN_ROUTES,
    )
    from tldw_chatbook.UI.Navigation.shell_destinations import (
        SHELL_DESTINATION_ORDER,
        SHELL_DESTINATION_SHORTCUTS,
        get_shell_destination,
    )
    from tldw_chatbook.app import TabNavigationProvider, TldwCli

    assert TAB_CALENDAR == "calendar"
    assert SCHEDULES_NAV_CONTEXT_TASK_ID == "task_id"
    assert TAB_DISPLAY_LABELS[TAB_CALENDAR] == "Calendar"

    ids = [d.destination_id for d in SHELL_DESTINATION_ORDER]
    assert ids[-1] == "calendar"
    assert ids.index("calendar") == ids.index("writing") + 1
    assert set(ids) == set(SHELL_DESTINATION_SHORTCUTS)
    assert SHELL_DESTINATION_SHORTCUTS["calendar"] == "f11"

    dest = get_shell_destination("calendar")
    assert dest.label == "Calendar"
    assert dest.primary_route == "calendar"
    assert dest.navigation_priority == 78

    route = _SCREEN_ROUTES.get(TAB_CALENDAR)
    assert route is not None
    assert route.module_path == "tldw_chatbook.UI.Calendar.calendar_screen"
    assert route.class_name == "CalendarScreen"
    assert route.reusable is False
    assert _SCREEN_OWNED_ROUTE_CSS[TAB_CALENDAR] == ("screen_feature_calendar.tcss",)

    assert "Calendar" in TabNavigationProvider.TAB_HELP_TEXT[TAB_CALENDAR]
    assert TAB_CALENDAR in TabNavigationProvider.NAVIGATION_TABS

    assert any(
        b.key == "f11" and b.action == "shell_destination('calendar')"
        for b in TldwCli.BINDINGS
    )


@private_profile_test
def test_lazy_calendar_services_build_on_first_access_without_eager_db(request) -> None:
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Calendar_Interop import (
        CalendarBackend,
        CalendarScopeService,
        LocalCalendarService,
        ServerCalendarService,
    )
    from tldw_chatbook.config import get_user_data_dir

    app = _build_test_app()
    expected_db_path = get_user_data_dir() / "tldw_chatbook_calendar.db"

    assert app._calendar_scope_service is None
    assert app._local_calendar_service is None
    assert app._server_calendar_service is None
    assert not expected_db_path.exists()

    scope = app.calendar_scope_service
    assert isinstance(scope, CalendarScopeService)
    assert isinstance(app.local_calendar_service, LocalCalendarService)
    assert isinstance(app.server_calendar_service, ServerCalendarService)
    assert scope.local_service is app.local_calendar_service
    assert scope.server_service is app.server_calendar_service
    assert app.local_calendar_service.db_path == expected_db_path
    assert (
        app.local_calendar_service.scheduling_service_provider()
        is app.scheduling_service
    )
    assert not expected_db_path.exists()

    # Active source provider reads runtime_policy.state.active_source safely.
    from tldw_chatbook.runtime_policy.types import RuntimeSourceState

    assert scope._normalize_mode(None) == CalendarBackend.LOCAL
    _state, rev = app.runtime_policy.snapshot()
    assert app.runtime_policy.commit_state(
        RuntimeSourceState(active_source="server", active_server_id="srv-1"),
        expected_revision=rev,
    )
    assert scope._normalize_mode(None) == CalendarBackend.SERVER
    _state, rev = app.runtime_policy.snapshot()
    assert app.runtime_policy.commit_state(
        RuntimeSourceState(active_source="local", active_server_id=None),
        expected_revision=rev,
    )
    assert scope._normalize_mode(None) == CalendarBackend.LOCAL


@private_profile_test
def test_active_source_provider_supports_runtime_source_state_double(request) -> None:
    import threading

    from tldw_chatbook.Calendar_Interop import CalendarBackend
    from tldw_chatbook.app_service_wiring import ServiceWiringMixin

    class _FakeHost(ServiceWiringMixin):
        def __init__(self) -> None:
            self.app_config = {}
            self.service_policy_enforcer = None
            self.scheduling_service = None
            self.runtime_source_state = SimpleNamespace(active_source="server")
            self._server_calendar_service = None
            self._local_calendar_service = None
            self._calendar_scope_service = None
            self._calendar_services_lock = threading.Lock()

    host = _FakeHost()
    scope = host.calendar_scope_service
    assert scope._normalize_mode(None) == CalendarBackend.SERVER
    host.runtime_source_state.active_source = "local"
    assert scope._normalize_mode(None) == CalendarBackend.LOCAL


class _DeepLinkSchedulingService(MockSchedulingServiceMixin):
    async def list_tasks(self, owner_id=None, include_projections=True):
        now = datetime.now(timezone.utc)
        return [
            ReminderTask(
                id="rem-alpha",
                title="Alpha reminder",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=now + timedelta(hours=1),
                next_run_at=now + timedelta(hours=1),
            ),
            ReminderTask(
                id="rem-beta",
                title="Beta reminder",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=now + timedelta(hours=2),
                next_run_at=now + timedelta(hours=2),
            ),
        ]


class _SchedulesDeepLinkApp(ConsolidatedCSSApp):
    def __init__(self) -> None:
        super().__init__()
        self.scheduling_service = _DeepLinkSchedulingService()


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_schedules_workbench_apply_navigation_context_focuses_task_id() -> None:
    from tldw_chatbook.Constants import SCHEDULES_NAV_CONTEXT_TASK_ID
    from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import (
        SchedulesWorkbench,
    )

    app = _SchedulesDeepLinkApp()
    async with app.run_test(size=(160, 48)) as pilot:
        workbench = SchedulesWorkbench(app_instance=pilot.app)
        workbench.apply_navigation_context({SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-beta"})
        assert workbench._pending_focus_task_id == "rem-beta"

        await pilot.app.push_screen(workbench)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        table = workbench.query_one("#scheduling-task-table", DataTable)
        assert workbench._selected_row_id == "reminder:rem-beta"
        assert workbench._selected_task_id == "rem-beta"
        assert table.cursor_row == 1
        assert workbench._pending_focus_task_id is None

        # Applying navigation context while already mounted re-selects immediately.
        workbench.apply_navigation_context({SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-alpha"})
        await pilot.pause()
        assert workbench._selected_row_id == "reminder:rem-alpha"
        assert workbench._selected_task_id == "rem-alpha"
        assert table.cursor_row == 0
        assert workbench._pending_focus_task_id is None


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_schedules_workbench_deep_link_clears_active_filter_and_chip() -> None:
    from textual.widgets import Input

    from tldw_chatbook.Constants import SCHEDULES_NAV_CONTEXT_TASK_ID
    from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import (
        SchedulesWorkbench,
    )

    app = _SchedulesDeepLinkApp()
    async with app.run_test(size=(160, 48)) as pilot:
        workbench = SchedulesWorkbench(app_instance=pilot.app)
        await pilot.app.push_screen(workbench)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Apply an active search filter + paused chip that hides rem-beta
        workbench._filter_text = "Alpha"
        workbench._chip = "paused"
        workbench._render_table()
        await pilot.pause()
        assert workbench._visible_rows == []

        # Deep-linking to rem-beta resets filter & chip and focuses rem-beta
        workbench.apply_navigation_context({SCHEDULES_NAV_CONTEXT_TASK_ID: "rem-beta"})
        await pilot.pause()

        table = workbench.query_one("#scheduling-task-table", DataTable)
        search_input = workbench.query_one("#scheduling-queue-filter", Input)
        assert workbench._filter_text == ""
        assert search_input.value == ""
        assert workbench._chip == "all"
        assert workbench._selected_row_id == "reminder:rem-beta"
        assert workbench._selected_task_id == "rem-beta"
        assert table.cursor_row == 1
        assert workbench._pending_focus_task_id is None


def test_calendar_selected_css_lives_only_in_calendar_feature_sheet() -> None:
    from pathlib import Path

    css_dir = Path(__file__).resolve().parents[2] / "tldw_chatbook" / "css"
    boot_css = (css_dir / "tldw_cli_modular.tcss").read_text(encoding="utf-8")
    cal_css = (css_dir / "screen_feature_calendar.tcss").read_text(encoding="utf-8")

    assert ".calendar-selected" in cal_css
    assert ".calendar-selected" not in boot_css
    assert ".calendar-week-column.selected" not in boot_css
    assert ".calendar-agenda-item.selected" not in boot_css
    assert ".calendar-week-card.selected" not in boot_css


def _make_nav_test_snapshot(
    screen,
    items,
):
    from datetime import timedelta

    from tldw_chatbook.UI.Calendar.calendar_models import CalendarSnapshot
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarResponse

    week_start = screen._week_start()
    return CalendarSnapshot(
        source_mode=screen._effective_source_mode(),
        view_mode=screen._view_mode,
        window_start=week_start,
        window_end=week_start + timedelta(days=13),
        timezone="UTC",
        calendars=[
            CalendarResponse(
                id=1,
                tenant_id="local",
                owner_user_id=1,
                name="Default",
                timezone="UTC",
                color=None,
                visibility="private",
                created_at="2026-12-01T00:00:00+00:00",
                updated_at="2026-12-01T00:00:00+00:00",
            ),
            CalendarResponse(
                id=2,
                tenant_id="local",
                owner_user_id=1,
                name="Work",
                timezone="UTC",
                color=None,
                visibility="private",
                created_at="2026-12-01T00:00:00+00:00",
                updated_at="2026-12-01T00:00:00+00:00",
            ),
        ],
        items=items,
    )


@pytest.mark.bootstrap_profile
def test_calendar_navigation_context_pre_mount_after_restore_state() -> None:
    from datetime import date

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
        CALENDAR_NAV_CONTEXT_SOURCE_MODE,
        CALENDAR_NAV_CONTEXT_VIEW_MODE,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen

    screen = CalendarScreen(initial_date=date(2026, 12, 1))
    screen.restore_state(
        {
            "view_mode": "week",
            "anchor_date": "2026-12-01",
            "selected_item_id": "stale-item",
        }
    )
    screen._filter_state = CalendarFilterState(
        calendar_ids=frozenset({99}),
        show_local=False,
        show_provider=False,
        show_scheduled=False,
        show_events=False,
        show_todos=True,
        query="unrelated",
    )

    refresh_calls: list[bool] = []
    screen.refresh_calendar = lambda: refresh_calls.append(True)  # type: ignore[method-assign]

    screen.apply_navigation_context(
        {
            CALENDAR_NAV_CONTEXT_ITEM_ID: "calendar_item:7",
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 7,
            CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-12-23",
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: "local",
        }
    )

    assert screen._view_mode == "agenda"
    assert screen._anchor_date == date(2026, 12, 23)
    assert screen._filter_state == CalendarFilterState()
    assert screen._filter_state.query == ""
    assert screen._filter_state.calendar_ids is None
    assert screen._filter_state.show_scheduled is True
    assert screen._filter_state.show_events is True
    assert screen._filter_state.show_todos is True
    assert screen._reselect_item_id == "calendar_item:7"
    assert screen._reselect_calendar_item_id == 7
    assert screen._source_mode_override is None
    assert refresh_calls == []

    # Unconfigured server ignores explicit "server" source_mode override while applying view_mode.
    screen.apply_navigation_context(
        {
            CALENDAR_NAV_CONTEXT_VIEW_MODE: "week",
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: "server",
        }
    )
    assert screen._view_mode == "week"
    assert screen._source_mode_override is None
    assert refresh_calls == []

    # When server is configured, explicit "server" override differs from active "local" mode.
    screen._injected_scope_service = SimpleNamespace(
        local_service=object(),
        server_service=SimpleNamespace(client=object()),
        active_source_provider=lambda: "local",
    )
    screen.apply_navigation_context(
        {
            CALENDAR_NAV_CONTEXT_VIEW_MODE: "week",
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: "server",
        }
    )
    assert screen._view_mode == "week"
    assert screen._source_mode_override == "server"
    assert refresh_calls == []

    # Matching active "local" clears override back to None.
    screen.apply_navigation_context({CALENDAR_NAV_CONTEXT_SOURCE_MODE: "local"})
    assert screen._source_mode_override is None
    assert refresh_calls == []


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_calendar_navigation_context_mounted_focuses_scheduled_task_projection() -> None:
    from datetime import date

    from textual.widgets import Input

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarFilterRail
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse

    items = [
        CalendarViewItemResponse(
            id="calendar_item:1",
            title="Morning Standup",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-22T09:00:00+00:00",
            end_at="2026-12-22T09:30:00+00:00",
            calendar_id=1,
            calendar_item_id=1,
        ),
        CalendarViewItemResponse(
            id="projection:scheduled_task:42",
            title="Weekly Briefing Digest",
            kind="event",
            source_owner="linked_projection",
            start_at="2026-12-23T15:00:00+00:00",
            calendar_id=None,
            calendar_item_id=None,
        ),
    ]

    app = ConsolidatedCSSApp()
    async with app.run_test(size=(160, 48)) as pilot:
        screen: CalendarScreen

        async def _load_snapshot():
            return _make_nav_test_snapshot(screen, items)

        screen = CalendarScreen(
            app_instance=pilot.app,
            snapshot_loader=_load_snapshot,
            initial_date=date(2026, 12, 8),
        )
        await pilot.app.push_screen(screen)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Hide scheduled projections and apply an unrelated query + calendar restriction.
        restrictive = CalendarFilterState(
            calendar_ids=frozenset({1}),
            show_scheduled=False,
            query="unrelated-query",
        )
        screen._filter_state = restrictive
        screen.query_one("#calendar-filter-rail", CalendarFilterRail).update_state(
            screen._calendars, restrictive
        )
        screen._apply_snapshot(_make_nav_test_snapshot(screen, items))
        await pilot.pause()
        assert screen._visible_items == []
        assert screen.query_one("#calendar-filter-query", Input).value == "unrelated-query"

        screen.apply_navigation_context(
            {
                CALENDAR_NAV_CONTEXT_ITEM_ID: "projection:scheduled_task:42",
                CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: None,
                CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-12-23",
            }
        )
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._view_mode == "agenda"
        assert screen._anchor_date == date(2026, 12, 23)
        assert screen._filter_state == CalendarFilterState()
        assert screen._filter_state.show_scheduled is True
        assert screen.query_one("#calendar-filter-query", Input).value == ""
        assert screen._selected_item_id == "projection:scheduled_task:42"
        selected = screen._selected_item()
        assert selected is not None
        assert selected.id == "projection:scheduled_task:42"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_calendar_navigation_context_mounted_focuses_regular_event_clearing_filters() -> None:
    from datetime import date

    from textual.widgets import Input

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarFilterRail
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse

    items = [
        CalendarViewItemResponse(
            id="calendar_item:3",
            title="Submit Expense Report",
            kind="todo",
            source_owner="tldw",
            due_at="2026-12-22T10:00:00+00:00",
            calendar_id=1,
            calendar_item_id=3,
        ),
        CalendarViewItemResponse(
            id="calendar_item:7",
            title="Design Review",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-22T14:00:00+00:00",
            end_at="2026-12-22T15:00:00+00:00",
            calendar_id=2,
            calendar_item_id=7,
        ),
    ]

    app = ConsolidatedCSSApp()
    async with app.run_test(size=(160, 48)) as pilot:
        screen: CalendarScreen

        async def _load_snapshot():
            return _make_nav_test_snapshot(screen, items)

        screen = CalendarScreen(
            app_instance=pilot.app,
            snapshot_loader=_load_snapshot,
            initial_date=date(2026, 12, 8),
        )
        await pilot.app.push_screen(screen)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Restrict to todos-only, calendar 1 only, and unrelated search query.
        restrictive = CalendarFilterState(
            calendar_ids=frozenset({1}),
            show_events=False,
            show_todos=True,
            query="unrelated",
        )
        screen._filter_state = restrictive
        screen.query_one("#calendar-filter-rail", CalendarFilterRail).update_state(
            screen._calendars, restrictive
        )
        screen._apply_snapshot(_make_nav_test_snapshot(screen, items))
        await pilot.pause()
        assert screen._visible_items == []

        screen.apply_navigation_context(
            {
                CALENDAR_NAV_CONTEXT_ITEM_ID: "calendar_item:7",
                CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 7,
                CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-12-22",
            }
        )
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._view_mode == "agenda"
        assert screen._anchor_date == date(2026, 12, 22)
        assert screen._filter_state == CalendarFilterState()
        assert screen.query_one("#calendar-filter-query", Input).value == ""
        assert screen._selected_item_id == "calendar_item:7"
        selected = screen._selected_item()
        assert selected is not None
        assert selected.calendar_item_id == 7


@pytest.mark.bootstrap_profile
def test_calendar_navigation_context_ignores_malformed_values_safely() -> None:
    from datetime import date

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
        CALENDAR_NAV_CONTEXT_SOURCE_MODE,
        CALENDAR_NAV_CONTEXT_VIEW_MODE,
    )
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen

    initial_filters = CalendarFilterState(query="keep-me", show_events=False)
    screen = CalendarScreen(initial_date=date(2026, 12, 10))
    screen._view_mode = "week"
    screen._filter_state = initial_filters
    screen._source_mode_override = None

    malformed_payloads = [
        {
            CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "not-a-date",
            CALENDAR_NAV_CONTEXT_VIEW_MODE: "invalid-mode",
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: "cloud",
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: True,
            CALENDAR_NAV_CONTEXT_ITEM_ID: "   ",
        },
        {
            CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-13-45",
            CALENDAR_NAV_CONTEXT_VIEW_MODE: "sync",
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: 123,
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: False,
            CALENDAR_NAV_CONTEXT_ITEM_ID: "",
        },
        {
            CALENDAR_NAV_CONTEXT_ANCHOR_DATE: 20261223,
            CALENDAR_NAV_CONTEXT_VIEW_MODE: None,
            CALENDAR_NAV_CONTEXT_SOURCE_MODE: "",
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: "7",
            CALENDAR_NAV_CONTEXT_ITEM_ID: 42,
        },
        {
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 0,
        },
        {
            CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: -5,
        },
    ]

    for payload in malformed_payloads:
        screen.apply_navigation_context(payload)
        assert screen._anchor_date == date(2026, 12, 10)
        assert screen._view_mode == "week"
        assert screen._source_mode_override is None
        assert screen._reselect_item_id is None
        assert screen._reselect_calendar_item_id is None
        assert screen._filter_state == initial_filters

    # Non-mapping payload is safely ignored.
    screen.apply_navigation_context(None)  # type: ignore[arg-type]
    assert screen._anchor_date == date(2026, 12, 10)
    assert screen._view_mode == "week"


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_calendar_navigation_context_mounted_focuses_exact_recurring_occurrence() -> None:
    from datetime import date

    from tldw_chatbook.Constants import (
        CALENDAR_NAV_CONTEXT_ANCHOR_DATE,
        CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID,
        CALENDAR_NAV_CONTEXT_ITEM_ID,
    )
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.tldw_api.calendar_schemas import CalendarViewItemResponse

    occ0_id = "calendar_item:10:occurrence:0:2026-12-22T09:00:00+00:00"
    occ1_id = "calendar_item:10:occurrence:1:2026-12-23T09:00:00+00:00"
    occ2_id = "calendar_item:10:occurrence:2:2026-12-24T09:00:00+00:00"
    items = [
        CalendarViewItemResponse(
            id=occ0_id,
            title="Daily Standup",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-22T09:00:00+00:00",
            end_at="2026-12-22T09:30:00+00:00",
            calendar_id=1,
            calendar_item_id=10,
        ),
        CalendarViewItemResponse(
            id=occ1_id,
            title="Daily Standup",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-23T09:00:00+00:00",
            end_at="2026-12-23T09:30:00+00:00",
            calendar_id=1,
            calendar_item_id=10,
        ),
        CalendarViewItemResponse(
            id=occ2_id,
            title="Daily Standup",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-24T09:00:00+00:00",
            end_at="2026-12-24T09:30:00+00:00",
            calendar_id=1,
            calendar_item_id=10,
        ),
    ]

    app = ConsolidatedCSSApp()
    async with app.run_test(size=(160, 48)) as pilot:
        screen: CalendarScreen

        async def _load_snapshot():
            return _make_nav_test_snapshot(screen, items)

        screen = CalendarScreen(
            app_instance=pilot.app,
            snapshot_loader=_load_snapshot,
            initial_date=date(2026, 12, 22),
        )
        await pilot.app.push_screen(screen)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._selected_item_id == occ0_id

        screen.apply_navigation_context(
            {
                CALENDAR_NAV_CONTEXT_ITEM_ID: occ2_id,
                CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 10,
                CALENDAR_NAV_CONTEXT_ANCHOR_DATE: "2026-12-24",
            }
        )
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._selected_item_id == occ2_id
        selected = screen._selected_item()
        assert selected is not None
        assert selected.id == occ2_id
        assert selected.calendar_item_id == 10

        # When item_id is absent from visible items, fall back to calendar_item_id.
        screen.apply_navigation_context(
            {
                CALENDAR_NAV_CONTEXT_ITEM_ID: "calendar_item:10:occurrence:99:missing",
                CALENDAR_NAV_CONTEXT_CALENDAR_ITEM_ID: 10,
            }
        )
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert screen._selected_item_id == occ0_id


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_calendar_navigation_context_mounted_source_switch_clears_stale_state() -> None:
    from datetime import date

    from textual.widgets import Input

    from tldw_chatbook.Constants import CALENDAR_NAV_CONTEXT_SOURCE_MODE
    from tldw_chatbook.UI.Calendar.calendar_models import CalendarFilterState
    from tldw_chatbook.UI.Calendar.calendar_screen import CalendarScreen
    from tldw_chatbook.UI.Calendar.calendar_widgets import CalendarFilterRail
    from tldw_chatbook.tldw_api.calendar_schemas import (
        CalendarAnnotationResponse,
        CalendarViewItemResponse,
    )

    local_items = [
        CalendarViewItemResponse(
            id="calendar_item:1",
            title="Local Standup",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-22T09:00:00+00:00",
            end_at="2026-12-22T09:30:00+00:00",
            calendar_id=1,
            calendar_item_id=1,
        ),
    ]
    server_items = [
        CalendarViewItemResponse(
            id="calendar_item:55",
            title="Server Planning",
            kind="event",
            source_owner="tldw",
            start_at="2026-12-22T11:00:00+00:00",
            end_at="2026-12-22T12:00:00+00:00",
            calendar_id=2,
            calendar_item_id=55,
        ),
    ]

    scope_stub = SimpleNamespace(
        local_service=object(),
        server_service=SimpleNamespace(client=object()),
        active_source_provider=lambda: "local",
    )

    observed_pre_refresh_state: list[dict[str, object]] = []
    app = ConsolidatedCSSApp()
    async with app.run_test(size=(160, 48)) as pilot:
        screen: CalendarScreen

        async def _load_snapshot():
            mode = screen._effective_source_mode()
            observed_pre_refresh_state.append(
                {
                    "mode": mode,
                    "selected_item_id": screen._selected_item_id,
                    "selected_annotations": list(screen._selected_annotations),
                    "calendars": list(screen._calendars),
                    "visible_items": list(screen._visible_items),
                    "last_error": screen._last_error,
                    "filter_state": screen._filter_state,
                }
            )
            return _make_nav_test_snapshot(
                screen, server_items if mode == "server" else local_items
            )

        screen = CalendarScreen(
            app_instance=pilot.app,
            scope_service=scope_stub,
            snapshot_loader=_load_snapshot,
            initial_date=date(2026, 12, 22),
        )
        await pilot.app.push_screen(screen)
        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        # Populate stale local state, annotations, error, and active filter before switching source.
        stale_filter = CalendarFilterState(
            calendar_ids=frozenset({1}),
            show_todos=False,
            query="stale-local",
        )
        screen._filter_state = stale_filter
        screen.query_one("#calendar-filter-rail", CalendarFilterRail).update_state(
            screen._calendars, stale_filter
        )
        screen._selected_annotations = [
            CalendarAnnotationResponse(
                id=1,
                calendar_item_id=1,
                author_user_id=1,
                body="Local private note",
                created_at="2026-12-22T09:00:00+00:00",
                updated_at="2026-12-22T09:00:00+00:00",
            )
        ]
        screen._last_error = "stale local error"
        assert screen._calendars
        assert screen._visible_items
        assert screen.query_one("#calendar-filter-query", Input).value == "stale-local"

        observed_pre_refresh_state.clear()
        screen.apply_navigation_context({CALENDAR_NAV_CONTEXT_SOURCE_MODE: "server"})

        # Synchronously cleared before the server refresh worker runs.
        assert screen._effective_source_mode() == "server"
        assert screen._source_mode_override == "server"
        assert screen._selected_item_id is None
        assert screen._selected_annotations == []
        assert screen._calendars == []
        assert screen._visible_items == []
        assert screen._last_error is None
        assert screen._filter_state == CalendarFilterState()
        assert screen.query_one("#calendar-filter-query", Input).value == ""

        await pilot.pause()
        await pilot.app.workers.wait_for_complete()
        await pilot.pause()

        assert len(observed_pre_refresh_state) == 1
        pre = observed_pre_refresh_state[0]
        assert pre["mode"] == "server"
        assert pre["selected_item_id"] is None
        assert pre["selected_annotations"] == []
        assert pre["calendars"] == []
        assert pre["visible_items"] == []
        assert pre["last_error"] is None
        assert pre["filter_state"] == CalendarFilterState()
        assert screen._selected_item_id == "calendar_item:55"
