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
