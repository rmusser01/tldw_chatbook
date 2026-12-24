"""Tests for the DB-free Calendar peek contract and Home upcoming loader (TASK-47972)."""

from __future__ import annotations

import ast
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from Tests.private_profile import private_profile_test
from tldw_chatbook.Calendar_Interop import (
    CalendarBackend,
    CalendarScopeService,
    LocalCalendarDB,
    LocalCalendarService,
)
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarPermissionDenied,
    CalendarRouteDisabledError,
)
from tldw_chatbook.Scheduling.models import ReminderTask, ScheduleKind
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarViewItemResponse,
    CalendarViewResponse,
)
from tldw_chatbook.tldw_api.exceptions import AuthenticationError


class _StubSchedulingService:
    """Minimal async scheduling stub for testing Calendar projection peeks."""

    def __init__(self, tasks: list[Any] | None = None) -> None:
        self._tasks = list(tasks or [])

    async def list_tasks(
        self,
        *,
        owner_id: str | None = None,
        include_projections: bool = True,
    ) -> list[Any]:
        return list(self._tasks)


@private_profile_test
@pytest.mark.asyncio
async def test_fresh_profile_returns_empty_without_creating_db_or_scope(request) -> None:
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Home.calendar_upcoming import (
        EMPTY_CALENDAR_UPCOMING_MESSAGE,
        load_home_calendar_upcoming,
    )
    from tldw_chatbook.config import get_user_data_dir

    app = _build_test_app()
    expected_db_path = get_user_data_dir() / "tldw_chatbook_calendar.db"
    assert not expected_db_path.exists()
    assert app.get_calendar_active_source() == "local"
    assert app.has_local_calendar_db() is False
    assert app.get_existing_calendar_scope_service() is None

    state = await load_home_calendar_upcoming(app)

    assert state.status == "empty"
    assert state.source_mode == "local"
    assert state.rows == ()
    assert state.total_count == 0
    assert state.message == EMPTY_CALENDAR_UPCOMING_MESSAGE
    assert not expected_db_path.exists()
    assert app._calendar_scope_service is None
    assert app.get_existing_calendar_scope_service() is None


@private_profile_test
@pytest.mark.asyncio
async def test_fresh_profile_with_scheduled_task_surfaces_projection_without_creating_db(
    request,
) -> None:
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.Home.calendar_upcoming import load_home_calendar_upcoming
    from tldw_chatbook.config import get_user_data_dir

    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    due_in_2h = now + timedelta(hours=2)
    stub_sched = _StubSchedulingService(
        tasks=[
            ReminderTask(
                id="rem-upcoming-1",
                title="Standup reminder",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=due_in_2h,
                next_run_at=due_in_2h,
            )
        ]
    )

    app = _build_test_app()
    app.scheduling_service = stub_sched
    expected_db_path = get_user_data_dir() / "tldw_chatbook_calendar.db"
    assert not expected_db_path.exists()
    assert app._calendar_scope_service is None

    state = await load_home_calendar_upcoming(app, now=now)

    assert not expected_db_path.exists()
    assert app._local_calendar_service is not None
    assert app._local_calendar_service._db is None
    assert state.status == "ready"
    assert state.source_mode == "local"
    assert state.total_count == 1
    assert len(state.rows) == 1
    row = state.rows[0]
    assert row.row_id == "cal-row-0"
    assert row.item_id == "projection:scheduled_task:rem-upcoming-1"
    assert row.calendar_item_id is None
    assert row.source_owner == "linked_projection"
    assert row.badge_label == "Schedule"
    assert row.title == "Standup reminder"
    assert row.when_label == "Today 12:00"
    assert row.anchor_date_iso == "2026-12-21"


@pytest.mark.asyncio
async def test_local_service_peek_agenda_never_creates_absent_db(tmp_path: Path) -> None:
    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    db_path = tmp_path / "absent_calendar.db"
    sched = _StubSchedulingService(
        tasks=[
            ReminderTask(
                id="rem-peek-1",
                title="Direct peek reminder",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=now + timedelta(hours=1),
                next_run_at=now + timedelta(hours=1),
            )
        ]
    )
    local_svc = LocalCalendarService(
        db_path=db_path,
        scheduling_service_provider=lambda: sched,
    )
    resp = await local_svc.peek_agenda(
        now.isoformat(),
        (now + timedelta(days=7)).isoformat(),
        include_scheduled_tasks=True,
    )
    assert not db_path.exists()
    assert local_svc._db is None
    assert len(resp.items) == 1
    assert resp.items[0].id == "projection:scheduled_task:rem-peek-1"
    assert resp.items[0].source_owner == "linked_projection"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_memory_db", [False, True], ids=["file-backed", "in-memory"])
async def test_populated_local_db_sorts_caps_and_counts_truthfully(
    tmp_path: Path, use_memory_db: bool
) -> None:
    from tldw_chatbook.Home.calendar_upcoming import load_home_calendar_upcoming

    now = datetime(2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc)
    db_target: str | Path = ":memory:" if use_memory_db else (tmp_path / "cal.db")

    sched = _StubSchedulingService(
        tasks=[
            ReminderTask(
                id="sched-1",
                title="Backup check",
                schedule_kind=ScheduleKind.ONE_TIME,
                run_at=datetime(2026, 12, 21, 15, 0, 0, tzinfo=timezone.utc),
                next_run_at=datetime(2026, 12, 21, 15, 0, 0, tzinfo=timezone.utc),
            )
        ]
    )
    local_svc = LocalCalendarService(
        db_path=db_target,
        scheduling_service_provider=lambda: sched,
    )
    try:
        cal = local_svc.db.create_calendar(name="Work", timezone="UTC")
        # 1. Event today at 10:00 (with control chars & newline to verify sanitization)
        ev1 = local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Design\nReview\t[v2]\x00",
            start_at="2026-12-21T10:00:00Z",
            end_at="2026-12-21T11:00:00Z",
        )
        # 2. Dated todo today at 12:00
        todo1 = local_svc.db.create_item(
            calendar_id=cal.id,
            kind="todo",
            title="Submit expenses",
            due_at="2026-12-21T12:00:00Z",
        )
        # 3. External/provider event today at 13:00
        ext1 = local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Vendor sync",
            start_at="2026-12-21T13:00:00Z",
            end_at="2026-12-21T13:30:00Z",
            source_owner="provider",
            provider_owned=True,
        )
        # 4. Recurring daily standup (Dec 21 14:00, Dec 22 14:00, Dec 23 14:00, Dec 24 14:00)
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Daily standup",
            start_at="2026-12-21T14:00:00Z",
            end_at="2026-12-21T14:15:00Z",
            recurrence={"rrule": "FREQ=DAILY;COUNT=4", "timezone": "UTC"},
        )
        # Total items in 7-day window:
        # 10:00 Design Review (Event)
        # 12:00 Submit expenses (Todo)
        # 13:00 Vendor sync (External)
        # 14:00 Daily standup #0 (Event)
        # 15:00 Backup check (Schedule)
        # Dec 22 14:00 Daily standup #1
        # Dec 23 14:00 Daily standup #2
        # Dec 24 14:00 Daily standup #3
        # -> 8 total items, capped to 5 rows

        scope = CalendarScopeService(
            local_service=local_svc,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app_stub = SimpleNamespace(
            get_calendar_active_source=lambda: "local",
            get_existing_calendar_scope_service=lambda: scope,
            has_local_calendar_db=lambda: True,
            calendar_scope_service=scope,
            scheduling_service=sched,
        )

        state = await load_home_calendar_upcoming(app_stub, now=now, limit=5, days=7)

        assert state.status == "ready"
        assert state.source_mode == "local"
        assert state.total_count == 8
        assert len(state.rows) == 5

        assert [r.title for r in state.rows] == [
            "Design Review [v2]",
            "Submit expenses",
            "Vendor sync",
            "Daily standup",
            "Backup check",
        ]
        assert [r.badge_label for r in state.rows] == [
            "Event",
            "Todo",
            "External",
            "Event",
            "Schedule",
        ]
        assert [r.row_id for r in state.rows] == [f"cal-row-{i}" for i in range(5)]
        assert state.rows[0].calendar_item_id == ev1.id
        assert state.rows[1].calendar_item_id == todo1.id
        assert state.rows[2].calendar_item_id == ext1.id
        assert state.rows[4].calendar_item_id is None
        assert state.rows[4].source_owner == "linked_projection"
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_western_timezone_all_day_and_in_progress_boundaries(tmp_path: Path) -> None:
    from tldw_chatbook.Home.calendar_upcoming import load_home_calendar_upcoming

    # 2026-12-21 18:00:00-08:00 == 2026-12-22 02:00:00Z (after UTC midnight!)
    pst = timezone(timedelta(hours=-8))
    now_pst = datetime(2026, 12, 21, 18, 0, 0, tzinfo=pst)

    local_svc = LocalCalendarService(
        db_path=tmp_path / "pst.db",
        scheduling_service_provider=lambda: _StubSchedulingService([]),
    )
    try:
        cal = local_svc.db.create_calendar(name="Personal", timezone="America/Los_Angeles")
        # Yesterday all-day -> must be excluded
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Yesterday holiday",
            start_at="2026-12-20",
            all_day=True,
        )
        # Today all-day -> must stay included as "Today (All day)"
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Solstice day",
            start_at="2026-12-21",
            all_day=True,
        )
        # Already-ended meeting today (16:00-17:00 PST) -> must be excluded
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Finished meeting",
            start_at="2026-12-21T16:00:00-08:00",
            end_at="2026-12-21T17:00:00-08:00",
        )
        # In-progress meeting (17:30-18:30 PST) -> must stay included
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="In-progress sync",
            start_at="2026-12-21T17:30:00-08:00",
            end_at="2026-12-21T18:30:00-08:00",
        )
        # Tomorrow morning meeting (09:30 PST) -> "Tomorrow 09:30"
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Tomorrow standup",
            start_at="2026-12-22T09:30:00-08:00",
            end_at="2026-12-22T10:00:00-08:00",
        )
        # Later in the 7-day window (Wed Dec 23 11:00 PST) -> "Wed Dec 23 11:00"
        local_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Midweek demo",
            start_at="2026-12-23T11:00:00-08:00",
            end_at="2026-12-23T11:30:00-08:00",
        )

        scope = CalendarScopeService(
            local_service=local_svc,
            server_service=None,
            active_source_provider=lambda: "local",
        )
        app_stub = SimpleNamespace(
            get_calendar_active_source=lambda: "local",
            get_existing_calendar_scope_service=lambda: scope,
            has_local_calendar_db=lambda: True,
            calendar_scope_service=scope,
            scheduling_service=None,
        )

        state = await load_home_calendar_upcoming(app_stub, now=now_pst, limit=5, days=7)

        assert state.status == "ready"
        assert state.total_count == 4
        titles = [r.title for r in state.rows]
        assert "Yesterday holiday" not in titles
        assert "Finished meeting" not in titles
        assert titles == [
            "Solstice day",
            "In-progress sync",
            "Tomorrow standup",
            "Midweek demo",
        ]
        assert state.rows[0].when_label == "Today (All day)"
        assert state.rows[0].anchor_date_iso == "2026-12-21"
        assert state.rows[1].when_label == "Today 17:30"
        assert state.rows[1].anchor_date_iso == "2026-12-21"
        assert state.rows[2].when_label == "Tomorrow 09:30"
        assert state.rows[2].anchor_date_iso == "2026-12-22"
        assert state.rows[3].when_label == "Wed Dec 23 11:00"
        assert state.rows[3].anchor_date_iso == "2026-12-23"
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_western_timezone_utc_all_day_timestamp_and_civil_midnight_query_window() -> None:
    from tldw_chatbook.Home.calendar_upcoming import load_home_calendar_upcoming

    pst = timezone(timedelta(hours=-8))
    now_pst = datetime(2026, 12, 21, 18, 0, 0, tzinfo=pst)
    captured_windows: list[tuple[str, str]] = []

    class _CapturingScope:
        async def peek_agenda(
            self,
            start_at: str,
            end_at: str,
            *,
            include_scheduled_tasks: bool = True,
            mode: str | None = None,
        ) -> Any:
            captured_windows.append((start_at, end_at))
            return SimpleNamespace(
                start_at=start_at,
                end_at=end_at,
                items=[
                    CalendarViewItemResponse(
                        id="calendar_item:utc-all-day",
                        title="UTC midnight all-day",
                        kind="event",
                        source_owner="tldw",
                        start_at="2026-12-21T00:00:00Z",
                        end_at=None,
                        calendar_id=1,
                        calendar_item_id=101,
                        all_day=True,
                        status="confirmed",
                    ),
                    SimpleNamespace(
                        id="calendar_item:weird-id",
                        title="Malformed ID item",
                        kind="event",
                        source_owner="tldw",
                        start_at="2026-12-21T19:00:00-08:00",
                        end_at=None,
                        due_at=None,
                        calendar_item_id="not-an-int",
                        all_day=False,
                    ),
                    SimpleNamespace(
                        id="calendar_item:bool-id",
                        title="Bool ID item",
                        kind="event",
                        source_owner="tldw",
                        start_at="2026-12-21T19:30:00-08:00",
                        end_at=None,
                        due_at=None,
                        calendar_item_id=True,
                        all_day=False,
                    ),
                ],
                partial=False,
                warnings=[],
            )

    scope = _CapturingScope()
    app_stub = SimpleNamespace(
        get_calendar_active_source=lambda: "server",
        get_existing_calendar_scope_service=lambda: scope,
        has_local_calendar_db=lambda: False,
        calendar_scope_service=scope,
    )

    state = await load_home_calendar_upcoming(app_stub, now=now_pst, limit=5, days=7)

    assert len(captured_windows) == 1
    assert captured_windows[0][0] == "2026-12-21T00:00:00+00:00"
    assert state.status == "ready"
    assert state.total_count == 3
    assert state.rows[0].title == "UTC midnight all-day"
    assert state.rows[0].when_label == "Today (All day)"
    assert state.rows[0].anchor_date_iso == "2026-12-21"
    assert state.rows[0].calendar_item_id == 101
    assert state.rows[1].calendar_item_id is None
    assert state.rows[2].calendar_item_id is None


@pytest.mark.asyncio
async def test_peek_agenda_runs_file_backed_off_loop_and_memory_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_chatbook.Calendar_Interop.view_service import CalendarViewService

    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    main_tid = threading.get_ident()
    observed_tids: list[int] = []
    closed_tids: list[int] = []
    original_agenda = CalendarViewService.agenda
    original_close = LocalCalendarDB.close

    async def _recording_agenda(self, *args, **kwargs):
        observed_tids.append(threading.get_ident())
        return await original_agenda(self, *args, **kwargs)

    def _recording_close(self) -> None:
        closed_tids.append(threading.get_ident())
        original_close(self)

    monkeypatch.setattr(CalendarViewService, "agenda", _recording_agenda)
    monkeypatch.setattr(LocalCalendarDB, "close", _recording_close)

    # 1. File-backed DB runs expansion on a worker thread, closes worker handle, and keeps main thread usable.
    file_svc = LocalCalendarService(
        db_path=tmp_path / "threaded.db",
        scheduling_service_provider=lambda: _StubSchedulingService([]),
    )
    try:
        cal = file_svc.db.create_calendar(name="Work", timezone="UTC")
        file_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Threaded item",
            start_at="2026-12-21T12:00:00Z",
        )
        observed_tids.clear()
        closed_tids.clear()
        resp = await file_svc.peek_agenda(
            now.isoformat(),
            (now + timedelta(days=7)).isoformat(),
            include_scheduled_tasks=False,
        )
        assert len(resp.items) == 1
        assert len(observed_tids) == 1
        assert observed_tids[0] != main_tid
        assert closed_tids == [observed_tids[0]]
        # Main thread DB handle must remain intact after worker-thread cleanup.
        assert len(file_svc.db.list_calendars()) == 1
    finally:
        file_svc.close()

    # 2. In-memory DB runs expansion inline on the owning thread without closing the in-memory DB.
    mem_svc = LocalCalendarService(
        db_path=":memory:",
        scheduling_service_provider=lambda: _StubSchedulingService([]),
    )
    try:
        cal = mem_svc.db.create_calendar(name="Mem", timezone="UTC")
        mem_svc.db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Memory item",
            start_at="2026-12-21T12:00:00Z",
        )
        observed_tids.clear()
        closed_tids.clear()
        resp = await mem_svc.peek_agenda(
            now.isoformat(),
            (now + timedelta(days=7)).isoformat(),
            include_scheduled_tasks=False,
        )
        assert len(resp.items) == 1
        assert len(observed_tids) == 1
        assert observed_tids[0] == main_tid
        assert closed_tids == []
    finally:
        mem_svc.close()


@pytest.mark.asyncio
async def test_server_mode_populated_and_redacted_error_mapping() -> None:
    from tldw_chatbook.Home.calendar_upcoming import load_home_calendar_upcoming

    now = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)

    class _FakeServerService:
        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome

        async def get_agenda(
            self,
            start_at: Any,
            end_at: Any,
            calendar_ids: Any = None,
            include_scheduled_tasks: bool = True,
        ) -> CalendarViewResponse:
            if isinstance(self._outcome, Exception):
                raise self._outcome
            return self._outcome

    populated_resp = CalendarViewResponse(
        start_at="2026-12-21T00:00:00Z",
        end_at="2026-12-28T10:00:00Z",
        items=[
            CalendarViewItemResponse(
                id="calendar_item:42",
                title="Server planning",
                kind="event",
                source_owner="tldw",
                start_at="2026-12-21T14:00:00Z",
                end_at="2026-12-21T15:00:00Z",
                calendar_id=1,
                calendar_item_id=42,
                all_day=False,
                status="confirmed",
            )
        ],
        partial=False,
        warnings=[],
    )
    scope = CalendarScopeService(
        local_service=None,
        server_service=_FakeServerService(populated_resp),
        active_source_provider=lambda: "server",
    )
    app_stub = SimpleNamespace(
        get_calendar_active_source=lambda: "server",
        get_existing_calendar_scope_service=lambda: scope,
        has_local_calendar_db=lambda: False,
        calendar_scope_service=scope,
    )

    ready = await load_home_calendar_upcoming(app_stub, now=now)
    assert ready.status == "ready"
    assert ready.source_mode == "server"
    assert ready.total_count == 1
    assert ready.rows[0].title == "Server planning"
    assert ready.rows[0].calendar_item_id == 42
    assert ready.rows[0].when_label == "Today 14:00"

    error_cases = [
        (
            CalendarRouteDisabledError("https://secret-token@host/api/v1/calendar"),
            "Calendar is not enabled on the server.",
        ),
        (
            AuthenticationError("https://secret-token@host/login"),
            "Sign in or check Calendar server permissions.",
        ),
        (
            CalendarPermissionDenied("https://secret-token@host/403"),
            "Sign in or check Calendar server permissions.",
        ),
        (
            PolicyDeniedError(
                action_id="calendar.views.list.server",
                reason_code="authority_denied",
                user_message="https://secret-token@host/policy",
                effective_source="server",
                authority_owner="server",
            ),
            "Calendar access is blocked by runtime policy.",
        ),
        (
            RuntimeError("https://secret-token@host/boom"),
            "Calendar unavailable on server.",
        ),
    ]

    for exc, expected_msg in error_cases:
        err_scope = CalendarScopeService(
            local_service=None,
            server_service=_FakeServerService(exc),
            active_source_provider=lambda: "server",
        )
        err_scope._server_probe_cache = ()
        err_app = SimpleNamespace(
            get_calendar_active_source=lambda: "server",
            get_existing_calendar_scope_service=lambda: err_scope,
            has_local_calendar_db=lambda: False,
            calendar_scope_service=err_scope,
        )
        state = await load_home_calendar_upcoming(err_app, now=now)
        assert state.status == "unavailable"
        assert state.source_mode == "server"
        assert state.rows == ()
        assert state.total_count == 0
        assert state.message == expected_msg
        assert "secret-token" not in state.message
        assert "https://" not in state.message
        # Server failure clears positive server probe cache, matching invoke()
        assert err_scope._server_probe_cache is None


@pytest.mark.asyncio
async def test_minimal_stub_returns_empty_without_raising() -> None:
    from tldw_chatbook.Home.calendar_upcoming import (
        EMPTY_CALENDAR_UPCOMING_MESSAGE,
        load_home_calendar_upcoming,
    )

    state = await load_home_calendar_upcoming(SimpleNamespace())
    assert state.status == "empty"
    assert state.source_mode == "local"
    assert state.rows == ()
    assert state.total_count == 0
    assert state.message == EMPTY_CALENDAR_UPCOMING_MESSAGE

    none_state = await load_home_calendar_upcoming(None)
    assert none_state.status == "empty"
    assert none_state.source_mode == "local"


def test_calendar_upcoming_ast_guards() -> None:
    module_path = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "Home"
        / "calendar_upcoming.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    app_receivers = {"app", "app_instance", "tldw_app", "_app", "_app_instance"}

    def _receiver_name(expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name):
            return expr.id
        if isinstance(expr, ast.Attribute):
            return expr.attr
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = _receiver_name(node.func)
            assert callee != "set_interval", (
                f"set_interval is forbidden in {module_path.name}"
            )
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "hasattr", "setattr", "delattr"}
                and node.args
            ):
                recv = _receiver_name(node.args[0])
                assert recv not in app_receivers, (
                    f"{node.func.id} on app-like receiver {recv!r} is forbidden "
                    f"(line {node.lineno})"
                )

    # Top-level module imports must stay Textual-free and Calendar_Interop-free
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("textual")
                assert "Calendar_Interop" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("textual")
            assert "Calendar_Interop" not in node.module
