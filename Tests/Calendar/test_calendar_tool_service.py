"""Tests for CalendarToolService, config gate, schemas, and error translation."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Calendar_Interop import (
    CalendarBackend,
    CalendarScopeService,
    LocalCalendarDB,
    LocalCalendarService,
)
from tldw_chatbook.Calendar_Interop.constants import CALENDAR_SOURCE_OWNER_PROVIDER
from tldw_chatbook.Calendar_Interop.errors import (
    CalendarError,
    CalendarItemNotFound,
    CalendarNotFound,
    CalendarPermissionDenied,
    CalendarReadOnlyError,
    CalendarRouteDisabledError,
    CalendarValidationError,
)
from tldw_chatbook.runtime_policy.types import PolicyDeniedError
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationListResponse,
    CalendarLinkListResponse,
    CalendarReminderCreateRequest,
)
from tldw_chatbook.tldw_api.exceptions import AuthenticationError

from tldw_chatbook.Calendar_Interop.calendar_tool_service import (
    CALENDAR_READ_TOOL_NAMES,
    CALENDAR_TOOL_DESCRIPTIONS,
    CALENDAR_TOOL_NAMES,
    CALENDAR_TOOL_SCHEMAS,
    CALENDAR_WRITE_TOOL_NAMES,
    MAX_AGENT_AGENDA_WINDOW_DAYS,
    MAX_CALENDAR_TOOL_RESULT_BYTES,
    CalendarToolExecutionResult,
    CalendarToolService,
    get_calendar_tools_enabled,
)


def _make_local_scope(
    *, scheduling_service: Any | None = None
) -> tuple[LocalCalendarDB, LocalCalendarService, CalendarScopeService]:
    db = LocalCalendarDB(":memory:")
    local_svc = LocalCalendarService(
        db=db,
        scheduling_service_provider=(lambda: scheduling_service),
    )
    scope = CalendarScopeService(local_service=local_svc)
    return db, local_svc, scope


class _FakeSchedulingService:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], str]] = []

    async def list_tasks(self, **_kwargs: Any) -> list[Any]:
        return []

    async def create_reminder(
        self, payload: dict[str, Any], *, owner_id: str
    ) -> SimpleNamespace:
        self.calls.append((dict(payload), owner_id))
        return SimpleNamespace(
            id="rem-42",
            title=payload["title"],
            body=payload.get("body"),
            enabled=payload.get("enabled", True),
            next_run_at=payload.get("run_at") or "2026-12-21T09:00:00Z",
            last_run_at=None,
            timezone=payload.get("timezone"),
            status="scheduled",
        )


def test_constants_and_schemas_match_contract() -> None:
    expected_read = frozenset(
        {
            "calendar_list_calendars",
            "calendar_get_agenda",
            "calendar_get_week",
            "calendar_get_item",
        }
    )
    expected_write = frozenset(
        {
            "calendar_create_item",
            "calendar_update_item",
            "calendar_annotate_item",
            "calendar_update_tags",
            "calendar_create_reminder",
        }
    )
    assert len(CALENDAR_TOOL_NAMES) == 9
    assert len(set(CALENDAR_TOOL_NAMES)) == 9
    assert CALENDAR_READ_TOOL_NAMES == expected_read
    assert CALENDAR_WRITE_TOOL_NAMES == expected_write
    assert CALENDAR_READ_TOOL_NAMES.isdisjoint(CALENDAR_WRITE_TOOL_NAMES)
    assert set(CALENDAR_TOOL_NAMES) == (CALENDAR_READ_TOOL_NAMES | CALENDAR_WRITE_TOOL_NAMES)
    assert MAX_CALENDAR_TOOL_RESULT_BYTES == 64 * 1024
    assert MAX_AGENT_AGENDA_WINDOW_DAYS == 90

    assert set(CALENDAR_TOOL_SCHEMAS) == set(CALENDAR_TOOL_NAMES)
    assert set(CALENDAR_TOOL_DESCRIPTIONS) == set(CALENDAR_TOOL_NAMES)
    for name in CALENDAR_TOOL_NAMES:
        schema = CALENDAR_TOOL_SCHEMAS[name]
        assert schema.get("type") == "object"
        assert schema.get("additionalProperties") is False
        assert CALENDAR_TOOL_DESCRIPTIONS[name].strip()


def test_import_does_not_load_db_httpx_or_config() -> None:
    code = (
        "import sys; "
        "import tldw_chatbook.Calendar_Interop.calendar_tool_service; "
        "bad = [m for m in ("
        "'tldw_chatbook.Calendar_Interop.local_calendar_db', "
        "'httpx', "
        "'tldw_chatbook.config'"
        ") if m in sys.modules]; "
        "assert not bad, f'unexpected eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_get_calendar_tools_enabled_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_chatbook import config as cfg

    monkeypatch.delenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", raising=False)
    seen_calls: list[tuple[str, str, Any]] = []

    def _fake_get_cli_setting(section: str, key: str, default: Any = None) -> Any:
        seen_calls.append((section, key, default))
        return default

    monkeypatch.setattr(cfg, "get_cli_setting", _fake_get_cli_setting)
    assert get_calendar_tools_enabled() is True
    assert get_calendar_tools_enabled(default=False) is False
    assert seen_calls == [
        ("tools", "calendar_tools_enabled", True),
        ("tools", "calendar_tools_enabled", False),
    ]

    monkeypatch.setattr(cfg, "get_cli_setting", lambda *_a, **_kw: False)
    assert get_calendar_tools_enabled() is False

    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "true")
    assert get_calendar_tools_enabled() is True

    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "0")
    assert get_calendar_tools_enabled() is False

    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "   ")
    assert get_calendar_tools_enabled() is False

    # Invalid env typo falls back to explicit config value (False), not default (True)
    monkeypatch.setenv("TLDW_TOOLS_CALENDAR_TOOLS_ENABLED", "not-a-bool")
    assert get_calendar_tools_enabled() is False


@pytest.mark.asyncio
async def test_list_calendars_filters_limits_and_truncates() -> None:
    db, local_svc, scope = _make_local_scope()
    try:
        db.create_calendar(name="Work", timezone="UTC")
        db.create_calendar(
            name="Old",
            timezone="UTC",
            archived_at="2026-12-01T00:00:00.000Z",
        )

        svc = CalendarToolService()
        res = await svc.execute("calendar_list_calendars", {}, scope_service=scope)
        assert isinstance(res, CalendarToolExecutionResult)
        assert res.ok is True and res.error_json is None and res.payload_json is not None
        payload = json.loads(res.payload_json)
        assert payload["source"] == "local"
        assert payload["total"] == 1
        assert payload["truncated"] is False
        assert [c["name"] for c in payload["calendars"]] == ["Work"]

        res_arch = await svc.execute(
            "calendar_list_calendars",
            {"include_archived": True, "limit": 1},
            scope_service=scope,
        )
        assert res_arch.ok is True and res_arch.payload_json is not None
        payload_arch = json.loads(res_arch.payload_json)
        assert payload_arch["total"] == 2
        assert payload_arch["truncated"] is True
        assert len(payload_arch["calendars"]) == 1

        # Trigger 64 KiB cap with large descriptions across many calendars
        for idx in range(30):
            db.create_calendar(
                name=f"Big-{idx}",
                description="x" * 4000,
                timezone="UTC",
            )
        res_big = await svc.execute(
            "calendar_list_calendars",
            {"include_archived": True, "limit": 100},
            scope_service=scope,
        )
        assert res_big.ok is True and res_big.payload_json is not None
        assert len(res_big.payload_json.encode("utf-8")) <= MAX_CALENDAR_TOOL_RESULT_BYTES
        payload_big = json.loads(res_big.payload_json)
        assert payload_big["truncated"] is True
        assert payload_big["total"] == 32
        assert len(payload_big["calendars"]) < 32
        assert len(payload_big["calendars"]) > 0
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_get_agenda_windows_validation_and_truncation() -> None:
    db, local_svc, scope = _make_local_scope()
    try:
        cal_a = db.create_calendar(name="A", timezone="UTC")
        cal_b = db.create_calendar(name="B", timezone="UTC")
        now_day = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        db.create_item(
            calendar_id=cal_a.id,
            kind="event",
            title="Today Standup",
            start_at=(now_day + timedelta(hours=10)).isoformat(),
            end_at=(now_day + timedelta(hours=11)).isoformat(),
            timezone="UTC",
        )
        db.create_item(
            calendar_id=cal_b.id,
            kind="event",
            title="Other Calendar Event",
            start_at=(now_day + timedelta(days=2, hours=9)).isoformat(),
            end_at=(now_day + timedelta(days=2, hours=10)).isoformat(),
            timezone="UTC",
        )
        db.create_item(
            calendar_id=cal_a.id,
            kind="event",
            title="Outside Default Window",
            start_at=(now_day + timedelta(days=10, hours=9)).isoformat(),
            end_at=(now_day + timedelta(days=10, hours=10)).isoformat(),
            timezone="UTC",
        )

        svc = CalendarToolService()
        res_default = await svc.execute("calendar_get_agenda", {}, scope_service=scope)
        assert res_default.ok is True and res_default.payload_json is not None
        p_def = json.loads(res_default.payload_json)
        assert p_def["source"] == "local"
        assert p_def["truncated"] is False
        assert {it["title"] for it in p_def["items"]} == {
            "Today Standup",
            "Other Calendar Event",
        }

        res_custom = await svc.execute(
            "calendar_get_agenda",
            {
                "start_at": now_day.isoformat(),
                "end_at": (now_day + timedelta(days=15)).isoformat(),
                "calendar_id": cal_a.id,
            },
            scope_service=scope,
        )
        assert res_custom.ok is True and res_custom.payload_json is not None
        p_custom = json.loads(res_custom.payload_json)
        assert {it["title"] for it in p_custom["items"]} == {
            "Today Standup",
            "Outside Default Window",
        }

        # >90 day window rejected
        res_too_wide = await svc.execute(
            "calendar_get_agenda",
            {
                "start_at": now_day.isoformat(),
                "end_at": (now_day + timedelta(days=91)).isoformat(),
            },
            scope_service=scope,
        )
        assert res_too_wide.ok is False and res_too_wide.error_json is not None
        assert json.loads(res_too_wide.error_json)["code"] == "validation_error"

        # Exceed 64 KiB JSON cap
        for idx in range(25):
            db.create_item(
                calendar_id=cal_a.id,
                kind="event",
                title=f"Verbose-{idx}",
                description="d" * 4000,
                start_at=(now_day + timedelta(hours=12, minutes=idx)).isoformat(),
                end_at=(now_day + timedelta(hours=13, minutes=idx)).isoformat(),
                timezone="UTC",
            )
        res_big = await svc.execute(
            "calendar_get_agenda",
            {"calendar_id": cal_a.id, "limit": 100},
            scope_service=scope,
        )
        assert res_big.ok is True and res_big.payload_json is not None
        assert len(res_big.payload_json.encode("utf-8")) <= MAX_CALENDAR_TOOL_RESULT_BYTES
        p_big = json.loads(res_big.payload_json)
        assert p_big["truncated"] is True
        assert p_big["total"] == 26
        assert 0 < len(p_big["items"]) < 26
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_get_week_default_and_custom_start_date() -> None:
    db, local_svc, scope = _make_local_scope()
    try:
        cal = db.create_calendar(name="Main", timezone="UTC")
        db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Monday Kickoff",
            start_at="2026-12-14T09:00:00Z",
            end_at="2026-12-14T10:00:00Z",
            timezone="UTC",
        )
        db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Next Week",
            start_at="2026-12-22T09:00:00Z",
            end_at="2026-12-22T10:00:00Z",
            timezone="UTC",
        )

        svc = CalendarToolService()
        res = await svc.execute(
            "calendar_get_week",
            {"start_date": "2026-12-14", "timezone": "America/New_York"},
            scope_service=scope,
        )
        assert res.ok is True and res.payload_json is not None
        payload = json.loads(res.payload_json)
        assert payload["source"] == "local"
        assert [it["title"] for it in payload["items"]] == ["Monday Kickoff"]

        # Default start_date succeeds and starts on a Monday
        res_default = await svc.execute("calendar_get_week", {}, scope_service=scope)
        assert res_default.ok is True and res_default.payload_json is not None
        p_def = json.loads(res_default.payload_json)
        assert datetime.fromisoformat(p_def["start_at"]).weekday() == 0

        # Invalid start_date rejected without echoing input
        bad_date = "not-a-date-SECRET"
        res_bad = await svc.execute(
            "calendar_get_week",
            {"start_date": bad_date},
            scope_service=scope,
        )
        assert res_bad.ok is False and res_bad.error_json is not None
        assert json.loads(res_bad.error_json)["code"] == "validation_error"
        assert bad_date not in res_bad.error_json
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_get_item_local_and_server_modes() -> None:
    db, local_svc, scope = _make_local_scope()
    try:
        cal = db.create_calendar(name="Main", timezone="UTC")
        item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Design Review",
            start_at="2026-12-21T14:00:00Z",
            end_at="2026-12-21T15:00:00Z",
            timezone="UTC",
        )
        db.create_annotation(item.id, author_user_id=1, body="Bring notes", tags=["prep"])
        db.create_link(item.id, target_type="note", target_id="note-7", label="Agenda Doc")

        svc = CalendarToolService()
        res_local = await svc.execute(
            "calendar_get_item", {"item_id": item.id}, scope_service=scope, mode="local"
        )
        assert res_local.ok is True and res_local.payload_json is not None
        p_local = json.loads(res_local.payload_json)
        assert p_local["source"] == "local"
        assert p_local["item"]["id"] == item.id
        assert p_local["item"]["title"] == "Design Review"
        assert len(p_local["annotations"]) == 1
        assert p_local["annotations"][0]["body"] == "Bring notes"
        assert len(p_local["links"]) == 1
        assert p_local["links"][0]["target_id"] == "note-7"

        # Single item exceeding 64 KiB falls back to compact bounded JSON
        huge_item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Huge Item",
            description="z" * (MAX_CALENDAR_TOOL_RESULT_BYTES + 2048),
            start_at="2026-12-21T16:00:00Z",
            end_at="2026-12-21T17:00:00Z",
            timezone="UTC",
        )
        res_huge = await svc.execute(
            "calendar_get_item",
            {"item_id": huge_item.id},
            scope_service=scope,
            mode="local",
        )
        assert res_huge.ok is True and res_huge.payload_json is not None
        assert len(res_huge.payload_json.encode("utf-8")) <= MAX_CALENDAR_TOOL_RESULT_BYTES
        p_huge = json.loads(res_huge.payload_json)
        assert p_huge["truncated"] is True
        assert p_huge["item_id"] == huge_item.id

        # Server mode must NOT call scope.get_item
        class _ServerScopeStub:
            def __init__(self) -> None:
                self.called_get_item = False

            async def get_item(self, *_args: Any, **_kwargs: Any) -> Any:
                self.called_get_item = True
                raise AssertionError("scope.get_item must not be called in server mode")

            async def list_annotations(self, item_id: int, *, mode: str) -> Any:
                assert item_id == 99 and mode == "server"
                return CalendarAnnotationListResponse(items=[], total=0)

            async def list_links(self, item_id: int, *, mode: str) -> Any:
                assert item_id == 99 and mode == "server"
                return CalendarLinkListResponse(items=[], total=0)

        server_scope = _ServerScopeStub()
        res_server = await svc.execute(
            "calendar_get_item",
            {"item_id": 99},
            scope_service=server_scope,
            mode=CalendarBackend.SERVER,
        )
        assert server_scope.called_get_item is False
        assert res_server.ok is True and res_server.payload_json is not None
        p_server = json.loads(res_server.payload_json)
        assert p_server["source"] == "server"
        assert p_server["item_id"] == 99
        assert p_server["item"] is None
        assert p_server["annotations"] == []
        assert p_server["links"] == []
        assert "calendar_get_agenda" in p_server["note"]
        assert "calendar_get_week" in p_server["note"]
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_create_update_item_and_provider_read_only() -> None:
    db, local_svc, scope = _make_local_scope()
    try:
        svc = CalendarToolService()
        # Omit calendar_id -> auto-ensures default calendar
        res_create = await svc.execute(
            "calendar_create_item",
            {
                "title": "Sprint Planning",
                "start_at": "2026-12-21T10:00:00Z",
                "end_at": "2026-12-21T11:00:00Z",
                "local_tags": ["team"],
                "rrule": "FREQ=WEEKLY;COUNT=3",
            },
            scope_service=scope,
        )
        assert res_create.ok is True and res_create.payload_json is not None
        created = json.loads(res_create.payload_json)["item"]
        assert created["title"] == "Sprint Planning"
        assert created["kind"] == "event"
        assert created["status"] == "confirmed"
        assert created["recurrence"]["rrule"] == "FREQ=WEEKLY;COUNT=3"
        item_id = created["id"]

        # Sparse update preserves untouched fields
        res_upd = await svc.execute(
            "calendar_update_item",
            {"item_id": item_id, "location": "Room 4B"},
            scope_service=scope,
        )
        assert res_upd.ok is True and res_upd.payload_json is not None
        updated = json.loads(res_upd.payload_json)["item"]
        assert updated["title"] == "Sprint Planning"
        assert updated["location"] == "Room 4B"

        # Empty update rejected
        res_empty = await svc.execute(
            "calendar_update_item",
            {"item_id": item_id},
            scope_service=scope,
        )
        assert res_empty.ok is False and res_empty.error_json is not None
        assert json.loads(res_empty.error_json)["code"] == "validation_error"

        # Provider-owned item -> item_read_only on update
        provider_item = db.create_item(
            calendar_id=created["calendar_id"],
            kind="event",
            title="External Synced Event",
            start_at="2026-12-22T10:00:00Z",
            end_at="2026-12-22T11:00:00Z",
            source_owner=CALENDAR_SOURCE_OWNER_PROVIDER,
            provider_owned=True,
        )
        res_ro = await svc.execute(
            "calendar_update_item",
            {"item_id": provider_item.id, "title": "Attempted Edit"},
            scope_service=scope,
        )
        assert res_ro.ok is False and res_ro.error_json is not None
        assert json.loads(res_ro.error_json)["code"] == "item_read_only"

        # Annotate & update tags succeed on BOTH tldw and provider items
        for target_id in (item_id, provider_item.id):
            res_ann = await svc.execute(
                "calendar_annotate_item",
                {"item_id": target_id, "body": "Follow up tomorrow", "tags": ["note"]},
                scope_service=scope,
            )
            assert res_ann.ok is True and res_ann.payload_json is not None
            assert json.loads(res_ann.payload_json)["annotation"]["body"] == "Follow up tomorrow"

            res_tags = await svc.execute(
                "calendar_update_tags",
                {"item_id": target_id, "tags": ["priority", "q4"]},
                scope_service=scope,
            )
            assert res_tags.ok is True and res_tags.payload_json is not None
            item_tags = json.loads(res_tags.payload_json)["item"]["local_tags"]
            assert set(item_tags) == {"priority", "q4"}
    finally:
        local_svc.close()


@pytest.mark.asyncio
async def test_create_reminder_delegates_exact_request_model() -> None:
    sched = _FakeSchedulingService()
    db, local_svc, scope = _make_local_scope(scheduling_service=sched)
    try:
        cal = db.create_calendar(name="Main", timezone="UTC")
        item = db.create_item(
            calendar_id=cal.id,
            kind="event",
            title="Release Cut",
            start_at="2026-12-21T16:00:00Z",
            timezone="UTC",
        )

        captured: list[tuple[CalendarReminderCreateRequest, str]] = []
        orig_create_reminder = scope.create_reminder

        async def _spy(req: CalendarReminderCreateRequest, *, mode: str = "local") -> Any:
            captured.append((req, mode))
            return await orig_create_reminder(req, mode=mode)

        scope_proxy = SimpleNamespace(create_reminder=_spy)
        svc = CalendarToolService()
        res = await svc.execute(
            "calendar_create_reminder",
            {
                "item_id": item.id,
                "title": "Cut branch",
                "schedule_kind": "one_time",
                "run_at": "2026-12-21T15:45:00Z",
                "timezone": "UTC",
                "body": "Tag release candidate",
                "enabled": True,
            },
            scope_service=scope_proxy,
            mode="local",
        )
        assert res.ok is True and res.payload_json is not None
        assert len(captured) == 1
        req, mode = captured[0]
        assert isinstance(req, CalendarReminderCreateRequest)
        assert mode == "local"
        assert req.calendar_item_id == item.id
        assert req.title == "Cut branch"
        assert req.schedule_kind == "one_time"
        assert req.run_at == "2026-12-21T15:45:00Z"
        assert req.cron is None
        assert req.timezone == "UTC"
        assert req.body == "Tag release candidate"
        assert req.enabled is True
        payload = json.loads(res.payload_json)
        assert payload["reminder"]["scheduled_task"]["id"] == "rem-42"

        # Missing cron/timezone on recurring rejected
        res_bad = await svc.execute(
            "calendar_create_reminder",
            {
                "item_id": item.id,
                "title": "Bad Recurring",
                "schedule_kind": "recurring",
            },
            scope_service=scope_proxy,
        )
        assert res_bad.ok is False and res_bad.error_json is not None
        assert json.loads(res_bad.error_json)["code"] == "validation_error"
    finally:
        local_svc.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_name,extra_args",
    [
        ("calendar_get_item", {}),
        ("calendar_update_item", {"title": "New Title"}),
        ("calendar_annotate_item", {"body": "Note"}),
        ("calendar_update_tags", {"tags": ["a"]}),
        (
            "calendar_create_reminder",
            {
                "title": "Ping",
                "schedule_kind": "one_time",
                "run_at": "2026-12-21T15:45:00Z",
            },
        ),
    ],
)
@pytest.mark.parametrize("bad_id", [True, False, "12:occ:0", "12", 0, -5, 1.5])
async def test_strict_item_id_validation_rejects_bool_and_composite_strings(
    tool_name: str,
    extra_args: dict[str, Any],
    bad_id: Any,
) -> None:
    svc = CalendarToolService()
    res = await svc.execute(
        tool_name,
        {"item_id": bad_id, **extra_args},
        scope_service=SimpleNamespace(),
    )
    assert res.ok is False and res.error_json is not None
    err = json.loads(res.error_json)
    assert err["code"] == "validation_error"
    assert "calendar_item_id" in err["message"]
    if isinstance(bad_id, str):
        assert bad_id not in res.error_json


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc,expected_code",
    [
        (CalendarReadOnlyError("read-only item"), "item_read_only"),
        (CalendarRouteDisabledError("route off"), "route_disabled"),
        (AuthenticationError("bad token"), "auth_required"),
        (CalendarPermissionDenied("forbidden"), "permission_denied"),
        (
            PolicyDeniedError(
                action_id="calendar.views.list.local",
                reason_code="authority_denied",
                user_message="blocked by policy",
                effective_source="local",
                authority_owner="local",
            ),
            "policy_denied",
        ),
        (CalendarNotFound("missing calendar"), "not_found"),
        (CalendarItemNotFound("missing item"), "not_found"),
        (CalendarValidationError("bad input"), "validation_error"),
        (ValueError("Local Calendar backend is unavailable."), "backend_unavailable"),
        (CalendarError("domain failure"), "calendar_error"),
    ],
)
async def test_error_translation_contract(exc: Exception, expected_code: str) -> None:
    class _FailingScope:
        async def list_calendars(self, **_kwargs: Any) -> Any:
            raise exc

    svc = CalendarToolService()
    res = await svc.execute(
        "calendar_list_calendars", {}, scope_service=_FailingScope()
    )
    assert res.ok is False and res.payload_json is None and res.error_json is not None
    assert json.loads(res.error_json)["code"] == expected_code


@pytest.mark.asyncio
async def test_missing_scope_extra_args_and_unexpected_errors_redact_inputs() -> None:
    svc = CalendarToolService()

    # Missing scope_service
    res_missing = await svc.execute(
        "calendar_list_calendars", {}, scope_service=None
    )
    assert res_missing.ok is False and res_missing.error_json is not None
    assert json.loads(res_missing.error_json)["code"] == "backend_unavailable"

    # Extra forbidden args & invalid timezone do NOT echo raw secret input
    secret = "TOP_SECRET_VALUE_98765"
    res_extra = await svc.execute(
        "calendar_create_item",
        {
            "title": "Meet",
            "start_at": "2026-12-21T10:00:00Z",
            "password": secret,
        },
        scope_service=SimpleNamespace(),
    )
    assert res_extra.ok is False and res_extra.error_json is not None
    assert json.loads(res_extra.error_json)["code"] == "validation_error"
    assert secret not in res_extra.error_json

    res_bad_tz = await svc.execute(
        "calendar_get_agenda",
        {"timezone": secret},
        scope_service=SimpleNamespace(),
    )
    assert res_bad_tz.ok is False and res_bad_tz.error_json is not None
    assert json.loads(res_bad_tz.error_json)["code"] == "validation_error"
    assert secret not in res_bad_tz.error_json

    # Invalid rrule & cron do NOT echo raw secret input
    res_bad_rrule = await svc.execute(
        "calendar_create_item",
        {
            "title": "Meet",
            "start_at": "2026-12-21T10:00:00Z",
            "rrule": f"FREQ={secret}",
        },
        scope_service=SimpleNamespace(),
    )
    assert res_bad_rrule.ok is False and res_bad_rrule.error_json is not None
    assert json.loads(res_bad_rrule.error_json)["code"] == "validation_error"
    assert secret not in res_bad_rrule.error_json

    for bad_cron in (f"bad-{secret}", f"99 99 * * {secret}"):
        res_bad_cron = await svc.execute(
            "calendar_create_reminder",
            {
                "item_id": 1,
                "title": "Ping",
                "schedule_kind": "recurring",
                "cron": bad_cron,
                "timezone": "UTC",
            },
            scope_service=SimpleNamespace(),
        )
        assert res_bad_cron.ok is False and res_bad_cron.error_json is not None
        assert json.loads(res_bad_cron.error_json)["code"] == "validation_error"
        assert secret not in res_bad_cron.error_json

    # Unknown tool & invalid mode & non-mapping args
    res_unknown = await svc.execute(
        "calendar_delete_item", {}, scope_service=SimpleNamespace()
    )
    assert res_unknown.ok is False and res_unknown.error_json is not None
    assert json.loads(res_unknown.error_json)["code"] == "validation_error"

    res_mode = await svc.execute(
        "calendar_list_calendars", {}, scope_service=SimpleNamespace(), mode="cloud"
    )
    assert res_mode.ok is False and res_mode.error_json is not None
    assert json.loads(res_mode.error_json)["code"] == "validation_error"

    # Unexpected exception does not leak message/secret
    class _CrashingScope:
        async def list_calendars(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"leaked bearer {secret}")

    res_crash = await svc.execute(
        "calendar_list_calendars", {}, scope_service=_CrashingScope()
    )
    assert res_crash.ok is False and res_crash.error_json is not None
    assert json.loads(res_crash.error_json)["code"] == "calendar_error"
    assert secret not in res_crash.error_json


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"title": "Invalid Status", "start_at": "2026-12-21T10:00:00Z", "status": ""},
        {"title": "Too Long Status", "start_at": "2026-12-21T10:00:00Z", "status": "s" * 65},
        {"title": "Event Missing Start", "kind": "event"},
        {"title": "Todo Missing Times", "kind": "todo"},
    ],
)
async def test_create_item_prevalidates_before_ensure_default_calendar(
    args: dict[str, Any],
) -> None:
    calls = 0

    class _NoDefaultScope:
        async def ensure_default_calendar(self, **_kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise AssertionError("ensure_default_calendar must not be called on invalid args")

    svc = CalendarToolService()
    res = await svc.execute("calendar_create_item", args, scope_service=_NoDefaultScope())
    assert res.ok is False and res.error_json is not None
    assert json.loads(res.error_json)["code"] == "validation_error"
    assert calls == 0


def test_encode_bounded_json_fallback_preserves_entity_ids() -> None:
    from tldw_chatbook.Calendar_Interop.calendar_tool_service import _encode_bounded_json

    blob = "x" * (MAX_CALENDAR_TOOL_RESULT_BYTES + 1024)
    ann_out = json.loads(
        _encode_bounded_json({"source": "local", "annotation": {"id": 42, "body": blob}})
    )
    assert ann_out["truncated"] is True
    assert ann_out["annotation_id"] == 42

    rem_out = json.loads(
        _encode_bounded_json(
            {"source": "local", "reminder": {"calendar_item_id": 77, "body": blob}}
        )
    )
    assert rem_out["truncated"] is True
    assert rem_out["calendar_item_id"] == 77


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"item_id": 1, "title": "Missing run_at", "schedule_kind": "one_time"},
        {
            "item_id": 1,
            "title": "Date-only run_at",
            "schedule_kind": "one_time",
            "run_at": "2026-12-21",
        },
        {
            "item_id": 1,
            "title": "Cron on one_time",
            "schedule_kind": "one_time",
            "run_at": "2026-12-21T09:00:00Z",
            "cron": "0 9 * * *",
        },
        {"item_id": 1, "title": "Missing cron", "schedule_kind": "recurring", "timezone": "UTC"},
        {
            "item_id": 1,
            "title": "Missing tz",
            "schedule_kind": "recurring",
            "cron": "0 9 * * *",
        },
        {
            "item_id": 1,
            "title": "run_at on recurring",
            "schedule_kind": "recurring",
            "cron": "0 9 * * *",
            "timezone": "UTC",
            "run_at": "2026-12-21T09:00:00Z",
        },
    ],
)
async def test_create_reminder_prevalidates_schedule_fields_before_backend(
    args: dict[str, Any],
) -> None:
    svc = CalendarToolService()
    res = await svc.execute("calendar_create_reminder", args, scope_service=None)
    assert res.ok is False and res.error_json is not None
    assert json.loads(res.error_json)["code"] == "validation_error"
