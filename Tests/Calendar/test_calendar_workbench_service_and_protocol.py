"""Tests for app-free CalendarWorkbenchService and strict v3 calendar.* protocol."""

from __future__ import annotations

import ast
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Calendar_Interop.calendar_workbench_service import (
    CalendarWorkbenchService,
)
from tldw_chatbook.Calendar_Interop.calendar_scope_service import CalendarScopeService
from tldw_chatbook.Calendar_Interop.errors import CalendarRouteDisabledError
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.Calendar_Interop.protocol import (
    CalendarChangedEvent,
    CalendarCommandRequest,
    CalendarCommandResponse,
    CalendarProtocolHostHandler,
    CalendarSnapshotRequest,
    CalendarSnapshotResponse,
)
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalDavAccountVerifyResponse,
    CalendarSyncEventListResponse,
    CalendarSyncEventResponse,
    CalendarSyncTriggerResponse,
    ExternalCalendarAccountListResponse,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingListResponse,
    ExternalCalendarBindingResponse,
    ExternalCalendarDiscoveryItem,
    ExternalCalendarDiscoveryResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "calendar"


def _build_local_workbench(
    *,
    initial_date: date = date(2026, 12, 30),
    server_service: Any = None,
    server_configured: bool = False,
) -> tuple[CalendarWorkbenchService, LocalCalendarService]:
    local_svc = LocalCalendarService(db_path=":memory:")
    scope = CalendarScopeService(
        local_service=local_svc,
        server_service=server_service,
    )
    auto_sync_box = {"enabled": False}
    workbench = CalendarWorkbenchService(
        scope,
        initial_date=initial_date,
        timezone_name="UTC",
        source_mode="local",
        server_configured=server_configured,
        auto_sync_getter=lambda: auto_sync_box["enabled"],
        auto_sync_setter=lambda v: (auto_sync_box.__setitem__("enabled", v) or True),
        today_provider=lambda: initial_date,
        owns_service=True,
    )
    return workbench, local_svc


def test_calendar_workbench_and_protocol_are_textual_and_ui_free() -> None:
    for rel in (
        "tldw_chatbook/Calendar_Interop/calendar_workbench_service.py",
        "tldw_chatbook/Calendar_Interop/protocol.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual"), f"{rel} imports textual"
                    assert not alias.name.startswith("tldw_chatbook.UI"), f"{rel} imports UI"
                    assert not alias.name.startswith("tldw_chatbook.app"), f"{rel} imports app"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("textual"), f"{rel} imports textual"
                assert not mod.startswith("tldw_chatbook.UI"), f"{rel} imports UI"
                assert not mod.startswith("tldw_chatbook.app"), f"{rel} imports app"


@pytest.mark.asyncio
async def test_workbench_full_crud_views_filters_and_bucketing() -> None:
    workbench, _ = _build_local_workbench()
    notifications: list[int] = []

    def _bad_listener(_note: Any) -> None:
        raise RuntimeError("listener boom")

    unsub_bad = workbench.subscribe(_bad_listener)
    unsub_good = workbench.subscribe(lambda note: notifications.append(note.revision))

    try:
        snap0 = await workbench.get_snapshot()
        assert snap0.revision == 1
        assert snap0.view_mode == "agenda"
        assert snap0.source_mode == "local"
        assert snap0.capabilities.supports_occurrence_exceptions is True
        assert snap0.visible_item_count == 0

        # Create a calendar + two events + one cancelled event + one todo
        res_cal = await workbench.apply_command(
            "create_calendar",
            {"name": "Work", "timezone": "UTC", "color": "#4f8cff"},
        )
        assert res_cal.accepted
        assert len(res_cal.snapshot.calendars) == 1
        cal_id = res_cal.snapshot.calendars[0].calendar_id

        res_ev1 = await workbench.apply_command(
            "create_item",
            {
                "calendar_id": cal_id,
                "kind": "event",
                "title": "Morning Standup",
                "start_at": "2026-12-30T09:00:00+00:00",
                "end_at": "2026-12-30T10:00:00+00:00",
                "location": "Bridge A",
                "description": "Daily sync\nReview blockers",
            },
        )
        assert res_ev1.accepted
        assert res_ev1.snapshot.selected_item is not None
        assert res_ev1.snapshot.selected_item.title == "Morning Standup"
        ev1_cal_item_id = res_ev1.snapshot.selected_item.calendar_item_id
        assert ev1_cal_item_id is not None

        res_cancelled = await workbench.apply_command(
            "create_item",
            {
                "calendar_id": cal_id,
                "kind": "event",
                "title": "Cancelled Sync",
                "start_at": "2026-12-30T12:00:00+00:00",
                "end_at": "2026-12-30T13:00:00+00:00",
                "status": "cancelled",
            },
        )
        assert res_cancelled.accepted

        res_todo = await workbench.apply_command(
            "create_item",
            {
                "calendar_id": cal_id,
                "kind": "todo",
                "title": "Ship Calendar Protocol",
                "due_at": "2026-12-30T17:00:00+00:00",
            },
        )
        assert res_todo.accepted

        # Day view: cancelled event must NOT reduce free slots; 09:00-10:00 is busy (60m),
        # leaving 08:00-09:00 (60m) and 10:00-20:00 (600m) free.
        res_day = await workbench.apply_command("set_view", {"view_mode": "day"})
        assert res_day.accepted
        assert len(res_day.snapshot.day_buckets) == 1
        bucket = res_day.snapshot.day_buckets[0]
        assert bucket.day == "2026-12-30"
        assert bucket.busy_minutes == 60
        assert bucket.free_minutes == 660
        assert bucket.free_slots == ("08:00-09:00 (60m)", "10:00-20:00 (600m)")

        # Free-busy view: 7 buckets Mon..Sun
        res_fb = await workbench.apply_command("set_view", {"view_mode": "free_busy"})
        assert res_fb.accepted
        assert len(res_fb.snapshot.day_buckets) == 7
        wed = [b for b in res_fb.snapshot.day_buckets if b.day == "2026-12-30"][0]
        assert wed.busy_minutes == 60
        assert wed.free_minutes == 660

        # Month view: 28..42 Mon..Sun grid cells, drill_into_day switches to Day view
        res_month = await workbench.apply_command("set_view", {"view_mode": "month"})
        assert res_month.accepted
        assert 28 <= len(res_month.snapshot.day_buckets) <= 42
        assert len(res_month.snapshot.day_buckets) % 7 == 0

        res_drill = await workbench.apply_command("drill_into_day", {"day": "2026-12-30"})
        assert res_drill.accepted
        assert res_drill.snapshot.view_mode == "day"
        assert res_drill.snapshot.anchor_date == "2026-12-30"

        # Week view & window stepping
        res_week = await workbench.apply_command("set_view", {"view_mode": "week"})
        assert res_week.accepted
        assert len(res_week.snapshot.day_buckets) == 7
        res_next = await workbench.apply_command("step_window", {"delta": "next"})
        assert res_next.accepted
        assert res_next.snapshot.anchor_date == "2027-01-06"
        res_today = await workbench.apply_command("jump_today")
        assert res_today.accepted
        assert res_today.snapshot.anchor_date == "2026-12-30"

        # Filters & clear_filters
        res_filt = await workbench.apply_command(
            "set_filter", {"query": "Standup", "show_todos": False}
        )
        assert res_filt.accepted
        assert res_filt.snapshot.visible_item_count == 1
        assert res_filt.snapshot.items[0].title == "Morning Standup"

        res_clear = await workbench.apply_command("clear_filters")
        assert res_clear.accepted
        assert res_clear.snapshot.visible_item_count == 3

        # Annotations, tags, links, open_linked, copy_item
        res_ann = await workbench.apply_command(
            "add_annotation",
            {
                "calendar_item_id": ev1_cal_item_id,
                "body": "Bring benchmarks",
                "tags": ["prep"],
            },
        )
        assert res_ann.accepted
        assert res_ann.snapshot.selected_item is not None
        assert len(res_ann.snapshot.selected_item.annotations) == 1

        res_tags = await workbench.apply_command(
            "update_tags",
            {"calendar_item_id": ev1_cal_item_id, "tags": ["ratatui", "calendar"]},
        )
        assert res_tags.accepted
        assert res_tags.snapshot.selected_item is not None
        assert "ratatui" in res_tags.snapshot.selected_item.local_tags

        res_link = await workbench.apply_command(
            "create_link",
            {
                "calendar_item_id": ev1_cal_item_id,
                "target_type": "note",
                "target_id": "note-77",
                "label": "Design Doc",
            },
        )
        assert res_link.accepted
        assert res_link.snapshot.selected_item is not None
        assert res_link.snapshot.selected_item.can_open_link is True
        link_id = res_link.snapshot.selected_item.links[0].link_id

        res_open = await workbench.apply_command("open_linked")
        assert res_open.accepted
        assert res_open.navigation is not None
        assert res_open.navigation.target_route == "library"
        assert res_open.navigation.screen_context == {"mode": "notes", "note_id": "note-77"}

        res_del_link = await workbench.apply_command(
            "delete_link",
            {"calendar_item_id": ev1_cal_item_id, "link_id": link_id},
        )
        assert res_del_link.accepted
        assert res_del_link.snapshot.selected_item is not None
        assert res_del_link.snapshot.selected_item.can_open_link is False

        res_copy = await workbench.apply_command(
            "copy_item",
            {"calendar_item_id": ev1_cal_item_id, "title": "Morning Standup Copy"},
        )
        assert res_copy.accepted
        assert res_copy.snapshot.selected_item is not None
        assert res_copy.snapshot.selected_item.title == "Morning Standup Copy"

        # Notifications survived the failing listener and stayed strictly monotonic
        assert len(notifications) >= 10
        assert notifications == sorted(notifications)
        assert len(set(notifications)) == len(notifications)
    finally:
        unsub_bad()
        unsub_good()
        await workbench.aclose()


@pytest.mark.asyncio
async def test_workbench_recurrence_occurrence_exceptions_and_nav_context() -> None:
    workbench, _ = _build_local_workbench(initial_date=date(2026, 12, 28))
    try:
        res_create = await workbench.apply_command(
            "create_item",
            {
                "kind": "event",
                "title": "Daily Check-in",
                "start_at": "2026-12-28T09:00:00+00:00",
                "end_at": "2026-12-28T09:30:00+00:00",
                "rrule": "FREQ=DAILY;COUNT=5",
            },
        )
        assert res_create.accepted
        assert res_create.snapshot.visible_item_count == 5
        master_id = res_create.snapshot.items[0].calendar_item_id
        assert master_id is not None

        # Single-occurrence edit on Dec 29
        res_single = await workbench.apply_command(
            "update_item",
            {
                "calendar_item_id": master_id,
                "scope": "single",
                "occurrence_start": "2026-12-29T09:00:00+00:00",
                "title": "Dec 29 Special Check-in",
            },
        )
        assert res_single.accepted
        titles = [row.title for row in res_single.snapshot.items]
        assert "Dec 29 Special Check-in" in titles
        assert titles.count("Daily Check-in") == 4

        # Cancel Dec 30 occurrence
        res_cancel = await workbench.apply_command(
            "delete_item",
            {
                "calendar_item_id": master_id,
                "scope": "single",
                "occurrence_start": "2026-12-30T09:00:00+00:00",
            },
        )
        assert res_cancel.accepted
        assert res_cancel.snapshot.visible_item_count == 4

        # apply_nav_context deep-link selects requested calendar_item_id
        detached_id = res_single.snapshot.selected_item.calendar_item_id
        assert detached_id is not None
        res_nav = await workbench.apply_command(
            "apply_nav_context",
            {
                "view_mode": "agenda",
                "anchor_date": "2026-12-29",
                "calendar_item_id": detached_id,
            },
        )
        assert res_nav.accepted
        assert res_nav.snapshot.selected_item is not None
        assert res_nav.snapshot.selected_item.calendar_item_id == detached_id
    finally:
        await workbench.aclose()


@pytest.mark.asyncio
async def test_workbench_sync_actions_and_server_route_disabled_handling() -> None:
    now = "2026-12-30T10:00:00+00:00"
    acct = ExternalCalendarAccountResponse(
        id=5,
        tenant_id="local",
        user_id=1,
        provider="caldav",
        display_name="Fastmail",
        account_metadata={"server_url": "https://caldav.fastmail.com", "username": "alice"},
        status="active",
        created_at=now,
        updated_at=now,
    )
    binding = ExternalCalendarBindingResponse(
        id=11,
        account_id=5,
        calendar_id=1,
        remote_calendar_id="/calendars/work",
        remote_display_name="Work Remote",
        sync_enabled=True,
        sync_interval_minutes=30,
        lookback_days=90,
        lookahead_days=365,
        last_sync_at=now,
        created_at=now,
        updated_at=now,
    )
    sync_ev = CalendarSyncEventResponse(
        id=21,
        binding_id=11,
        account_id=5,
        event_type="pull",
        status="succeeded",
        items_seen=4,
        items_upserted=2,
        items_tombstoned=0,
        finished_at=now,
        created_at=now,
    )
    state = {"enabled": True, "accounts": [acct], "bindings": [binding]}

    class _StubSyncScope:
        local_service = object()
        server_service = SimpleNamespace(client=object())

        def get_capabilities(self, mode: str = "local") -> list[dict[str, Any]]:
            return []

        def supports_occurrence_exceptions(self, mode: str = "local") -> bool:
            return mode == "local"

        def occurrence_exception_capability(self, mode: str = "local") -> dict[str, Any]:
            return {"user_message": "Local only" if mode == "server" else "Supported"}

        async def list_calendars(self, mode: str = "local") -> Any:
            if mode == "server":
                raise CalendarRouteDisabledError("404 /api/v1/calendar")
            return SimpleNamespace(items=[])

        async def get_agenda(self, *args: Any, mode: str = "local", **kwargs: Any) -> Any:
            if mode == "server":
                raise CalendarRouteDisabledError("404 /api/v1/calendar")
            return SimpleNamespace(items=[], partial=False, warnings=[])

        async def list_external_calendar_accounts(self, mode: str = "local") -> Any:
            return ExternalCalendarAccountListResponse(
                items=list(state["accounts"]), total=len(state["accounts"])
            )

        async def list_external_calendar_bindings(
            self, account_id: int, mode: str = "local"
        ) -> Any:
            items = [b for b in state["bindings"] if b.account_id == account_id]
            return ExternalCalendarBindingListResponse(items=items, total=len(items))

        async def list_external_calendar_binding_sync_events(
            self, binding_id: int, limit: int = 10, mode: str = "local"
        ) -> Any:
            return CalendarSyncEventListResponse(items=[sync_ev], total=1)

        async def verify_external_calendar_account(
            self, account_id: int, mode: str = "local"
        ) -> Any:
            return CalDavAccountVerifyResponse(
                account_id=account_id, verified=True, status="active"
            )

        async def discover_external_calendars(
            self, account_id: int, mode: str = "local"
        ) -> Any:
            return ExternalCalendarDiscoveryResponse(
                items=[
                    ExternalCalendarDiscoveryItem(
                        remote_calendar_id="/calendars/team",
                        remote_display_name="Team",
                    )
                ]
            )

        async def trigger_external_calendar_sync(
            self, binding_id: int, mode: str = "local"
        ) -> Any:
            return CalendarSyncTriggerResponse(
                binding_id=binding_id, queued=True, status="queued"
            )

        async def disable_external_calendar_binding(
            self, binding_id: int, mode: str = "local"
        ) -> Any:
            state["bindings"] = [
                b.model_copy(update={"sync_enabled": False}) for b in state["bindings"]
            ]

    auto_sync = {"on": False}
    workbench = CalendarWorkbenchService(
        _StubSyncScope(),
        initial_date=date(2026, 12, 30),
        timezone_name="UTC",
        source_mode="local",
        server_configured=True,
        auto_sync_getter=lambda: auto_sync["on"],
        auto_sync_setter=lambda v: (auto_sync.__setitem__("on", v) or True),
    )

    res_sync = await workbench.apply_command("set_view", {"view_mode": "sync"})
    assert res_sync.accepted
    assert len(res_sync.snapshot.sync.accounts) == 1
    assert len(res_sync.snapshot.sync.bindings) == 1
    assert len(res_sync.snapshot.sync.sync_events) == 1

    res_ver = await workbench.apply_command(
        "sync_action", {"sync_op": "verify_account", "account_id": 5}
    )
    assert res_ver.accepted

    res_disc = await workbench.apply_command(
        "sync_action", {"sync_op": "discover_account", "account_id": 5}
    )
    assert res_disc.accepted
    assert len(res_disc.snapshot.sync.discovered_calendars) == 1

    res_trig = await workbench.apply_command(
        "sync_action", {"sync_op": "trigger_sync", "binding_id": 11}
    )
    assert res_trig.accepted

    res_dis = await workbench.apply_command(
        "sync_action", {"sync_op": "disable_binding", "binding_id": 11}
    )
    assert res_dis.accepted
    assert res_dis.snapshot.sync.bindings[0].sync_enabled is False

    res_auto = await workbench.apply_command(
        "sync_action", {"sync_op": "toggle_auto_sync", "enabled": True}
    )
    assert res_auto.accepted
    assert res_auto.snapshot.capabilities.auto_sync_on_open is True

    # Switching to server mode with 404 route sets route_disabled cleanly
    res_srv = await workbench.apply_command("switch_source", {"source_mode": "server"})
    assert res_srv.accepted
    assert res_srv.snapshot.source_mode == "server"
    assert res_srv.snapshot.route_disabled is True
    assert res_srv.snapshot.capabilities.supports_occurrence_exceptions is False


@pytest.mark.asyncio
async def test_calendar_protocol_host_handler_and_framing_roundtrip() -> None:
    workbench, _ = _build_local_workbench()
    handler = CalendarProtocolHostHandler(workbench)
    try:
        snap_req = CalendarSnapshotRequest(refresh=True).to_message(
            "cal-req-1", deadline_ms=5000
        )
        wire_snap_req = decode_control_frame(encode_control_frame(snap_req)[4:])
        snap_rep = await handler.handle_message(wire_snap_req)
        decoded_snap = CalendarSnapshotResponse.from_message(
            decode_control_frame(encode_control_frame(snap_rep)[4:])
        )
        assert decoded_snap.schema_version == 1
        assert decoded_snap.view_mode == "agenda"

        cmd_req = CalendarCommandRequest(
            action="create_item",
            params={
                "kind": "event",
                "title": "Protocol Smoke",
                "start_at": "2026-12-30T14:00:00+00:00",
                "end_at": "2026-12-30T15:00:00+00:00",
            },
        ).to_message("cal-cmd-1", deadline_ms=5000)
        cmd_rep = await handler.handle_message(
            decode_control_frame(encode_control_frame(cmd_req)[4:])
        )
        decoded_cmd = CalendarCommandResponse.from_message(
            decode_control_frame(encode_control_frame(cmd_rep)[4:])
        )
        assert decoded_cmd.accepted
        assert decoded_cmd.snapshot is not None
        assert decoded_cmd.snapshot.visible_item_count == 1

        evt_msg = CalendarProtocolHostHandler.build_changed_event(
            revision=decoded_cmd.revision,
            view_mode="agenda",
            source_mode="local",
            visible_item_count=1,
            request_id="cal-evt-1",
        )
        decoded_evt = CalendarChangedEvent.from_message(
            decode_control_frame(encode_control_frame(evt_msg)[4:])
        )
        assert decoded_evt.revision == decoded_cmd.revision
        assert decoded_evt.visible_item_count == 1
    finally:
        await workbench.aclose()


def test_calendar_golden_fixtures_positive_and_negative() -> None:
    snap_req_raw = json.loads((FIXTURES_DIR / "calendar_snapshot_request.json").read_text())
    snap_req_msg = ControlMessage(
        snap_req_raw["version"],
        snap_req_raw["type"],
        snap_req_raw["request_id"],
        snap_req_raw["deadline_ms"],
        snap_req_raw["payload"],
    )
    snap_req = CalendarSnapshotRequest.from_message(snap_req_msg)
    assert snap_req.refresh is True
    assert snap_req.to_payload() == snap_req_raw["payload"]

    snap_resp_raw = json.loads((FIXTURES_DIR / "calendar_snapshot_response.json").read_text())
    snap_resp_msg = ControlMessage(
        snap_resp_raw["version"],
        snap_resp_raw["type"],
        snap_resp_raw["request_id"],
        snap_resp_raw["deadline_ms"],
        snap_resp_raw["payload"],
    )
    snap_resp = CalendarSnapshotResponse.from_message(snap_resp_msg)
    assert snap_resp.to_payload() == snap_resp_raw["payload"]

    cmd_req_raw = json.loads((FIXTURES_DIR / "calendar_command_request.json").read_text())
    cmd_req_msg = ControlMessage(
        cmd_req_raw["version"],
        cmd_req_raw["type"],
        cmd_req_raw["request_id"],
        cmd_req_raw["deadline_ms"],
        cmd_req_raw["payload"],
    )
    cmd_req = CalendarCommandRequest.from_message(cmd_req_msg)
    assert cmd_req.to_payload() == cmd_req_raw["payload"]

    cmd_resp_raw = json.loads((FIXTURES_DIR / "calendar_command_response.json").read_text())
    cmd_resp_msg = ControlMessage(
        cmd_resp_raw["version"],
        cmd_resp_raw["type"],
        cmd_resp_raw["request_id"],
        cmd_resp_raw["deadline_ms"],
        cmd_resp_raw["payload"],
    )
    cmd_resp = CalendarCommandResponse.from_message(cmd_resp_msg)
    assert cmd_resp.to_payload() == cmd_resp_raw["payload"]

    changed_raw = json.loads((FIXTURES_DIR / "calendar_changed.json").read_text())
    changed_msg = ControlMessage(
        changed_raw["version"],
        changed_raw["type"],
        changed_raw["request_id"],
        changed_raw["deadline_ms"],
        changed_raw["payload"],
    )
    changed = CalendarChangedEvent.from_message(changed_msg)
    assert changed.to_payload() == changed_raw["payload"]

    invalid_cases = json.loads((FIXTURES_DIR / "calendar_invalid_messages.json").read_text())
    assert len(invalid_cases) >= 25
    parsers = {
        "calendar.snapshot.request": CalendarSnapshotRequest.from_message,
        "calendar.snapshot.response": CalendarSnapshotResponse.from_message,
        "calendar.command.request": CalendarCommandRequest.from_message,
        "calendar.command.response": CalendarCommandResponse.from_message,
        "calendar.changed": CalendarChangedEvent.from_message,
    }
    for entry in invalid_cases:
        raw = entry["message"]
        with pytest.raises(ControlProtocolError) as exc_info:
            msg = ControlMessage(
                raw["version"],
                raw["type"],
                raw["request_id"],
                raw["deadline_ms"],
                raw["payload"],
            )
            parsers[raw["type"]](msg)
        assert exc_info.value.code == entry["expected_code"], (
            f"case {entry['case']}: expected {entry['expected_code']}, got {exc_info.value.code}"
        )

    # Lone surrogate rejection at both envelope and protocol payload layers
    with pytest.raises(ControlProtocolError) as exc_info:
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "calendar.command.request",
            "bad-surrogate",
            5000,
            {"action": "set_filter", "query": "\ud800"},
        )
    assert exc_info.value.code == "invalid_payload_field"

    with pytest.raises(ControlProtocolError) as exc_info:
        CalendarCommandRequest.from_payload(
            {"action": "set_filter", "query": "\ud800"}
        )
    assert exc_info.value.code == "invalid_calendar_query"
