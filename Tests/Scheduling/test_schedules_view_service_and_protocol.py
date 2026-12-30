"""Tests for app-free SchedulesViewService and strict v3 schedules.* protocol (TASK-51266)."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.protocol import (
    SchedulesChangedEvent,
    SchedulesCommandRequest,
    SchedulesCommandResponse,
    SchedulesProtocolHostHandler,
    SchedulesSnapshotRequest,
    SchedulesSnapshotResponse,
)
from tldw_chatbook.Scheduling.scheduler_heartbeat import SchedulerHeartbeat
from tldw_chatbook.Scheduling.schedules_view_service import SchedulesViewService
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService

_FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "protocol" / "schedules"
)


def _load_fixture_message(name: str) -> ControlMessage:
    raw = json.loads((_FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return ControlMessage(
        version=raw["version"],
        message_type=raw["type"],
        request_id=raw["request_id"],
        deadline_ms=raw["deadline_ms"],
        payload=raw["payload"],
    )


def test_schedules_unified_rows_is_textual_free_and_compat_reexported() -> None:
    domain_src = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "Scheduling"
        / "unified_rows.py"
    ).read_text(encoding="utf-8")
    service_src = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "Scheduling"
        / "schedules_view_service.py"
    ).read_text(encoding="utf-8")
    protocol_src = (
        Path(__file__).resolve().parents[2]
        / "tldw_chatbook"
        / "Scheduling"
        / "protocol.py"
    ).read_text(encoding="utf-8")
    for src in (domain_src, service_src, protocol_src):
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual")
                    assert not alias.name.startswith("tldw_chatbook.UI")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("textual")
                assert not mod.startswith("tldw_chatbook.UI")

    from tldw_chatbook.Scheduling import unified_rows as domain_mod
    from tldw_chatbook.UI.Screens.scheduling import unified_rows as ui_shim

    assert ui_shim.UnifiedRow is domain_mod.UnifiedRow
    assert ui_shim.build_unified_rows is domain_mod.build_unified_rows
    assert ui_shim.resolve_deep_link_focus is domain_mod.resolve_deep_link_focus


def test_schedules_golden_fixtures_roundtrip_and_invalid_cases() -> None:
    snap_req = SchedulesSnapshotRequest.from_control_message(
        _load_fixture_message("schedules_snapshot_request.json")
    )
    assert snap_req.refresh is True
    assert decode_control_frame(
        encode_control_frame(snap_req.to_control_message("s-1", 1000))[4:]
    ).payload == {"refresh": True}

    snap_resp = SchedulesSnapshotResponse.from_control_message(
        _load_fixture_message("schedules_snapshot_response.json")
    )
    assert snap_resp.revision == 4
    assert snap_resp.view == "queue"
    assert len(snap_resp.snapshot.queue_rows) == 3
    assert snap_resp.snapshot.selected_queue_detail is not None
    assert (
        SchedulesSnapshotResponse.from_control_message(
            snap_resp.to_control_message("s-1")
        )
        == snap_resp
    )

    cmd_req = SchedulesCommandRequest.from_control_message(
        _load_fixture_message("schedules_command_request.json")
    )
    assert cmd_req.action == "toggle_enabled"
    assert cmd_req.row_id == "reminder:rem-001"

    cmd_resp = SchedulesCommandResponse.from_control_message(
        _load_fixture_message("schedules_command_response.json")
    )
    assert cmd_resp.accepted is True
    assert cmd_resp.revision == 5
    assert cmd_resp.snapshot is not None

    evt = SchedulesChangedEvent.from_control_message(
        _load_fixture_message("schedules_changed.json")
    )
    assert evt.revision == 6
    assert evt.liveness_state == "live"

    invalid_cases = json.loads(
        (_FIXTURES_DIR / "schedules_invalid_messages.json").read_text(encoding="utf-8")
    )
    assert len(invalid_cases) >= 8
    for case in invalid_cases:
        raw = case["message"]
        parser = {
            "schedules.snapshot.request": SchedulesSnapshotRequest.from_control_message,
            "schedules.snapshot.response": SchedulesSnapshotResponse.from_control_message,
            "schedules.command.request": SchedulesCommandRequest.from_control_message,
            "schedules.command.response": SchedulesCommandResponse.from_control_message,
            "schedules.changed": SchedulesChangedEvent.from_control_message,
        }[raw["type"]]
        with pytest.raises(ControlProtocolError) as exc_info:
            msg = ControlMessage(
                version=raw["version"],
                message_type=raw["type"],
                request_id=raw["request_id"],
                deadline_ms=raw["deadline_ms"],
                payload=raw["payload"],
            )
            parser(msg)
        assert exc_info.value.code == case["expected_code"], case["case"]


@pytest.mark.asyncio
async def test_schedules_view_service_full_sqlite_lifecycle(tmp_path: Path) -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    db = ScheduledTasksDB(db_path=tmp_path / "schedules_test.db")
    sched_svc = SchedulingService(db=db, runtime_source="local")
    heartbeat = SchedulerHeartbeat(
        last_tick_at=datetime(2026, 12, 30, 11, 59, 45, tzinfo=timezone.utc),
        last_success_at=datetime(2026, 12, 30, 11, 59, 45, tzinfo=timezone.utc),
        poll_interval=30.0,
        tick_count=5,
    )

    class _FakeLoop:
        def __init__(self) -> None:
            self.dispatched: list[str] = []

        async def run_reminder_now(self, task_id: str) -> bool:
            self.dispatched.append(task_id)
            return True

    fake_loop = _FakeLoop()
    view_svc = SchedulesViewService(
        scheduling_service=sched_svc,
        scheduler_loop=fake_loop,
        heartbeat_reader=lambda: heartbeat,
        now_fn=lambda: now,
    )
    events: list[int] = []
    unsub = view_svc.subscribe(lambda s: events.append(s.revision))

    # 1. Create reminder via service command
    created = await view_svc.create_reminder(
        title="Morning briefing",
        schedule_kind="recurring",
        cron="0 9 * * *",
        body="Review watchlists\nCheck backups",
        timezone_name="UTC",
    )
    assert created.accepted is True
    assert created.snapshot is not None
    assert created.snapshot.liveness_state == "live"
    assert created.snapshot.active_count == 1
    rem_row_id = created.snapshot.selected_row_id
    assert rem_row_id.startswith("reminder:")
    rem_id = rem_row_id.split(":", 1)[1]

    # Seed an automation definition, result, incident, and conflict in SQLite.
    def_id = db.create_automation_definition(
        owner_id="local",
        family="recurring_question",
        name="Weekly digest",
        schedule={"kind": "cron", "cron": "0 8 * * 1", "timezone": "UTC"},
        input={"question": "What changed this week?"},
        lifecycle="configured",
    )
    res_id = db.create_automation_result(
        owner_id="local",
        definition_id=def_id,
        run_id="run-1",
        kind="finding",
        title="Digest finding",
        summary="Two new papers",
        answer={"text": "Detailed synthesis"},
        dedupe_key="dk-1",
        source_refs=[{"title": "Paper A", "url": "https://example.test/a"}],
    )
    db.record_task_failure(rem_id, "reminder", "Transient timeout", now=now)
    db.record_conflict(
        local_id=rem_id,
        primitive="reminder",
        owner_id="local",
        server_state={"title": "Morning briefing (server)", "updated_at": now.isoformat()},
        local_state={"title": "Morning briefing", "updated_at": now.isoformat()},
    )

    refreshed = await view_svc.refresh()
    assert refreshed.snapshot is not None
    assert refreshed.snapshot.active_count == 2
    assert refreshed.snapshot.unread_results_count == 1
    assert refreshed.snapshot.open_conflicts_count == 1
    assert refreshed.snapshot.selected_queue_detail is not None
    assert len(refreshed.snapshot.selected_queue_detail.open_incidents) == 1
    inc_id = refreshed.snapshot.selected_queue_detail.open_incidents[0].incident_id

    # 2. Acknowledge incident
    ack = await view_svc.acknowledge_incident(inc_id)
    assert ack.accepted is True
    assert ack.snapshot is not None
    assert ack.snapshot.selected_queue_detail is not None
    assert ack.snapshot.selected_queue_detail.open_incidents == ()

    # 3. Toggle reminder paused -> active_count drops to 1, paused_count becomes 1
    toggled = await view_svc.toggle_enabled(rem_row_id)
    assert toggled.accepted is True
    assert toggled.snapshot is not None
    assert toggled.snapshot.paused_count == 1

    # 4. Run reminder now dispatches through fake_loop
    ran = await view_svc.run_now(rem_row_id)
    assert ran.accepted is True
    assert fake_loop.dispatched == [rem_id]

    # 5. Filter + deep-link apply_nav_context clears hidden filter and focuses definition
    await view_svc.set_filter("nomatch_xyz")
    focused = await view_svc.apply_nav_context(task_id=def_id)
    assert focused.accepted is True
    assert focused.snapshot is not None
    assert focused.snapshot.filter_text == ""
    assert focused.snapshot.selected_row_id == f"definition:{def_id}"

    # 6. Duplicate reminder & delete original
    dup = await view_svc.duplicate_row(rem_row_id)
    assert dup.accepted is True
    deleted = await view_svc.delete_reminder(rem_row_id)
    assert deleted.accepted is True

    # 7. Switch to Results view and mark result read -> unread_results_count drops to 0
    res_view = await view_svc.set_view("results")
    assert res_view.accepted is True
    assert res_view.snapshot is not None
    assert res_view.snapshot.selected_result_detail is not None
    assert res_view.snapshot.selected_result_detail.answer_text == "Detailed synthesis"

    reviewed = await view_svc.review_result(res_id, "read", review_note="Checked")
    assert reviewed.accepted is True
    assert reviewed.snapshot is not None
    assert reviewed.snapshot.unread_results_count == 0

    # 8. Switch to Conflicts view
    conf_view = await view_svc.set_view("conflicts")
    assert conf_view.accepted is True
    assert conf_view.snapshot is not None
    assert conf_view.snapshot.open_conflicts_count == 1
    assert conf_view.snapshot.selected_conflict_detail is not None

    # 9. Sync refused honestly in local-only mode
    sync_res = await view_svc.sync_now()
    assert sync_res.accepted is False
    assert sync_res.reason == "sync_unavailable"

    unsub()
    assert len(events) >= 8
    assert events == sorted(events)


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_schedules_protocol_roundtrips_over_canvas_control_broker(
    tmp_path: Path,
) -> None:
    svc = SchedulesViewService.from_db_path(tmp_path / "schedules_proto.db")
    handler = SchedulesProtocolHostHandler(svc)
    snapshot_id = "d" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-proto-child")
    client = CanvasControlClient(
        launch.environment,
        runtime_snapshot_id=snapshot_id,
        handler=handler.handle_message,
    )
    try:
        await client.start()
        await broker.wait_connected("schedules-proto-child", timeout=5.0)

        create_msg = await broker.request(
            "schedules-proto-child",
            "schedules.command.request",
            {
                "action": "create_reminder",
                "title": "Wire Schedules protocol",
                "schedule_kind": "recurring",
                "cron": "0 10 * * *",
            },
            timeout=5.0,
        )
        create_resp = SchedulesCommandResponse.from_control_message(create_msg)
        assert create_resp.accepted is True
        assert create_resp.snapshot is not None
        assert create_resp.snapshot.active_count == 1

        snap_msg = await broker.request(
            "schedules-proto-child",
            "schedules.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap_resp = SchedulesSnapshotResponse.from_control_message(snap_msg)
        assert snap_resp.snapshot.active_count == 1
        assert snap_resp.snapshot.queue_rows[0].title == "Wire Schedules protocol"

        await client.send_schedules_changed_event(
            handler.changed_event_from_snapshot(snap_resp.snapshot)
        )
        evt_msg = await broker.next_event("schedules-proto-child", timeout=2.0)
        evt = SchedulesChangedEvent.from_control_message(evt_msg)
        assert evt.revision == snap_resp.revision
        assert evt.active_count == 1
    finally:
        await client.aclose()
        await broker.aclose()


@pytest.mark.asyncio
async def test_schedules_view_service_regression_edge_cases_and_sanitization(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    db = ScheduledTasksDB(db_path=tmp_path / "schedules_edge.db")
    sched_svc = SchedulingService(
        db=db,
        runtime_source="local",
        active_server_id_getter=lambda: "srv-1",
    )

    class _FailingLoop:
        async def run_reminder_now(self, task_id: str) -> bool:
            run_id = db.begin_task_run(task_id, "reminder", now)
            db.finish_task_run(run_id, "failed", now, error="Boom timeout")
            db.record_task_failure(task_id, "reminder", "Boom timeout", now)
            return False

    svc = SchedulesViewService(
        scheduling_service=sched_svc,
        scheduler_loop=_FailingLoop(),
        now_fn=lambda: now,
    )

    # Listener failure must never crash service operations.
    def _bad_listener(_snap: object) -> None:
        raise RuntimeError("listener boom")

    svc.subscribe(_bad_listener)

    # C4: invalid timezone, invalid cron, whitespace cron, and valid one_time.
    bad_tz = await svc.create_reminder(
        title="Bad TZ",
        schedule_kind="recurring",
        cron="0 9 * * *",
        timezone_name="Not/A_Real_Zone",
    )
    assert bad_tz.accepted is False
    assert bad_tz.reason == "invalid_schedule"

    bad_tz_once = await svc.create_reminder(
        title="Bad TZ once",
        schedule_kind="one_time",
        run_at="2026-12-31T09:00:00Z",
        timezone_name="Not/A_Real_Zone",
    )
    assert bad_tz_once.accepted is False
    assert bad_tz_once.reason == "invalid_schedule"

    bad_cron = await svc.create_reminder(
        title="Bad cron",
        schedule_kind="recurring",
        cron="not a cron",
        timezone_name="UTC",
    )
    assert bad_cron.accepted is False
    assert bad_cron.reason == "invalid_schedule"

    ws_cron = await svc.create_reminder(
        title="Whitespace cron defaults cleanly",
        schedule_kind="recurring",
        cron="   ",
        timezone_name="   ",
    )
    assert ws_cron.accepted is True
    assert ws_cron.snapshot is not None
    rem_row_id = ws_cron.snapshot.selected_row_id

    one_time = await svc.create_reminder(
        title="One-time reminder",
        schedule_kind="one_time",
        run_at=" 2026-12-31T10:00:00Z ",
        timezone_name="UTC",
    )
    assert one_time.accepted is True

    # I1 + I8: failed local run_now reloads snapshot with error_msg + open incident.
    await svc.select_row(rem_row_id)
    rev_before = svc.revision
    failed_run = await svc.run_now(rem_row_id)
    assert failed_run.accepted is False
    assert failed_run.reason == "run_refused"
    assert failed_run.revision > rev_before
    assert failed_run.snapshot is not None
    assert failed_run.snapshot.selected_queue_detail is not None
    assert failed_run.snapshot.selected_queue_detail.recent_runs[0].summary == "Boom timeout"
    inc_id = failed_run.snapshot.selected_queue_detail.open_incidents[0].incident_id

    # I3: second ack and missing incident id decline cleanly without bumping revision.
    assert (await svc.acknowledge_incident(inc_id)).accepted is True
    rev_after_ack = svc.revision
    dup_ack = await svc.acknowledge_incident(inc_id)
    assert dup_ack.accepted is False
    assert dup_ack.reason == "incident_not_found"
    assert svc.revision == rev_after_ack
    missing_ack = await svc.acknowledge_incident(999_999)
    assert missing_ack.accepted is False
    assert missing_ack.reason == "incident_not_found"

    # C1 + I6: definition lifecycle refusal (dict errors) never raises AttributeError,
    # and never-run definition reports last_run_label == "—".
    def_id = db.create_automation_definition(
        owner_id="local",
        family="agent_task",
        name="Agent automation",
        schedule={"kind": "cron", "cron": "0 8 * * *", "timezone": "UTC"},
        input={"prompt": "Run check"},
        lifecycle="configured",
    )
    focused_def = await svc.apply_nav_context(task_id=def_id)
    assert focused_def.snapshot is not None
    assert focused_def.snapshot.selected_queue_detail is not None
    assert focused_def.snapshot.selected_queue_detail.last_run_label == "—"
    # Non-recurring_question duplicate declined cleanly.
    bad_dup = await svc.duplicate_row(f"definition:{def_id}")
    assert bad_dup.accepted is False
    assert bad_dup.reason == "unsupported_family"
    # Missing definition archive declines cleanly without AttributeError (C1).
    missing_arch = await svc.delete_reminder("definition:does-not-exist")
    assert missing_arch.accepted is False
    assert missing_arch.reason == "archive_refused"
    assert "not found" in missing_arch.message.lower()

    # C2: deleting a server-owned reminder while service.owner_id == "local" records a tombstone.
    srv_rem_id = db.create_reminder_task(
        owner_id="server:srv-1",
        title="Server reminder",
        schedule_kind="recurring",
        cron="0 7 * * *",
        timezone="UTC",
        server_id="remote-rem-99",
    )
    del_srv = await svc.delete_reminder(f"reminder:{srv_rem_id}")
    assert del_srv.accepted is True
    tombstones = db.get_tombstones("server:srv-1")
    assert any(t.get("local_id") == srv_rem_id for t in tombstones)

    # C3 + I2: server-owned conflict with nested local_state["record"] is visible when owner_id=="local".
    db.record_conflict(
        local_id=srv_rem_id,
        primitive="reminder",
        owner_id="server:srv-1",
        server_state={},
        local_state={
            "record": {
                "title": "Unwrapped conflict title",
                "updated_at": "2026-12-30T11:30:00+00:00",
            }
        },
    )
    conf_view = await svc.set_view("conflicts")
    assert conf_view.snapshot is not None
    assert conf_view.snapshot.open_conflicts_count == 1
    assert conf_view.snapshot.conflict_rows[0].title == "Unwrapped conflict title"
    assert conf_view.snapshot.conflict_rows[0].local_updated_at != "—"
    assert "srv-1" in conf_view.snapshot.sync_status_line

    # I7 + Minor #3: apply_nav_context on non-queue view preserves queue chip; unknown select_row declines.
    await svc.set_chip("paused")
    nav_res = await svc.apply_nav_context(view="results", task_id=def_id)
    assert nav_res.snapshot is not None
    assert nav_res.snapshot.chip == "paused"
    nav_miss = await svc.apply_nav_context(task_id="totally-unknown-id")
    assert nav_miss.message == "Scheduled item not found."
    bad_sel = await svc.select_row("reminder:nonexistent")
    assert bad_sel.accepted is False
    assert bad_sel.reason == "row_not_found"

    # I4: multi-byte CJK filter query survives protocol serialization without byte-clipping.
    cjk_query = "予定" * 100  # 200 chars, 600 UTF-8 bytes (> 256 bytes, <= 256 chars)
    filt = await svc.set_filter(cjk_query)
    assert filt.snapshot is not None
    wire_msg = SchedulesSnapshotResponse(snapshot=filt.snapshot).to_control_message("cjk-1")
    decoded = SchedulesSnapshotResponse.from_control_message(wire_msg)
    assert decoded.snapshot.filter_text == cjk_query

    # Degradation when scheduling_service=None.
    unwired = SchedulesViewService(scheduling_service=None)
    unwired_snap = await unwired.snapshot()
    assert unwired_snap.capabilities.has_service is False
    assert unwired_snap.queue_rows == ()
    assert (await unwired.sync_now()).reason == "service_unavailable"
