"""Tests for Schedules host bridge, route guard, and lazy app resolution (TASK-51267)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB
from tldw_chatbook.Scheduling.protocol import (
    SchedulesChangedEvent,
    SchedulesCommandResponse,
    SchedulesProtocolHostHandler,
    SchedulesSnapshotResponse,
)
from tldw_chatbook.Scheduling.schedules_view_service import SchedulesViewService
from tldw_chatbook.Scheduling.services.scheduling_service import SchedulingService
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_schedules_service,
)


def test_route_guard_supports_schedules_flip_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {
            "CHATBOOK_SHELL_FLIPPED_ROUTES": (
                "home,acp,plugins,kanban,schedules,chat,logs"
            )
        }
    )
    assert guard.owns_route("schedules") is True
    guard.rollback_route("schedules")
    assert guard.owns_route("schedules") is False
    assert guard.flip_route("schedules") is True
    assert guard.owns_route("schedules") is True


def test_resolve_app_schedules_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def scheduling_service(self) -> object:
            raise AssertionError("must not eagerly access scheduling_service")

        @property
        def scheduler_loop(self) -> object:
            raise AssertionError("must not eagerly access scheduler_loop")

    app = _TrapApp()
    assert _resolve_app_schedules_service(app) is None

    svc = SchedulesViewService()
    wired_app = SimpleNamespace(schedules_view_service=svc)
    assert _resolve_app_schedules_service(wired_app) is svc


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_serves_schedules_and_coalesces_highest_revision(
    tmp_path: Path,
) -> None:
    db = ScheduledTasksDB(db_path=tmp_path / "schedules_bridge.db")
    sched_svc = SchedulingService(db=db, runtime_source="local")
    view_svc = SchedulesViewService(scheduling_service=sched_svc)
    handler = SchedulesProtocolHostHandler(view_svc)
    snapshot_id = "b" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-bridge-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("schedules-bridge-child", timeout=5.0)

        create_reply = await broker.request(
            "schedules-bridge-child",
            "schedules.command.request",
            {
                "action": "create_reminder",
                "title": "Bridge reminder",
                "schedule_kind": "recurring",
                "cron": "0 9 * * *",
            },
            timeout=5.0,
        )
        created = SchedulesCommandResponse.from_control_message(create_reply)
        assert created.accepted is True
        assert created.snapshot is not None
        assert created.snapshot.active_count == 1

        snap_reply = await broker.request(
            "schedules-bridge-child",
            "schedules.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = SchedulesSnapshotResponse.from_control_message(snap_reply)
        assert snap.snapshot.total_queue_count == 1

        # Out-of-order burst: rev 14 then stale rev 6 -> highest rev 14 wins
        bridge.publish_schedules_changed(
            SchedulesChangedEvent(
                revision=14,
                view="queue",
                active_count=1,
                unread_results_count=0,
                open_conflicts_count=0,
                liveness_state="never_started",
            )
        )
        bridge.publish_schedules_changed(
            SchedulesChangedEvent(
                revision=6,
                view="queue",
                active_count=1,
                unread_results_count=0,
                open_conflicts_count=0,
                liveness_state="never_started",
            )
        )
        await broker.request(
            "schedules-bridge-child", "schedules.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("schedules-bridge-child", timeout=2.0)
        evt = SchedulesChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 14
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_rolls_back_schedules_when_service_unwired() -> None:
    snapshot_id = "c" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-rollback-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_service=None,
    )
    assert adapter is not None
    try:
        assert adapter.schedules_protocol is None
        assert adapter.route_guard.owns_route("schedules") is False
    finally:
        await adapter.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_returns_authority_unavailable_when_schedules_unwired() -> None:
    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-unwired-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_handler=None,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("schedules-unwired-child", timeout=5.0)
        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "schedules-unwired-child",
                "schedules.snapshot.request",
                {"refresh": False},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_serves_schedules_and_pushes_live_changed_events(
    tmp_path: Path,
) -> None:
    db = ScheduledTasksDB(db_path=tmp_path / "schedules_wired.db")
    sched_svc = SchedulingService(db=db, runtime_source="local")
    view_svc = SchedulesViewService(scheduling_service=sched_svc)

    snapshot_id = "e" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-wired-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_service=view_svc,
    )
    assert adapter is not None
    try:
        assert adapter.schedules_protocol is not None
        assert adapter.route_guard.owns_route("schedules") is True

        await adapter.start()
        await broker.wait_connected("schedules-wired-child", timeout=5.0)

        snap_msg = await broker.request(
            "schedules-wired-child",
            "schedules.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = SchedulesSnapshotResponse.from_control_message(snap_msg)
        base_rev = snap.revision

        # Out-of-band mutation on SchedulesViewService pushes schedules.changed automatically.
        await view_svc.create_reminder(
            title="Pushed from app service",
            schedule_kind="recurring",
            cron="0 8 * * *",
            timezone_name="UTC",
        )
        await broker.request(
            "schedules-wired-child", "schedules.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("schedules-wired-child", timeout=2.0)
        evt = SchedulesChangedEvent.from_control_message(evt_msg)
        assert evt.revision > base_rev
        assert evt.active_count == 1
    finally:
        await adapter.close()
        assert adapter._schedules_unsubscribe is None
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_publish_schedules_changed_is_thread_safe_and_start_failure_cleans_up(
    tmp_path: Path,
) -> None:
    import threading

    db = ScheduledTasksDB(db_path=tmp_path / "schedules_thread.db")
    sched_svc = SchedulingService(db=db, runtime_source="local")
    view_svc = SchedulesViewService(scheduling_service=sched_svc)
    handler = SchedulesProtocolHostHandler(view_svc)
    snapshot_id = "f" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("schedules-thread-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("schedules-thread-child", timeout=5.0)

        # Off-loop thread publishes schedules.changed safely via call_soon_threadsafe.
        def _bg() -> None:
            bridge.publish_schedules_changed(
                SchedulesChangedEvent(
                    revision=21,
                    view="queue",
                    active_count=2,
                    unread_results_count=1,
                    open_conflicts_count=0,
                    liveness_state="live",
                )
            )

        t = threading.Thread(target=_bg)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()

        await broker.request(
            "schedules-thread-child", "schedules.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("schedules-thread-child", timeout=2.0)
        evt = SchedulesChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 21
    finally:
        await bridge.close()
        await broker.aclose()

    # Failed start() unsubscribes cleanly without leaking listener.
    bad_env = {
        "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
        "CHATBOOK_CANVAS_CONTROL_PORT": "1",
        "CHATBOOK_CANVAS_CONTROL_CHILD_ID": "bad-child",
        "CHATBOOK_CANVAS_CONTROL_SECRET": "a" * 48,
        "CHATBOOK_CANVAS_CONTROL_VERSION": "3",
        "CHATBOOK_SHELL_FLIPPED_ROUTES": "schedules",
    }
    adapter = AppConsoleShellBridge.from_environment(
        SimpleNamespace(),
        bad_env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        schedules_service=view_svc,
    )
    assert adapter is not None
    with pytest.raises((ControlProtocolError, OSError)):
        await adapter.start()
    assert adapter._schedules_unsubscribe is None
