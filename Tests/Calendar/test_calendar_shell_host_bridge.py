"""Tests for Calendar host bridge, route guard, and lazy app resolution (TASK-51271)."""

from __future__ import annotations

import threading
from datetime import date
from types import SimpleNamespace

import pytest

from tldw_chatbook.Calendar_Interop.calendar_scope_service import CalendarScopeService
from tldw_chatbook.Calendar_Interop.calendar_workbench_service import (
    CalendarWorkbenchService,
)
from tldw_chatbook.Calendar_Interop.local_calendar_service import LocalCalendarService
from tldw_chatbook.Calendar_Interop.protocol import (
    CalendarChangedEvent,
    CalendarCommandResponse,
    CalendarProtocolHostHandler,
    CalendarSnapshotResponse,
)
from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_calendar_service,
)
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_calendar_service,
)


def _make_in_memory_calendar_service() -> CalendarWorkbenchService:
    local_svc = LocalCalendarService(db_path=":memory:")
    scope = CalendarScopeService(local_service=local_svc, server_service=None)
    day = date(2026, 12, 30)
    return CalendarWorkbenchService(
        scope,
        initial_date=day,
        timezone_name="UTC",
        source_mode="local",
        server_configured=False,
        today_provider=lambda: day,
        owns_service=True,
    )


def test_route_guard_supports_calendar_flip_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {
            "CHATBOOK_SHELL_FLIPPED_ROUTES": (
                "home,acp,plugins,kanban,schedules,workflows,calendar,chat,logs"
            )
        }
    )
    assert guard.owns_route("calendar") is True
    guard.rollback_route("calendar")
    assert guard.owns_route("calendar") is False
    assert guard.flip_route("calendar") is True
    assert guard.owns_route("calendar") is True


@pytest.mark.asyncio
async def test_resolve_app_calendar_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def calendar_scope_service(self) -> object:
            raise AssertionError("must not eagerly open calendar_scope_service")

        @property
        def local_calendar_service(self) -> object:
            raise AssertionError("must not eagerly open local_calendar_service")

    app = _TrapApp()
    assert _resolve_app_calendar_service(app) is None

    svc = _make_in_memory_calendar_service()
    try:
        wired_app = SimpleNamespace(calendar_workbench_service=svc)
        resolved_app = _resolve_app_calendar_service(wired_app)
        assert resolved_app is not None and resolved_app is svc
        services_app = SimpleNamespace(services=SimpleNamespace(calendar_service=svc))
        resolved_services = _resolve_app_calendar_service(services_app)
        assert resolved_services is not None and resolved_services is svc
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_serves_calendar_and_coalesces_highest_revision() -> None:
    view_svc = _make_in_memory_calendar_service()
    handler = CalendarProtocolHostHandler(view_svc)
    snapshot_id = "a" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-bridge-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("calendar-bridge-child", timeout=5.0)

        create_reply = await broker.request(
            "calendar-bridge-child",
            "calendar.command.request",
            {"action": "create_calendar", "name": "Bridge Cal", "timezone": "UTC"},
            timeout=5.0,
        )
        created = CalendarCommandResponse.from_message(create_reply)
        assert created.accepted is True
        assert created.snapshot is not None
        assert len(created.snapshot.calendars) == 1
        assert created.snapshot.calendars[0].name == "Bridge Cal"

        snap_reply = await broker.request(
            "calendar-bridge-child",
            "calendar.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = CalendarSnapshotResponse.from_message(snap_reply)
        assert snap.calendars[0].name == "Bridge Cal"

        # Out-of-order burst: rev 18 then stale rev 7 -> highest rev 18 wins
        bridge.publish_calendar_changed(
            CalendarChangedEvent(
                revision=18,
                view_mode="agenda",
                source_mode="local",
                visible_item_count=2,
            )
        )
        bridge.publish_calendar_changed(
            CalendarChangedEvent(
                revision=7,
                view_mode="agenda",
                source_mode="local",
                visible_item_count=1,
            )
        )
        await broker.request(
            "calendar-bridge-child", "calendar.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("calendar-bridge-child", timeout=2.0)
        evt = CalendarChangedEvent.from_message(evt_msg)
        assert evt.revision == 18
        assert evt.visible_item_count == 2
    finally:
        await bridge.close()
        await broker.aclose()
        await view_svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_returns_authority_unavailable_when_calendar_unwired() -> None:
    snapshot_id = "c" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-unwired-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_handler=None,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("calendar-unwired-child", timeout=5.0)
        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "calendar-unwired-child",
                "calendar.snapshot.request",
                {"refresh": False},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_rolls_back_calendar_when_service_unwired() -> None:
    snapshot_id = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-rollback-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,workflows,calendar,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_service=None,
    )
    assert adapter is not None
    try:
        assert adapter.calendar_protocol is None
        assert adapter.route_guard.owns_route("calendar") is False
    finally:
        await adapter.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_serves_calendar_and_pushes_live_changed_events() -> None:
    view_svc = _make_in_memory_calendar_service()
    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-wired-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,workflows,calendar,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_service=view_svc,
    )
    assert adapter is not None
    try:
        assert adapter.calendar_protocol is not None
        assert adapter.route_guard.owns_route("calendar") is True

        await adapter.start()
        await broker.wait_connected("calendar-wired-child", timeout=5.0)

        snap_msg = await broker.request(
            "calendar-wired-child",
            "calendar.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = CalendarSnapshotResponse.from_message(snap_msg)
        base_rev = snap.revision

        # Out-of-band mutation pushes calendar.changed automatically via subscribe().
        await view_svc.apply_command(
            "create_calendar", {"name": "Pushed Cal", "timezone": "UTC"}
        )
        await broker.request(
            "calendar-wired-child", "calendar.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("calendar-wired-child", timeout=2.0)
        evt = CalendarChangedEvent.from_message(evt_msg)
        assert evt.revision > base_rev
        assert evt.view_mode == "agenda"
        assert evt.source_mode == "local"
    finally:
        await adapter.close()
        assert adapter._calendar_unsubscribe is None
        await broker.aclose()
        await view_svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_publish_calendar_changed_is_thread_safe() -> None:
    view_svc = _make_in_memory_calendar_service()
    handler = CalendarProtocolHostHandler(view_svc)
    snapshot_id = "e" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-thread-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("calendar-thread-child", timeout=5.0)

        def _bg() -> None:
            bridge.publish_calendar_changed(
                CalendarChangedEvent(
                    revision=25,
                    view_mode="month",
                    source_mode="local",
                    visible_item_count=3,
                )
            )

        thread = threading.Thread(target=_bg)
        thread.start()
        thread.join(timeout=2.0)

        await broker.request(
            "calendar-thread-child", "calendar.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("calendar-thread-child", timeout=2.0)
        evt = CalendarChangedEvent.from_message(evt_msg)
        assert evt.revision == 25
        assert evt.view_mode == "month"
        assert evt.visible_item_count == 3
    finally:
        await bridge.close()
        await broker.aclose()
        await view_svc.aclose()


@pytest.mark.asyncio
async def test_build_demo_calendar_service_seeds_and_closes_cleanly() -> None:
    service, _handler = await _build_demo_calendar_service(seed_demo=True)
    try:
        snap = await service.get_snapshot()
        assert len(snap.calendars) == 1
        assert snap.calendars[0].name == "Work"
        assert snap.visible_item_count == 2
        assert snap.selected_item is not None
        assert snap.selected_item.title == "Daily Standup"
        assert snap.selected_item.can_open_link is True
        assert snap.selected_item.open_link_target_route == "schedules"
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_build_demo_calendar_service_closes_on_partial_seed_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed = {"called": False}
    orig_aclose = CalendarWorkbenchService.aclose

    async def _tracked_aclose(self: CalendarWorkbenchService) -> None:
        closed["called"] = True
        await orig_aclose(self)

    async def _boom(
        self: CalendarWorkbenchService, action: str, params: object = None
    ) -> object:
        raise RuntimeError(f"seed boom on {action}")

    monkeypatch.setattr(CalendarWorkbenchService, "aclose", _tracked_aclose)
    monkeypatch.setattr(CalendarWorkbenchService, "apply_command", _boom)

    with pytest.raises(RuntimeError, match="seed boom"):
        await _build_demo_calendar_service(seed_demo=True)
    assert closed["called"] is True


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_unsubscribes_calendar_on_mid_start_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view_svc = _make_in_memory_calendar_service()
    snapshot_id = "f" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("calendar-fail-start-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "calendar,chat,logs"

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        calendar_service=view_svc,
    )
    assert adapter is not None

    counts = {"subscribed": 0, "unsubscribed": 0}
    orig_subscribe = view_svc.subscribe

    def _spy_subscribe(listener: object) -> object:
        counts["subscribed"] += 1
        real_unsub = orig_subscribe(listener)  # type: ignore[arg-type]

        def _spy_unsub() -> None:
            counts["unsubscribed"] += 1
            real_unsub()

        return _spy_unsub

    monkeypatch.setattr(view_svc, "subscribe", _spy_subscribe)

    def _fail_attach(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("publisher attach boom")

    monkeypatch.setattr(adapter._publisher, "attach", _fail_attach)
    try:
        with pytest.raises(RuntimeError, match="publisher attach boom"):
            await adapter.start()
        assert adapter._calendar_unsubscribe is None
        assert counts == {"subscribed": 1, "unsubscribed": 1}
    finally:
        await adapter.close()
        await broker.aclose()
        await view_svc.aclose()
