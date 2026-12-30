"""Tests for Home destination wiring in LogsShellHostBridge, RouteGuard, and AppConsoleShellBridge."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_home_service,
)
from tldw_chatbook.Home.dashboard_state import HomeActiveWorkItem, HomeDashboardInput
from tldw_chatbook.Home.home_view_service import HomeViewService
from tldw_chatbook.Home.protocol import (
    HomeChangedEvent,
    HomeCommandRequest,
    HomeCommandResponse,
    HomeSnapshotRequest,
    HomeSnapshotResponse,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    _build_demo_logs_service,
)
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_home_service,
)


@pytest.mark.unit
def test_route_guard_supports_home_flip_and_rollback() -> None:
    """ADR-385 Rule 5: ConsoleShellRouteGuard tracks 'home' alongside 'chat' and 'logs'."""
    guard = ConsoleShellRouteGuard.from_environment(
        {"CHATBOOK_SHELL_FLIPPED_ROUTES": "HOME, console, logs"}
    )
    assert guard.flipped_routes == frozenset({"home", "chat", "logs"})
    assert guard.owns_route("home") is True
    assert guard.owns_route("HOME") is True
    assert guard.should_suppress_textual_screen_poll("home") is True

    guard.rollback_route("home")
    assert guard.owns_route("home") is False
    assert guard.owns_route("chat") is True

    assert guard.flip_route("home") is True
    assert guard.owns_route("home") is True
    guard.release_all()
    assert guard.flipped_routes == frozenset()


@pytest.mark.unit
def test_resolve_app_home_service_finds_registered_service_or_returns_none() -> None:
    """_resolve_app_home_service returns an app-owned HomeViewService or None."""
    svc = HomeViewService()
    app_with_services = SimpleNamespace(services=SimpleNamespace(home_service=svc))
    assert _resolve_app_home_service(app_with_services) is svc

    app_with_platform = SimpleNamespace(
        services=SimpleNamespace(platform=SimpleNamespace(home_service=svc))
    )
    assert _resolve_app_home_service(app_with_platform) is svc

    app_direct = SimpleNamespace(home_view_service=svc)
    assert _resolve_app_home_service(app_direct) is svc

    app_empty = SimpleNamespace()
    assert _resolve_app_home_service(app_empty) is None


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_logs_shell_host_bridge_serves_home_protocol_and_coalesces_pushes() -> None:
    """LogsShellHostBridge serves home.* RPCs, rejects when unset, and coalesces home.changed."""
    logs_service, _records = _build_demo_logs_service()
    home_service, home_protocol, _holder = _build_demo_home_service(seed_demo=True)
    snapshot_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        # 1. Without home_handler, home.* requests fail cleanly with authority_unavailable.
        launch_no_home = broker.issue_child("bridge-no-home")
        bridge_no_home = LogsShellHostBridge.from_environment(
            dict(launch_no_home.environment),
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
        )
        assert bridge_no_home is not None
        await bridge_no_home.start()
        try:
            await broker.wait_connected("bridge-no-home", timeout=5.0)
            with pytest.raises(ControlProtocolError, match="authority_unavailable"):
                await broker.request(
                    "bridge-no-home",
                    "home.snapshot.request",
                    HomeSnapshotRequest().to_payload(),
                    timeout=5.0,
                )
        finally:
            await bridge_no_home.close()

        # 2. With home_handler, snapshot + commands + coalesced cross-thread pushes succeed.
        launch = broker.issue_child("bridge-with-home")
        bridge = LogsShellHostBridge.from_environment(
            dict(launch.environment),
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            home_handler=home_protocol.handle_message_async,
        )
        assert bridge is not None
        await bridge.start()
        try:
            await broker.wait_connected("bridge-with-home", timeout=5.0)

            snap_msg = await broker.request(
                "bridge-with-home",
                "home.snapshot.request",
                HomeSnapshotRequest(refresh=True).to_payload(),
                timeout=5.0,
            )
            snap = HomeSnapshotResponse.from_control_message(snap_msg)
            assert snap.selected_row_id == "run-approval-1"
            assert snap.pending_approvals == 1

            cmd_msg = await broker.request(
                "bridge-with-home",
                "home.command.request",
                HomeCommandRequest(
                    action="select_row", row_id="run-active-2"
                ).to_payload(),
                timeout=5.0,
            )
            cmd_resp = HomeCommandResponse.from_control_message(cmd_msg)
            assert cmd_resp.accepted is True
            assert cmd_resp.snapshot is not None
            assert cmd_resp.snapshot.selected_row_id == "run-active-2"

            # Coalesced pushes: higher revision supersedes lower queued revision,
            # stale lower revision after higher revision is ignored, and an in-flight
            # send blocks stale lower revisions arriving while the write is awaited.
            bridge.publish_home_changed(
                HomeChangedEvent(
                    revision=8,
                    pending_approvals=1,
                    active_work_count=1,
                    selected_row_id="run-active-2",
                )
            )
            bridge.publish_home_changed(
                HomeChangedEvent(
                    revision=10,
                    pending_approvals=2,
                    active_work_count=3,
                    selected_row_id="run-active-2",
                )
            )
            bridge.publish_home_changed(
                HomeChangedEvent(
                    revision=9,
                    pending_approvals=0,
                    active_work_count=0,
                    selected_row_id="",
                )
            )
            evt_msg = await broker.next_event("bridge-with-home", timeout=5.0)
            evt = HomeChangedEvent.from_control_message(evt_msg)
            assert evt.revision == 10
            assert evt.pending_approvals == 2

            # After rev=10 has already been flushed (pending is None), a late rev=9
            # must still be dropped by _last_sent_home_revision.
            bridge.publish_home_changed(
                HomeChangedEvent(
                    revision=9,
                    pending_approvals=0,
                    active_work_count=0,
                    selected_row_id="",
                )
            )
            def _emit_off_thread() -> None:
                bridge.publish_home_changed(
                    HomeChangedEvent(
                        revision=11,
                        pending_approvals=4,
                        active_work_count=5,
                        selected_row_id="run-approval-1",
                    )
                )

            worker = threading.Thread(target=_emit_off_thread)
            worker.start()
            worker.join(timeout=2.0)
            evt2_msg = await broker.next_event("bridge-with-home", timeout=5.0)
            evt2 = HomeChangedEvent.from_control_message(evt2_msg)
            assert evt2.revision == 11
            assert evt2.pending_approvals == 4

            # Non-HomeChangedEvent rejected up front.
            with pytest.raises(TypeError):
                bridge.publish_home_changed({"revision": 12})  # type: ignore[arg-type]
        finally:
            await bridge.close()

        # Post-close publish_home_changed is a safe no-op.
        bridge.publish_home_changed(
            HomeChangedEvent(
                revision=12,
                pending_approvals=0,
                active_work_count=0,
                selected_row_id="",
            )
        )
    finally:
        await broker.aclose()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_app_console_shell_bridge_wires_home_service() -> None:
    """AppConsoleShellBridge exposes home.* when wired and rolls back 'home' when unset."""
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    home_input = HomeDashboardInput(
        runtime_source="local",
        model_ready=True,
        console_ready=True,
        pending_approval_count=1,
        active_run_count=1,
        active_work_items=(
            HomeActiveWorkItem(
                item_id="app-run-1",
                title="Approve app migration",
                status="approval_required",
                source="Console",
                detail_route="chat",
                updated_at="2026-12-29T11:59:00+00:00",
            ),
        ),
    )
    home_service = HomeViewService(
        read_dashboard_input=lambda: home_input,
        now_fn=lambda: now,
    )
    logs_service, _records = _build_demo_logs_service()
    fake_app = SimpleNamespace(
        console_runtime=None,
        served_canvas_control=None,
        served_canvas_handler=MagicMock(),
    )

    snapshot_id = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        # 1. With home_service=None, "home" is rolled back out of route_guard so Textual
        #    keeps Home ownership and handoff to "home" is never refused.
        launch_unset = broker.issue_child("app-home-unset-1")
        env_unset = dict(launch_unset.environment)
        env_unset["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,console,logs"
        adapter_unset = AppConsoleShellBridge.from_environment(
            fake_app,
            env_unset,
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            home_service=None,
        )
        assert adapter_unset is not None
        assert adapter_unset.home_protocol is None
        assert adapter_unset.route_guard.owns_route("home") is False
        assert adapter_unset.route_guard.owns_route("chat") is True
        await adapter_unset.close()

        # 2. With home_service supplied, snapshot + command + home.changed push all work.
        launch = broker.issue_child("app-home-bridge-1")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,console,logs"
        adapter = AppConsoleShellBridge.from_environment(
            fake_app,
            env,
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            home_service=home_service,
        )
        assert adapter is not None
        assert adapter.home_protocol is not None
        assert adapter.route_guard.owns_route("home") is True
        await adapter.start()
        try:
            await broker.wait_connected("app-home-bridge-1", timeout=5.0)
            snap_msg = await broker.request(
                "app-home-bridge-1",
                "home.snapshot.request",
                {"refresh": True},
                timeout=5.0,
            )
            snap = HomeSnapshotResponse.from_control_message(snap_msg)
            assert snap.selected_row_id == "app-run-1"
            assert snap.pending_approvals == 1

            cmd_msg = await broker.request(
                "app-home-bridge-1",
                "home.command.request",
                HomeCommandRequest(action="activate_primary").to_payload(),
                timeout=5.0,
            )
            cmd_resp = HomeCommandResponse.from_control_message(cmd_msg)
            assert cmd_resp.accepted is True
            assert cmd_resp.navigation is not None
            assert cmd_resp.navigation.target_route == "chat"

            adapter.bridge.publish_home_changed(
                adapter.home_protocol.changed_event_from_snapshot(home_service.snapshot())
            )
            pushed = await broker.next_event("app-home-bridge-1", timeout=5.0)
            evt = HomeChangedEvent.from_control_message(pushed)
            assert evt.pending_approvals == 1
        finally:
            await adapter.close()
    finally:
        await broker.aclose()
