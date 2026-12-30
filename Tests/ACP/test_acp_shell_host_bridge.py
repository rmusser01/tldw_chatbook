"""Tests for ACP destination wiring in LogsShellHostBridge, RouteGuard, and AppConsoleShellBridge."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.ACP_Interop.acp_view_service import ACPViewService
from tldw_chatbook.ACP_Interop.protocol import (
    ACPChangedEvent,
    ACPCommandRequest,
    ACPCommandResponse,
    ACPSnapshotRequest,
    ACPSnapshotResponse,
)
from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_acp_service,
)
from tldw_chatbook.Logs.shell_host_bridge import (
    LogsShellHostBridge,
    _build_demo_logs_service,
)
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_acp_service,
)


@pytest.mark.unit
def test_route_guard_supports_acp_flip_and_rollback() -> None:
    """ADR-385 Rule 5: ConsoleShellRouteGuard tracks 'acp' alongside home/chat/logs."""
    guard = ConsoleShellRouteGuard.from_environment(
        {"CHATBOOK_SHELL_FLIPPED_ROUTES": "ACP, home, console, logs"}
    )
    assert guard.flipped_routes == frozenset({"acp", "home", "chat", "logs"})
    assert guard.owns_route("acp") is True
    assert guard.owns_route("ACP") is True
    assert guard.should_suppress_textual_screen_poll("acp") is True

    guard.rollback_route("acp")
    assert guard.owns_route("acp") is False
    assert guard.owns_route("chat") is True

    assert guard.flip_route("acp") is True
    assert guard.owns_route("acp") is True
    guard.release_all()
    assert guard.flipped_routes == frozenset()


@pytest.mark.unit
def test_resolve_app_acp_service_finds_registered_service_or_returns_none() -> None:
    """_resolve_app_acp_service returns an app-owned ACPViewService or None."""
    svc = ACPViewService()
    app_with_services = SimpleNamespace(services=SimpleNamespace(acp_service=svc))
    assert _resolve_app_acp_service(app_with_services) is svc

    app_with_platform = SimpleNamespace(
        services=SimpleNamespace(platform=SimpleNamespace(acp_service=svc))
    )
    assert _resolve_app_acp_service(app_with_platform) is svc

    app_direct = SimpleNamespace(acp_view_service=svc)
    assert _resolve_app_acp_service(app_direct) is svc

    app_empty = SimpleNamespace()
    assert _resolve_app_acp_service(app_empty) is None


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_logs_shell_host_bridge_serves_acp_protocol_and_coalesces_pushes() -> None:
    """LogsShellHostBridge serves acp.* RPCs, rejects when unset, and coalesces acp.changed."""
    logs_service, _records = _build_demo_logs_service()
    acp_service, acp_protocol, _box = _build_demo_acp_service(seed_demo=True)
    snapshot_id = "c" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        # 1. Without acp_handler, acp.* requests fail cleanly with authority_unavailable.
        launch_no_acp = broker.issue_child("bridge-no-acp")
        bridge_no_acp = LogsShellHostBridge.from_environment(
            dict(launch_no_acp.environment),
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
        )
        assert bridge_no_acp is not None
        await bridge_no_acp.start()
        try:
            await broker.wait_connected("bridge-no-acp", timeout=5.0)
            with pytest.raises(ControlProtocolError, match="authority_unavailable"):
                await broker.request(
                    "bridge-no-acp",
                    "acp.snapshot.request",
                    ACPSnapshotRequest().to_payload(),
                    timeout=5.0,
                )
        finally:
            await bridge_no_acp.close()

        # 2. With acp_handler, snapshot + commands + coalesced cross-thread pushes succeed.
        launch = broker.issue_child("bridge-with-acp")
        bridge = LogsShellHostBridge.from_environment(
            dict(launch.environment),
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            acp_handler=acp_protocol.handle_message_async,
        )
        assert bridge is not None
        await bridge.start()
        try:
            await broker.wait_connected("bridge-with-acp", timeout=5.0)

            snap_msg = await broker.request(
                "bridge-with-acp",
                "acp.snapshot.request",
                ACPSnapshotRequest(refresh=True).to_payload(),
                timeout=5.0,
            )
            snap = ACPSnapshotResponse.from_control_message(snap_msg)
            assert snap.process_status == "configured"
            assert snap.launch_available is True

            cmd_msg = await broker.request(
                "bridge-with-acp",
                "acp.command.request",
                ACPCommandRequest(action="launch", title="Bridge Agent").to_payload(),
                timeout=5.0,
            )
            cmd_resp = ACPCommandResponse.from_control_message(cmd_msg)
            assert cmd_resp.accepted is True
            assert cmd_resp.status == "running"
            assert cmd_resp.snapshot is not None
            assert cmd_resp.snapshot.session_display_name == "Bridge Agent"

            # Highest-revision coalescing and post-flush stale revision drop.
            bridge.publish_acp_changed(
                ACPChangedEvent(
                    revision=8,
                    process_status="starting",
                    runtime_configured=True,
                    has_session_payload=False,
                    session_id="",
                )
            )
            bridge.publish_acp_changed(
                ACPChangedEvent(
                    revision=10,
                    process_status="running",
                    runtime_configured=True,
                    has_session_payload=True,
                    session_id="acp-session-001",
                )
            )
            bridge.publish_acp_changed(
                ACPChangedEvent(
                    revision=9,
                    process_status="configured",
                    runtime_configured=True,
                    has_session_payload=False,
                    session_id="",
                )
            )
            evt_msg = await broker.next_event("bridge-with-acp", timeout=5.0)
            evt = ACPChangedEvent.from_control_message(evt_msg)
            assert evt.revision == 10
            assert evt.session_id == "acp-session-001"

            # Late stale revision after rev=10 flushed is dropped by _last_sent_acp_revision.
            bridge.publish_acp_changed(
                ACPChangedEvent(
                    revision=9,
                    process_status="stopped",
                    runtime_configured=True,
                    has_session_payload=False,
                    session_id="",
                )
            )

            def _emit_off_thread() -> None:
                bridge.publish_acp_changed(
                    ACPChangedEvent(
                        revision=11,
                        process_status="stopped",
                        runtime_configured=True,
                        has_session_payload=False,
                        session_id="",
                    )
                )

            worker = threading.Thread(target=_emit_off_thread)
            worker.start()
            worker.join(timeout=2.0)
            evt2_msg = await broker.next_event("bridge-with-acp", timeout=5.0)
            evt2 = ACPChangedEvent.from_control_message(evt2_msg)
            assert evt2.revision == 11
            assert evt2.process_status == "stopped"

            with pytest.raises(TypeError):
                bridge.publish_acp_changed({"revision": 12})  # type: ignore[arg-type]
        finally:
            await bridge.close()

        # Post-close publish_acp_changed is a safe no-op.
        bridge.publish_acp_changed(
            ACPChangedEvent(
                revision=12,
                process_status="stopped",
                runtime_configured=True,
                has_session_payload=False,
                session_id="",
            )
        )
    finally:
        await broker.aclose()


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_app_console_shell_bridge_wires_acp_service_and_rolls_back_when_unset() -> None:
    """AppConsoleShellBridge exposes acp.* when wired and rolls back 'acp' when unset."""
    acp_service, _acp_protocol, _box = _build_demo_acp_service(seed_demo=True)
    logs_service, _records = _build_demo_logs_service()
    fake_app = SimpleNamespace(
        console_runtime=None,
        served_canvas_control=None,
        served_canvas_handler=MagicMock(),
    )

    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        # 1. With acp_service=None, "acp" is rolled back out of route_guard.
        launch_unset = broker.issue_child("app-acp-unset-1")
        env_unset = dict(launch_unset.environment)
        env_unset["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "acp,console,logs"
        adapter_unset = AppConsoleShellBridge.from_environment(
            fake_app,
            env_unset,
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            acp_service=None,
        )
        assert adapter_unset is not None
        assert adapter_unset.acp_protocol is None
        assert adapter_unset.route_guard.owns_route("acp") is False
        assert adapter_unset.route_guard.owns_route("chat") is True
        await adapter_unset.close()

        # 2. With acp_service supplied, snapshot + launch + follow + acp.changed push work.
        launch = broker.issue_child("app-acp-bridge-1")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "acp,console,logs"
        adapter = AppConsoleShellBridge.from_environment(
            fake_app,
            env,
            logs_service=logs_service,
            runtime_snapshot_id=snapshot_id,
            acp_service=acp_service,
        )
        assert adapter is not None
        assert adapter.acp_protocol is not None
        assert adapter.route_guard.owns_route("acp") is True
        await adapter.start()
        try:
            await broker.wait_connected("app-acp-bridge-1", timeout=5.0)
            launch_msg = await broker.request(
                "app-acp-bridge-1",
                "acp.command.request",
                ACPCommandRequest(action="launch", title="App Agent").to_payload(),
                timeout=5.0,
            )
            launch_resp = ACPCommandResponse.from_control_message(launch_msg)
            assert launch_resp.accepted is True

            follow_msg = await broker.request(
                "app-acp-bridge-1",
                "acp.command.request",
                ACPCommandRequest(action="follow_in_console").to_payload(),
                timeout=5.0,
            )
            follow_resp = ACPCommandResponse.from_control_message(follow_msg)
            assert follow_resp.accepted is True
            assert follow_resp.follow_intent is not None
            assert follow_resp.follow_intent.destination == "chat"

            adapter.bridge.publish_acp_changed(
                adapter.acp_protocol.changed_event_from_snapshot(acp_service.snapshot())
            )
            pushed = await broker.next_event("app-acp-bridge-1", timeout=5.0)
            evt = ACPChangedEvent.from_control_message(pushed)
            assert evt.process_status == "running"
            assert evt.has_session_payload is True
        finally:
            await adapter.close()
    finally:
        await broker.aclose()
