"""Host bridge and route-guard tests for Plugins destination (TASK-51263)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import CanvasControlBroker
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_plugins_service,
)
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Plugins.protocol import (
    PluginsChangedEvent,
    PluginsCommandResponse,
    PluginsSnapshotResponse,
)
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_plugins_service,
)


def test_route_guard_supports_plugins_and_lazy_app_resolution_never_starts_plugin_authority():
    guard = ConsoleShellRouteGuard.from_environment(
        {"CHATBOOK_SHELL_FLIPPED_ROUTES": "home,acp,plugins,chat,logs"}
    )
    assert guard.owns_route("plugins") is True
    assert guard.should_suppress_textual_screen_poll("plugins") is True
    guard.rollback_route("plugins")
    assert guard.owns_route("plugins") is False

    # Lazy app probe must NOT touch app.plugin_source_service when plugins_service is unset.
    touched = []

    class LazyApp:
        services = SimpleNamespace(platform=SimpleNamespace())

        @property
        def plugin_source_service(self):
            touched.append("started")
            raise AssertionError("plugin_source_service must not be started eagerly")

    assert _resolve_app_plugins_service(LazyApp()) is None
    assert touched == []


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_logs_shell_host_bridge_serves_plugins_rpcs_and_coalesces_highest_revision():
    snapshot_id = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("plugins-bridge-child")
    plugins_service, plugins_protocol, _box = _build_demo_plugins_service(seed_demo=True)
    bridge = LogsShellHostBridge(
        launch.environment,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        plugins_handler=plugins_protocol.handle_message_async,
    )
    try:
        await bridge.start()
        await broker.wait_connected("plugins-bridge-child", timeout=5.0)

        snap_msg = await broker.request(
            "plugins-bridge-child", "plugins.snapshot.request", {"refresh": True}, timeout=5.0
        )
        snap = PluginsSnapshotResponse.from_control_message(snap_msg)
        assert snap.revision == 1
        assert snap.plugin_rows[0].item_id == "inst-review-001"

        cmd_msg = await broker.request(
            "plugins-bridge-child",
            "plugins.command.request",
            {"action": "select_item", "item_id": "inst-review-001"},
            timeout=5.0,
        )
        cmd = PluginsCommandResponse.from_control_message(cmd_msg)
        assert cmd.accepted is True
        assert cmd.snapshot is not None
        assert cmd.snapshot.selected_item_id == "inst-review-001"

        # Publish out-of-order revisions (5 then stale 3); highest revision 5 must win.
        bridge.publish_plugins_changed(
            PluginsChangedEvent(
                revision=5,
                view="installed",
                workspace_id="workspace-a",
                authority_status="ready",
                row_count=1,
                stale_cache=False,
            )
        )
        bridge.publish_plugins_changed(
            PluginsChangedEvent(
                revision=3,
                view="installed",
                workspace_id="workspace-a",
                authority_status="ready",
                row_count=1,
                stale_cache=False,
            )
        )
        # Deterministic FIFO request barrier before draining coalesced event.
        barrier = await broker.request(
            "plugins-bridge-child", "health.request", {}, timeout=5.0
        )
        assert barrier.message_type == "health.response"

        evt_msg = await broker.next_event("plugins-bridge-child", timeout=2.0)
        assert evt_msg.message_type == "plugins.changed"
        evt = PluginsChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 5
    finally:
        await bridge.close()
        await broker.aclose()


def test_app_console_shell_bridge_rolls_back_plugins_when_unset_and_keeps_when_wired():
    snapshot_id = "c" * 64
    base_env = {
        "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
        "CHATBOOK_CANVAS_CONTROL_PORT": "54321",
        "CHATBOOK_CANVAS_CONTROL_CHILD_ID": "plugins-guard-child",
        "CHATBOOK_CANVAS_CONTROL_SECRET": "s" * 48,
        "CHATBOOK_CANVAS_CONTROL_VERSION": "3",
        "CHATBOOK_SHELL_FLIPPED_ROUTES": "home,acp,plugins,chat,logs",
    }

    # Without plugins_service: "plugins" route must roll back cleanly.
    guard_unset = ConsoleShellRouteGuard.from_environment(base_env)
    adapter_unset = AppConsoleShellBridge.from_environment(
        SimpleNamespace(),
        dict(base_env),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        route_guard=guard_unset,
    )
    assert adapter_unset is not None
    assert adapter_unset.plugins_protocol is None
    assert guard_unset.owns_route("plugins") is False
    assert guard_unset.owns_route("chat") is True

    # With plugins_service wired: "plugins" route stays owned by shell.
    plugins_service, _proto, _box = _build_demo_plugins_service(seed_demo=True)
    guard_wired = ConsoleShellRouteGuard.from_environment(base_env)
    adapter_wired = AppConsoleShellBridge.from_environment(
        SimpleNamespace(),
        dict(base_env),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        plugins_service=plugins_service,
        route_guard=guard_wired,
    )
    assert adapter_wired is not None
    assert adapter_wired.plugins_protocol is not None
    assert guard_wired.owns_route("plugins") is True
