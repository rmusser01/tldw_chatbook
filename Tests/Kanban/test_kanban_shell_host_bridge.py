"""Tests for Kanban host bridge, route guard, and lazy app resolution (TASK-51265)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
from tldw_chatbook.Kanban_Interop.kanban_view_service import KanbanViewService
from tldw_chatbook.Kanban_Interop.local_kanban_service import LocalKanbanService
from tldw_chatbook.Kanban_Interop.protocol import (
    KanbanChangedEvent,
    KanbanCommandResponse,
    KanbanProtocolHostHandler,
    KanbanSnapshotResponse,
)
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_kanban_service,
)


def test_route_guard_supports_kanban_flip_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {"CHATBOOK_SHELL_FLIPPED_ROUTES": "home,acp,plugins,kanban,chat,logs"}
    )
    assert guard.owns_route("kanban") is True
    guard.rollback_route("kanban")
    assert guard.owns_route("kanban") is False
    assert guard.flip_route("kanban") is True
    assert guard.owns_route("kanban") is True


def test_resolve_app_kanban_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def local_kanban_service(self) -> object:
            raise AssertionError("must not eagerly access local_kanban_service")

        @property
        def kanban_board_catalog(self) -> object:
            raise AssertionError("must not eagerly access kanban_board_catalog")

    app = _TrapApp()
    assert _resolve_app_kanban_service(app) is None

    svc = KanbanViewService()
    wired_app = SimpleNamespace(kanban_view_service=svc)
    assert _resolve_app_kanban_service(wired_app) is svc


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_serves_kanban_and_coalesces_highest_revision(
    tmp_path: Path,
) -> None:
    store = LocalKanbanService(db_path=tmp_path / "kanban_bridge.db")
    kanban_svc = KanbanViewService.from_local_service(store)
    kanban_handler = KanbanProtocolHostHandler(kanban_svc)
    snapshot_id = "b" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("kanban-bridge-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        kanban_handler=kanban_handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("kanban-bridge-child", timeout=5.0)

        boot_reply = await broker.request(
            "kanban-bridge-child",
            "kanban.command.request",
            {"action": "bootstrap_board"},
            timeout=5.0,
        )
        boot = KanbanCommandResponse.from_control_message(boot_reply)
        assert boot.accepted is True
        assert boot.snapshot is not None
        assert boot.snapshot.board_name == "Personal"

        snap_reply = await broker.request(
            "kanban-bridge-child",
            "kanban.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = KanbanSnapshotResponse.from_control_message(snap_reply)
        assert snap.has_board is True

        # Out-of-order burst: rev 12 then stale rev 5 -> highest rev 12 wins
        bridge.publish_kanban_changed(
            KanbanChangedEvent(
                revision=12,
                active_board_key=snap.active_board_key,
                board_count=1,
                column_count=3,
                visible_card_count=0,
                read_only=False,
            )
        )
        bridge.publish_kanban_changed(
            KanbanChangedEvent(
                revision=5,
                active_board_key=snap.active_board_key,
                board_count=1,
                column_count=3,
                visible_card_count=0,
                read_only=False,
            )
        )
        # FIFO request barrier ensures flush task drained onto wire
        await broker.request(
            "kanban-bridge-child", "kanban.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("kanban-bridge-child", timeout=2.0)
        evt = KanbanChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 12
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_rolls_back_kanban_when_service_unwired() -> None:
    snapshot_id = "c" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("kanban-rollback-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,acp,plugins,kanban,chat,logs"

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        kanban_service=None,
    )
    assert adapter is not None
    try:
        assert adapter.kanban_protocol is None
        assert adapter.route_guard.owns_route("kanban") is False
    finally:
        await adapter.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_returns_authority_unavailable_when_kanban_unwired() -> None:
    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("kanban-unwired-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        kanban_handler=None,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("kanban-unwired-child", timeout=5.0)
        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "kanban-unwired-child",
                "kanban.snapshot.request",
                {"refresh": False},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_serves_kanban_and_pushes_live_changed_events(
    tmp_path: Path,
) -> None:
    store = LocalKanbanService(db_path=tmp_path / "kanban_wired.db")
    kanban_svc = KanbanViewService.from_local_service(store)
    await kanban_svc.bootstrap_board()

    snapshot_id = "e" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("kanban-wired-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,acp,plugins,kanban,chat,logs"

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        kanban_service=kanban_svc,
    )
    assert adapter is not None
    try:
        assert adapter.kanban_protocol is not None
        assert adapter.route_guard.owns_route("kanban") is True

        await adapter.start()
        await broker.wait_connected("kanban-wired-child", timeout=5.0)

        snap_msg = await broker.request(
            "kanban-wired-child",
            "kanban.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = KanbanSnapshotResponse.from_control_message(snap_msg)
        assert snap.has_board is True
        assert snap.board_name == "Personal"
        base_rev = snap.revision

        # Out-of-band mutation on KanbanViewService pushes kanban.changed automatically.
        await kanban_svc.create_card(title="Pushed from app service", status="To Do")
        await broker.request(
            "kanban-wired-child", "kanban.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("kanban-wired-child", timeout=2.0)
        evt = KanbanChangedEvent.from_control_message(evt_msg)
        assert evt.revision > base_rev
        assert evt.visible_card_count == 1
    finally:
        await adapter.close()
        assert adapter._kanban_unsubscribe is None
        await broker.aclose()
