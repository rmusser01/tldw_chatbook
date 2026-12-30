"""Tests for Workflows host bridge, route guard, and lazy app resolution (TASK-51269)."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import ConsoleShellRouteGuard
from tldw_chatbook.DB.Workflows_DB import WorkflowsDB
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_workflows_service,
)
from tldw_chatbook.Workflows.document_service import DocumentService
from tldw_chatbook.Workflows.protocol import (
    WorkflowsChangedEvent,
    WorkflowsCommandResponse,
    WorkflowsProtocolHostHandler,
    WorkflowsSnapshotResponse,
)
from tldw_chatbook.Workflows.workflows_view_service import WorkflowsViewService


def test_route_guard_supports_workflows_flip_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {
            "CHATBOOK_SHELL_FLIPPED_ROUTES": (
                "home,acp,plugins,kanban,schedules,workflows,chat,logs"
            )
        }
    )
    assert guard.owns_route("workflows") is True
    guard.rollback_route("workflows")
    assert guard.owns_route("workflows") is False
    assert guard.flip_route("workflows") is True
    assert guard.owns_route("workflows") is True


def test_resolve_app_workflows_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def workflows_db(self) -> object:
            raise AssertionError("must not eagerly open workflows_db")

        @property
        def workflows_documents(self) -> object:
            raise AssertionError("must not eagerly open workflows_documents")

    app = _TrapApp()
    assert _resolve_app_workflows_service(app) is None

    svc = WorkflowsViewService()
    wired_app = SimpleNamespace(workflows_view_service=svc)
    assert _resolve_app_workflows_service(wired_app) is svc


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_serves_workflows_and_coalesces_highest_revision() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    view_svc = WorkflowsViewService(documents=docs)
    handler = WorkflowsProtocolHostHandler(view_svc)
    snapshot_id = "a" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-bridge-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("workflows-bridge-child", timeout=5.0)

        create_reply = await broker.request(
            "workflows-bridge-child",
            "workflows.command.request",
            {"action": "create_workflow", "name": "Bridge Workflow"},
            timeout=5.0,
        )
        created = WorkflowsCommandResponse.from_control_message(create_reply)
        assert created.accepted is True
        assert created.snapshot is not None
        assert created.snapshot.total_workflows_count == 1

        snap_reply = await broker.request(
            "workflows-bridge-child",
            "workflows.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = WorkflowsSnapshotResponse.from_control_message(snap_reply)
        assert snap.snapshot.workflow_rows[0].name == "Bridge Workflow"

        # Out-of-order burst: rev 18 then stale rev 7 -> highest rev 18 wins
        bridge.publish_workflows_changed(
            WorkflowsChangedEvent(
                revision=18,
                view="library",
                total_workflows_count=1,
                issue_count=0,
                draft_status="clean",
                run_state="idle",
            )
        )
        bridge.publish_workflows_changed(
            WorkflowsChangedEvent(
                revision=7,
                view="library",
                total_workflows_count=1,
                issue_count=0,
                draft_status="clean",
                run_state="idle",
            )
        )
        await broker.request(
            "workflows-bridge-child", "workflows.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("workflows-bridge-child", timeout=2.0)
        evt = WorkflowsChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 18
    finally:
        await bridge.close()
        await broker.aclose()
        await view_svc.aclose()
        db.close()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_rolls_back_workflows_when_service_unwired() -> None:
    snapshot_id = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-rollback-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,workflows,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_service=None,
    )
    assert adapter is not None
    try:
        assert adapter.workflows_protocol is None
        assert adapter.route_guard.owns_route("workflows") is False
    finally:
        await adapter.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_returns_authority_unavailable_when_workflows_unwired() -> None:
    snapshot_id = "c" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-unwired-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_handler=None,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("workflows-unwired-child", timeout=5.0)
        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "workflows-unwired-child",
                "workflows.snapshot.request",
                {"refresh": False},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
    finally:
        await bridge.close()
        await broker.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_serves_workflows_and_pushes_live_changed_events() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    view_svc = WorkflowsViewService(documents=docs)

    snapshot_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-wired-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = (
        "home,acp,plugins,kanban,schedules,workflows,chat,logs"
    )

    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_service=view_svc,
    )
    assert adapter is not None
    try:
        assert adapter.workflows_protocol is not None
        assert adapter.route_guard.owns_route("workflows") is True

        await adapter.start()
        await broker.wait_connected("workflows-wired-child", timeout=5.0)

        snap_msg = await broker.request(
            "workflows-wired-child",
            "workflows.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = WorkflowsSnapshotResponse.from_control_message(snap_msg)
        base_rev = snap.revision

        # Out-of-band mutation pushes workflows.changed automatically.
        await view_svc.create_workflow("Pushed from app service")
        await broker.request(
            "workflows-wired-child", "workflows.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("workflows-wired-child", timeout=2.0)
        evt = WorkflowsChangedEvent.from_control_message(evt_msg)
        assert evt.revision > base_rev
        assert evt.total_workflows_count == 1
    finally:
        await adapter.close()
        assert adapter._workflows_unsubscribe is None
        await broker.aclose()
        await view_svc.aclose()
        db.close()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_publish_workflows_changed_is_thread_safe() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    view_svc = WorkflowsViewService(documents=docs)
    handler = WorkflowsProtocolHostHandler(view_svc)
    snapshot_id = "e" * 64

    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-thread-child")
    bridge = LogsShellHostBridge.from_environment(
        dict(launch.environment),
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_handler=handler.handle_message,
    )
    assert bridge is not None
    try:
        await bridge.start()
        await broker.wait_connected("workflows-thread-child", timeout=5.0)

        def _bg() -> None:
            bridge.publish_workflows_changed(
                WorkflowsChangedEvent(
                    revision=25,
                    view="steps",
                    total_workflows_count=2,
                    issue_count=1,
                    draft_status="dirty",
                    run_state="idle",
                )
            )

        thread = threading.Thread(target=_bg)
        thread.start()
        thread.join(timeout=2.0)

        await broker.request(
            "workflows-thread-child", "workflows.snapshot.request", {}, timeout=5.0
        )
        evt_msg = await broker.next_event("workflows-thread-child", timeout=2.0)
        evt = WorkflowsChangedEvent.from_control_message(evt_msg)
        assert evt.revision == 25
        assert evt.view == "steps"

        # Ascending coalescing burst (26, 30) -> highest rev 30 wins
        bridge.publish_workflows_changed(
            WorkflowsChangedEvent(
                revision=26,
                view="steps",
                total_workflows_count=2,
                issue_count=1,
                draft_status="dirty",
                run_state="idle",
            )
        )
        bridge.publish_workflows_changed(
            WorkflowsChangedEvent(
                revision=30,
                view="steps",
                total_workflows_count=2,
                issue_count=0,
                draft_status="clean",
                run_state="idle",
            )
        )
        await broker.request(
            "workflows-thread-child", "workflows.snapshot.request", {}, timeout=5.0
        )
        evt_msg2 = await broker.next_event("workflows-thread-child", timeout=2.0)
        evt2 = WorkflowsChangedEvent.from_control_message(evt_msg2)
        assert evt2.revision == 30
        assert evt2.draft_status == "clean"
    finally:
        await bridge.close()
        # Post-close publish_workflows_changed must be a clean no-op
        bridge.publish_workflows_changed(
            WorkflowsChangedEvent(
                revision=31,
                view="steps",
                total_workflows_count=2,
                issue_count=0,
                draft_status="clean",
                run_state="idle",
            )
        )
        await broker.aclose()
        await view_svc.aclose()
        db.close()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_start_failure_cleans_up_workflows_subscription() -> None:
    db = WorkflowsDB(Path(":memory:"))
    docs = DocumentService(db)
    view_svc = WorkflowsViewService(documents=docs)

    snapshot_id = "f" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    launch = broker.issue_child("workflows-fail-child")
    env = dict(launch.environment)
    env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "workflows,chat,logs"

    # Trigger mid-start failure AFTER workflows subscription is registered so
    # AppConsoleShellBridge.start()'s except BaseException -> close() path cleans up both
    # the workflows subscription and flipped route ownership.
    fake_app = SimpleNamespace()
    adapter = AppConsoleShellBridge.from_environment(
        fake_app,
        env,
        logs_service=LogsViewService(),
        runtime_snapshot_id=snapshot_id,
        workflows_service=view_svc,
    )
    assert adapter is not None

    def _boom(**_kwargs: object) -> None:
        raise RuntimeError("relay attach failed")

    adapter._publisher.attach = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="relay attach failed"):
            await adapter.start()
        assert adapter._workflows_unsubscribe is None
        assert adapter.route_guard.owns_route("workflows") is False
        assert len(view_svc._listeners) == 0
    finally:
        await adapter.close()
        await broker.aclose()
        await view_svc.aclose()
        db.close()
