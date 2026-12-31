"""Tests for Writing host bridge, route guard, and lazy app resolution (TASK-51275)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_writing_service,
)
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_writing_service,
)
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.protocol import (
    WritingChangedEvent,
    WritingCommandResponse,
    WritingProtocolHostHandler,
    WritingSnapshotResponse,
)
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService
from tldw_chatbook.Writing_Interop.writing_view_service import WritingViewService


def _make_in_memory_writing_service() -> WritingViewService:
    local_svc = LocalWritingService(":memory:")
    scope = WritingScopeService(local_service=local_svc, server_service=None)
    return WritingViewService(
        scope,
        backend="local",
        mode="workbench",
        section="outline",
        server_configured=False,
        owns_service=True,
    )


def test_route_guard_supports_writing_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {
            "CHATBOOK_SHELL_FLIPPED_ROUTES": (
                "home,acp,plugins,kanban,schedules,workflows,calendar,"
                "watchlists_collections,writing,chat,logs"
            )
        }
    )
    assert guard.owns_route("writing") is True
    assert guard.owns_route("WRITING") is True
    guard.rollback_route("writing")
    assert guard.owns_route("writing") is False
    assert guard.flip_route("writing") is True
    assert guard.owns_route("writing") is True


@pytest.mark.asyncio
async def test_resolve_app_writing_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def writing_db(self) -> object:
            raise AssertionError("must not eagerly open writing_db")

        @property
        def writing_scope_service(self) -> object:
            raise AssertionError("must not eagerly open writing_scope_service")

        @property
        def local_writing_service(self) -> object:
            raise AssertionError("must not eagerly open local_writing_service")

    app = _TrapApp()
    assert _resolve_app_writing_service(app) is None

    svc = _make_in_memory_writing_service()
    try:
        wired_app = SimpleNamespace(writing_view_service=svc)
        assert _resolve_app_writing_service(wired_app) is svc
        services_app = SimpleNamespace(services=SimpleNamespace(writing_service=svc))
        assert _resolve_app_writing_service(services_app) is svc
        platform_app = SimpleNamespace(
            services=SimpleNamespace(platform=SimpleNamespace(writing_view_service=svc))
        )
        assert _resolve_app_writing_service(platform_app) is svc
    finally:
        if svc is not None:
            await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_dispatches_writing_rpcs_and_coalesces_changed() -> (
    None
):
    svc = _make_in_memory_writing_service()
    proto = WritingProtocolHostHandler(svc)
    logs_svc = LogsViewService()

    snap_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snap_id)
    await broker.start()
    try:
        launch = broker.issue_child("writing-bridge-child")
        env = dict(launch.environment)
        bridge = LogsShellHostBridge.from_environment(
            env,
            logs_service=logs_svc,
            runtime_snapshot_id=snap_id,
            writing_handler=proto.handle_message_async,
        )
        assert bridge is not None
        await bridge.start()
        await broker.wait_connected("writing-bridge-child", timeout=5.0)

        snap_msg = await broker.request(
            "writing-bridge-child",
            "writing.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = WritingSnapshotResponse.from_control_message(snap_msg)
        assert snap.snapshot.backend == "local"
        assert snap.snapshot.mode == "workbench"
        assert snap.snapshot.section == "outline"

        cmd_msg = await broker.request(
            "writing-bridge-child",
            "writing.command.request",
            {"action": "create_project", "title": "Bridge Chronicle"},
            timeout=5.0,
        )
        cmd_resp = WritingCommandResponse.from_control_message(cmd_msg)
        assert cmd_resp.accepted is True
        assert cmd_resp.snapshot is not None
        assert cmd_resp.snapshot.snapshot.projects[0].title == "Bridge Chronicle"

        # Publish out-of-order burst from a worker thread -> highest revision wins.
        def _burst() -> None:
            for rev in (10, 15, 12):
                bridge.publish_writing_changed(
                    WritingChangedEvent(
                        revision=rev,
                        backend="local",
                        mode="workbench",
                        section="outline",
                        selected_project_id="proj-1",
                        selected_scene_id="sc-1",
                        scene_count=2,
                        total_words=42,
                    )
                )

        worker = threading.Thread(target=_burst)
        worker.start()
        worker.join(timeout=5.0)

        seen: list[WritingChangedEvent] = []
        first = WritingChangedEvent.from_control_message(
            await broker.next_event("writing-bridge-child", timeout=5.0)
        )
        seen.append(first)
        if first.revision < 15:
            second = WritingChangedEvent.from_control_message(
                await broker.next_event("writing-bridge-child", timeout=5.0)
            )
            seen.append(second)
        assert seen[-1].revision == 15
        assert all(
            ev.revision >= prev.revision for prev, ev in zip(seen, seen[1:], strict=False)
        )

        await bridge.close()
    finally:
        await broker.aclose()
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_app_console_shell_bridge_writing_rollback_and_subscription() -> None:
    # 1. Without writing_service, route guard rolls back "writing" and RPC returns authority_unavailable.
    snap_rb = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snap_rb)
    await broker.start()
    try:
        launch = broker.issue_child("writing-rollback-child")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,writing,logs"
        app_stub: Any = SimpleNamespace(console_runtime=None)
        app_bridge = AppConsoleShellBridge.from_environment(
            app_stub,
            env,
            logs_service=LogsViewService(),
            runtime_snapshot_id=snap_rb,
            writing_service=None,
        )
        assert app_bridge is not None
        assert app_bridge.route_guard.owns_route("writing") is False
        await app_bridge.start()
        await broker.wait_connected("writing-rollback-child", timeout=5.0)

        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "writing-rollback-child",
                "writing.snapshot.request",
                {"refresh": True},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
        await app_bridge.close()
    finally:
        await broker.aclose()

    # 2. With writing_service, mutations automatically publish writing.changed and close() unsubscribes.
    svc = _make_in_memory_writing_service()
    snap_live = "c" * 64
    broker2 = CanvasControlBroker(runtime_snapshot_id=snap_live)
    await broker2.start()
    try:
        launch2 = broker2.issue_child("writing-live-child")
        env2 = dict(launch2.environment)
        env2["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,writing,logs"
        app_stub2: Any = SimpleNamespace(console_runtime=None)
        app_bridge2 = AppConsoleShellBridge.from_environment(
            app_stub2,
            env2,
            logs_service=LogsViewService(),
            runtime_snapshot_id=snap_live,
            writing_service=svc,
        )
        assert app_bridge2 is not None
        assert app_bridge2.route_guard.owns_route("writing") is True
        await app_bridge2.start()
        await broker2.wait_connected("writing-live-child", timeout=5.0)

        res = await svc.execute_command("create_project", title="Auto Pushed Novel")
        assert res.accepted is True
        assert res.snapshot is not None
        evt_msg = await broker2.next_event("writing-live-child", timeout=5.0)
        evt = WritingChangedEvent.from_control_message(evt_msg)
        assert evt.revision == res.snapshot.revision
        assert evt.selected_project_id == res.snapshot.selected_project_id

        await app_bridge2.close()
        assert svc._subscribers == []
    finally:
        await broker2.aclose()
        await svc.aclose()


@pytest.mark.asyncio
async def test_build_demo_writing_service_seeds_all_sections_profile_free() -> None:
    svc, proto = await _build_demo_writing_service(seed_demo=True)
    try:
        assert proto.service is svc
        snap = await svc.get_snapshot(force_refresh=True)
        assert len(snap.projects) == 1
        assert snap.projects[0].title == "Starlight Chronicle"
        assert (
            snap.projects[0].subtitle
            == "Deterministic demo novel for live Rust loopback."
        )
        assert len(snap.outline) >= 3
        assert snap.active_scene is not None
        assert snap.active_scene.title == "Opening Beat"
        assert "dark water" in snap.active_scene.body_markdown
        assert len(snap.versions) >= 1
        assert len(snap.trash) >= 1
        assert len(snap.bible_entries) >= 1
        assert snap.overview.total_words > 0
    finally:
        if svc is not None:
            await svc.aclose()
        assert svc.closed is True


@pytest.mark.asyncio
async def test_build_demo_writing_service_closes_cleanly_on_seed_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_instances: list[WritingViewService] = []
    original_aclose = WritingViewService.aclose
    original_execute = WritingViewService.execute_command

    async def _tracked_aclose(self: WritingViewService) -> None:
        closed_instances.append(self)
        await original_aclose(self)

    async def _boom(self: WritingViewService, action: str, **kwargs: Any) -> Any:
        if action == "create_manuscript":
            raise RuntimeError("injected seed failure")
        return await original_execute(self, action, **kwargs)

    monkeypatch.setattr(WritingViewService, "aclose", _tracked_aclose)
    monkeypatch.setattr(WritingViewService, "execute_command", _boom)

    with pytest.raises(RuntimeError, match="injected seed failure"):
        await _build_demo_writing_service(seed_demo=True)

    assert len(closed_instances) == 1
    assert closed_instances[0].closed is True


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_writing_type_error_and_close_cleanup() -> None:
    logs_svc = LogsViewService()
    snap_id = "d" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snap_id)
    await broker.start()
    try:
        launch = broker.issue_child("writing-close-child")
        bridge = LogsShellHostBridge.from_environment(
            dict(launch.environment),
            logs_service=logs_svc,
            runtime_snapshot_id=snap_id,
        )
        assert bridge is not None
        await bridge.start()
        await broker.wait_connected("writing-close-child", timeout=5.0)

        with pytest.raises(TypeError, match="WritingChangedEvent"):
            bridge.publish_writing_changed("not-an-event")  # type: ignore[arg-type]

        bridge.publish_writing_changed(
            WritingChangedEvent(
                revision=5,
                backend="local",
                mode="workbench",
                section="outline",
                selected_project_id="proj-1",
                selected_scene_id="sc-1",
                scene_count=1,
                total_words=10,
            )
        )
        await bridge.close()
        assert bridge._writing_flush_task is None
        assert bridge._pending_writing_changed is None
        assert bridge._last_sent_writing_revision is None
    finally:
        await broker.aclose()
