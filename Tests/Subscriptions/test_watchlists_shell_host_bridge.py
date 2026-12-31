"""Tests for Watchlists host bridge, route guard, and lazy app resolution (TASK-51273)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CanvasControlBroker,
    ControlProtocolError,
)
from tldw_chatbook.Chat.console_shell_host import (
    ConsoleShellRouteGuard,
    _build_demo_watchlists_service,
)
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Notifications.client_notifications_db import ClientNotificationsDB
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService
from tldw_chatbook.Subscriptions.protocol import (
    WatchlistsChangedEvent,
    WatchlistsCommandResponse,
    WatchlistsProtocolHostHandler,
    WatchlistsSnapshotResponse,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Subscriptions.watchlist_scope_service import WatchlistScopeService
from tldw_chatbook.Subscriptions.watchlists_view_service import WatchlistsViewService
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.external_shell_host import (
    AppConsoleShellBridge,
    _resolve_app_watchlists_service,
)


def _make_in_memory_watchlists_service() -> WatchlistsViewService:
    subs_db = SubscriptionsDB(":memory:", "bridge-test")
    notif_db = ClientNotificationsDB(":memory:", "bridge-test")
    local_svc = LocalWatchlistsService(db_factory=lambda: subs_db)
    scope = WatchlistScopeService(local_service=local_svc, server_service=None)
    bundles = WatchlistBundleService(subs_db)
    fixed_now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    return WatchlistsViewService(
        scope,
        bundle_service=bundles,
        notifications_db=notif_db,
        backend="local",
        section="items",
        server_configured=False,
        now_provider=lambda: fixed_now,
        owns_service=True,
    )


def test_route_guard_supports_watchlists_canonical_aliases_and_rollback() -> None:
    guard = ConsoleShellRouteGuard.from_environment(
        {
            "CHATBOOK_SHELL_FLIPPED_ROUTES": (
                "home,acp,plugins,kanban,schedules,workflows,calendar,watchlists_collections,chat,logs"
            )
        }
    )
    for alias in ("watchlists_collections", "watchlists", "subscriptions", "subscription"):
        assert guard.owns_route(alias) is True
    guard.rollback_route("watchlists_collections")
    assert guard.owns_route("watchlists_collections") is False
    assert guard.owns_route("subscriptions") is False
    assert guard.flip_route("subscriptions") is True
    assert guard.owns_route("watchlists_collections") is True


@pytest.mark.asyncio
async def test_resolve_app_watchlists_service_is_lazy_and_never_opens_sqlite() -> None:
    class _TrapApp:
        @property
        def subscriptions_db(self) -> object:
            raise AssertionError("must not eagerly open subscriptions_db")

        @property
        def watchlist_scope_service(self) -> object:
            raise AssertionError("must not eagerly open watchlist_scope_service")

    app = _TrapApp()
    assert _resolve_app_watchlists_service(app) is None

    svc = _make_in_memory_watchlists_service()
    try:
        wired_app = SimpleNamespace(watchlists_view_service=svc)
        assert _resolve_app_watchlists_service(wired_app) is svc
        services_app = SimpleNamespace(services=SimpleNamespace(watchlists_service=svc))
        assert _resolve_app_watchlists_service(services_app) is svc
    finally:
        if svc is not None:
            await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.loopback_network
async def test_logs_shell_host_bridge_dispatches_watchlists_rpcs_and_coalesces_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    svc = _make_in_memory_watchlists_service()
    proto = WatchlistsProtocolHostHandler(svc)
    logs_svc = LogsViewService()

    snap_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snap_id)
    await broker.start()
    try:
        launch = broker.issue_child("watchlists-bridge-child")
        env = dict(launch.environment)
        bridge = LogsShellHostBridge.from_environment(
            env,
            logs_service=logs_svc,
            runtime_snapshot_id=snap_id,
            watchlists_handler=proto.handle_message,
        )
        assert bridge is not None
        await bridge.start()
        await broker.wait_connected("watchlists-bridge-child", timeout=5.0)

        snap_msg = await broker.request(
            "watchlists-bridge-child",
            "watchlists.snapshot.request",
            {"refresh": True},
            timeout=5.0,
        )
        snap = WatchlistsSnapshotResponse.from_message(snap_msg)
        assert snap.backend == "local"
        assert snap.section == "items"

        cmd_msg = await broker.request(
            "watchlists-bridge-child",
            "watchlists.command.request",
            {"action": "create_watchlist", "name": "Bridge List"},
            timeout=5.0,
        )
        cmd_resp = WatchlistsCommandResponse.from_message(cmd_msg)
        assert cmd_resp.accepted is True
        assert cmd_resp.snapshot is not None
        assert cmd_resp.snapshot.watchlists[0].name == "Bridge List"

        # Publish out-of-order burst from a worker thread -> highest revision wins
        def _burst() -> None:
            for rev in (10, 15, 12):
                bridge.publish_watchlists_changed(
                    WatchlistsChangedEvent(
                        revision=rev,
                        backend="local",
                        section="sources",
                        unread_items=1,
                        unread_notifications=2,
                    )
                )

        t = threading.Thread(target=_burst)
        t.start()
        t.join(timeout=5.0)

        seen: list[WatchlistsChangedEvent] = []
        first = WatchlistsChangedEvent.from_message(
            await broker.next_event("watchlists-bridge-child", timeout=5.0)
        )
        seen.append(first)
        if first.revision < 15:
            second = WatchlistsChangedEvent.from_message(
                await broker.next_event("watchlists-bridge-child", timeout=5.0)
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
async def test_app_console_shell_bridge_watchlists_rollback_and_subscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    # 1. Without watchlists_service, route guard rolls back watchlists_collections and RPC returns authority_unavailable
    snap_rb = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snap_rb)
    await broker.start()
    try:
        launch = broker.issue_child("wl-rollback-child")
        env = dict(launch.environment)
        env["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,watchlists_collections,logs"
        app_stub: Any = SimpleNamespace(console_runtime=None)
        app_bridge = AppConsoleShellBridge.from_environment(
            app_stub,
            env,
            logs_service=LogsViewService(),
            runtime_snapshot_id=snap_rb,
            watchlists_service=None,
        )
        assert app_bridge is not None
        assert app_bridge.route_guard.owns_route("watchlists_collections") is False
        await app_bridge.start()
        await broker.wait_connected("wl-rollback-child", timeout=5.0)

        with pytest.raises(ControlProtocolError) as exc_info:
            await broker.request(
                "wl-rollback-child",
                "watchlists.snapshot.request",
                {"refresh": True},
                timeout=5.0,
            )
        assert exc_info.value.code == "authority_unavailable"
        await app_bridge.close()
    finally:
        await broker.aclose()

    # 2. With watchlists_service, mutations automatically publish watchlists.changed and close() unsubscribes
    svc = _make_in_memory_watchlists_service()
    snap_live = "c" * 64
    broker2 = CanvasControlBroker(runtime_snapshot_id=snap_live)
    await broker2.start()
    try:
        launch2 = broker2.issue_child("wl-live-child")
        env2 = dict(launch2.environment)
        env2["CHATBOOK_SHELL_FLIPPED_ROUTES"] = "home,watchlists_collections,logs"
        app_stub2: Any = SimpleNamespace(console_runtime=None)
        app_bridge2 = AppConsoleShellBridge.from_environment(
            app_stub2,
            env2,
            logs_service=LogsViewService(),
            runtime_snapshot_id=snap_live,
            watchlists_service=svc,
        )
        assert app_bridge2 is not None
        assert app_bridge2.route_guard.owns_route("watchlists_collections") is True
        await app_bridge2.start()
        await broker2.wait_connected("wl-live-child", timeout=5.0)

        res = await svc.apply_command("create_watchlist", {"name": "Auto Pushed"})
        assert res.accepted is True
        evt_msg = await broker2.next_event("wl-live-child", timeout=5.0)
        evt = WatchlistsChangedEvent.from_message(evt_msg)
        assert evt.revision == res.snapshot.revision

        await app_bridge2.close()
        assert svc._subscribers == []
    finally:
        await broker2.aclose()
        await svc.aclose()


@pytest.mark.asyncio
async def test_build_demo_watchlists_service_seeds_all_sections_profile_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    svc, proto = await _build_demo_watchlists_service(seed_demo=True)
    try:
        snap = await svc.get_snapshot(refresh=True)
        assert len(snap.watchlists) == 1
        assert len(snap.sources) == 1
        assert len(snap.runs) >= 1
        assert len(snap.items) >= 1
        assert len(snap.notifications) == 1
        assert len(snap.briefings) == 1
        assert "Systems Daily" in snap.selected_briefing_body
        assert proto.service is svc
    finally:
        if svc is not None:
            await svc.aclose()
