"""Tests for app-free WatchlistsViewService and strict v3 watchlists.* protocol (TASK-51272)."""

from __future__ import annotations

import ast
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Notifications.client_notifications_db import ClientNotificationsDB
from tldw_chatbook.Subscriptions.local_watchlists_service import LocalWatchlistsService
from tldw_chatbook.Subscriptions.protocol import (
    WatchlistsChangedEvent,
    WatchlistsCommandRequest,
    WatchlistsCommandResponse,
    WatchlistsProtocolHostHandler,
    WatchlistsSnapshotRequest,
    WatchlistsSnapshotResponse,
)
from tldw_chatbook.Subscriptions.watchlist_bundle_service import WatchlistBundleService
from tldw_chatbook.Subscriptions.watchlist_scope_service import WatchlistScopeService
from tldw_chatbook.Subscriptions.watchlists_view_service import (
    WatchlistAlertRuleRowView,
    WatchlistBriefingRowView,
    WatchlistBundleRowView,
    WatchlistNotificationRowView,
    WatchlistRunDetailView,
    WatchlistRunRowView,
    WatchlistsCapabilitiesView,
    WatchlistsChangeNotification,
    WatchlistsFilterStateView,
    WatchlistsOverviewView,
    WatchlistsServiceClosedError,
    WatchlistsViewService,
    WatchlistsViewSnapshot,
    _clean_line,
    _sanitize_error_message,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "watchlists"


def _build_local_watchlists_service() -> tuple[
    WatchlistsViewService,
    SubscriptionsDB,
    ClientNotificationsDB,
]:
    subs_db = SubscriptionsDB(":memory:", "test")
    notif_db = ClientNotificationsDB(":memory:", "test")

    def _fake_executor(ctx: Any) -> dict[str, Any]:
        return {
            "items": [
                {
                    "title": "Executed Check Article",
                    "url": "https://example.test/check-article",
                    "content": "Freshly fetched body text",
                    "content_hash": "hash-check-article-1",
                    "author": "Bot",
                }
            ],
            "stats": {"items_found": 1, "items_ingested": 1},
        }

    local_svc = LocalWatchlistsService(
        db_factory=lambda: subs_db,
        run_executor=_fake_executor,
    )
    scope = WatchlistScopeService(local_service=local_svc, server_service=None)
    bundles = WatchlistBundleService(subs_db)
    fixed_now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    view_svc = WatchlistsViewService(
        scope,
        bundle_service=bundles,
        notifications_db=notif_db,
        backend="local",
        section="items",
        server_configured=False,
        now_provider=lambda: fixed_now,
        owns_service=True,
    )
    return view_svc, subs_db, notif_db


def test_watchlists_view_service_and_protocol_are_textual_and_ui_free() -> None:
    for rel in (
        "tldw_chatbook/Subscriptions/watchlists_view_service.py",
        "tldw_chatbook/Subscriptions/protocol.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("textual"), f"{rel} imports textual"
                    assert not alias.name.startswith("tldw_chatbook.UI"), f"{rel} imports UI"
                    assert not alias.name.startswith("tldw_chatbook.Widgets"), f"{rel} imports Widgets"
                    assert not alias.name.startswith("tldw_chatbook.app"), f"{rel} imports app"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("textual"), f"{rel} imports textual"
                assert not mod.startswith("tldw_chatbook.UI"), f"{rel} imports UI"
                assert not mod.startswith("tldw_chatbook.Widgets"), f"{rel} imports Widgets"
                assert not mod.startswith("tldw_chatbook.app"), f"{rel} imports app"


def test_error_sanitization_redacts_paths_userinfo_tokens_sql_and_tracebacks() -> None:
    raw = (
        "Fetch failed for https://alice:p@ssw0rd@feeds.example.test/rss?api_key=k_99&token=t_88 "
        "Authorization: Bearer tok_12345 X-Api-Key: xk_77 password=pw_66 "
        "at /Users/dev/secret.db /Library/App/k.pem /app/cfg.toml and ~/private/key"
    )
    clean = _sanitize_error_message(raw)
    for secret in ("p@ssw0rd", "ssw0rd", "k_99", "t_88", "tok_12345", "xk_77", "pw_66", "/Users/dev", "/Library/App", "/app/cfg", "~/private"):
        assert secret not in clean, f"leaked {secret!r} in {clean!r}"
    assert "<redacted>" in clean
    assert "<path>" in clean

    # Multi-line single-line sanitization converts newlines into spaces (no word smashing)
    assert _clean_line("line1\nline2") == "line1 line2"

    # Tracebacks and raw SQLite / SQL errors are collapsed
    tb = "Request failed\nTraceback (most recent call last):\n  File \"/Users/dev/a.py\", line 10\nRuntimeError: boom"
    tb_clean = _sanitize_error_message(tb)
    assert "Traceback" not in tb_clean
    assert "/Users/dev" not in tb_clean
    assert "Request failed" in tb_clean

    assert _sanitize_error_message(sqlite3.IntegrityError("FOREIGN KEY constraint failed")) == "Storage operation failed."
    assert _sanitize_error_message("SELECT * FROM subscriptions WHERE id=1") == "Storage operation failed."
    assert _sanitize_error_message("UPDATE watchlists SET name = 'x'") == "Storage operation failed."
    # Benign English phrases containing "update" or "select" pass through intact
    assert _sanitize_error_message("At least one field to update is required.") == "At least one field to update is required."
    assert _sanitize_error_message("Select a valid source.") == "Select a valid source."


@pytest.mark.asyncio
async def test_watchlists_service_end_to_end_sections_crud_notifications_briefings_and_aclose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    svc, subs_db, notif_db = _build_local_watchlists_service()
    seen_revs: list[int] = []

    def _bad_sub(_note: Any) -> None:
        raise RuntimeError("subscriber fault")

    unsub_bad = svc.subscribe(_bad_sub)
    unsub_good = svc.subscribe(lambda note: seen_revs.append(note.revision))

    try:
        snap0 = await svc.get_snapshot()
        assert snap0.revision == 1
        assert snap0.backend == "local"
        assert snap0.section == "items"
        assert snap0.overview.total_sources == 0

        # 1. Create watchlist bundle & source & assign membership
        res_wl = await svc.apply_command(
            "create_watchlist",
            {"name": "Systems", "description": "Rust and OS feeds"},
        )
        assert res_wl.accepted
        assert len(res_wl.snapshot.watchlists) == 1
        wl_id = res_wl.snapshot.watchlists[0].watchlist_id

        res_src = await svc.apply_command(
            "create_source",
            {
                "name": "Systems Weekly",
                "url": "https://example.test/feed.xml",
                "source_type": "rss",
                "tags": ["rust", "systems"],
                "watchlist_id": wl_id,
            },
        )
        assert res_src.accepted
        assert len(res_src.snapshot.sources) == 1
        src_row = res_src.snapshot.sources[0]
        assert src_row.source_id is not None
        assert wl_id in src_row.watchlist_ids

        # Update source & trigger check_now
        res_upd = await svc.apply_command(
            "update_source",
            {"source_id": src_row.item_id, "name": "Systems Weekly Pro"},
        )
        assert res_upd.accepted
        assert res_upd.snapshot.sources[0].name == "Systems Weekly Pro"

        res_chk = await svc.apply_command(
            "check_source_now", {"source_id": src_row.item_id}
        )
        assert res_chk.accepted
        assert len(res_chk.snapshot.runs) >= 1
        assert len(res_chk.snapshot.items) >= 1

        # 2. Reader item operations: status, star, mark_all_read + undo
        first_item = res_chk.snapshot.items[0]
        res_star = await svc.apply_command(
            "toggle_item_star", {"item_id": first_item.item_id, "flagged": True}
        )
        assert res_star.accepted
        assert res_star.snapshot.items[0].is_flagged is True

        res_mar = await svc.apply_command("mark_all_read")
        assert res_mar.accepted
        assert res_mar.snapshot.overview.can_undo_mark_all_read is True
        assert res_mar.snapshot.items[0].status == "reviewed"

        res_undo = await svc.apply_command("undo_mark_all_read")
        assert res_undo.accepted
        assert res_undo.snapshot.overview.can_undo_mark_all_read is False
        assert res_undo.snapshot.items[0].status == "new"

        res_status = await svc.apply_command(
            "set_item_status", {"item_id": first_item.item_id, "status": "ingested"}
        )
        assert res_status.accepted
        assert res_status.snapshot.items[0].status == "ingested"

        # Scopes & filters
        res_scope = await svc.apply_command(
            "select_scope", {"scope_kind": "watchlist", "watchlist_id": wl_id}
        )
        assert res_scope.accepted
        assert res_scope.snapshot.filters.scope_kind == "watchlist"
        assert res_scope.snapshot.filters.watchlist_id == wl_id

        res_flt = await svc.apply_command(
            "set_filter", {"query": "Executed", "item_status": "ingested"}
        )
        assert res_flt.accepted
        assert len(res_flt.snapshot.items) == 1

        res_clr = await svc.apply_command("clear_filters")
        assert res_clr.accepted
        assert res_clr.snapshot.filters.scope_kind == "all"

        # 3. Alert rule CRUD + toggle
        res_rule = await svc.apply_command(
            "create_rule",
            {
                "name": "Failure Alert",
                "condition_type": "run_failed",
                "severity": "warning",
                "job_id": src_row.source_id,
            },
        )
        assert res_rule.accepted
        assert len(res_rule.snapshot.rules) == 1
        rule_item_id = res_rule.snapshot.rules[0].item_id

        res_tog = await svc.apply_command(
            "toggle_rule", {"rule_id": rule_item_id, "enabled": False}
        )
        assert res_tog.accepted
        assert res_tog.snapshot.rules[0].enabled is False

        res_del_rule = await svc.apply_command("delete_rule", {"rule_id": rule_item_id})
        assert res_del_rule.accepted
        assert len(res_del_rule.snapshot.rules) == 0

        # 4. Notifications read & dismiss
        inserted = notif_db.insert_notification(
            title="Watchlist Alert",
            message="Source check completed",
            category="watchlists",
            severity="info",
            source_backend="local",
        )
        nid = int(inserted["id"])
        snap_n = await svc.get_snapshot(refresh=True)
        assert len(snap_n.notifications) == 1
        assert snap_n.overview.unread_notifications == 1

        res_read = await svc.apply_command(
            "mark_notification_read", {"notification_id": nid, "is_read": True}
        )
        assert res_read.accepted
        assert res_read.snapshot.overview.unread_notifications == 0

        res_dis = await svc.apply_command(
            "dismiss_notification", {"notification_id": nid}
        )
        assert res_dis.accepted
        assert len(res_dis.snapshot.notifications) == 0

        # 5. Briefings / Artifacts + apply_nav_context
        bid = subs_db.insert_briefing(wl_id, status="complete")
        subs_db.update_briefing(
            bid, body_markdown="# Systems Daily\nSummary body line."
        )
        res_nav = await svc.apply_command(
            "apply_nav_context", {"section": "artifacts", "briefing_id": bid}
        )
        assert res_nav.accepted
        assert res_nav.snapshot.section == "artifacts"
        assert res_nav.snapshot.selected_briefing_id == bid
        assert "Systems Daily" in res_nav.snapshot.selected_briefing_body

        # 6. Rename & remove membership & delete watchlist + delete source
        res_ren = await svc.apply_command(
            "rename_watchlist", {"watchlist_id": wl_id, "name": "Systems Core"}
        )
        assert res_ren.accepted
        assert res_ren.snapshot.watchlists[0].name == "Systems Core"

        res_unassign = await svc.apply_command(
            "assign_source_watchlist",
            {"watchlist_id": wl_id, "source_id": src_row.item_id, "assigned": False},
        )
        assert res_unassign.accepted
        assert res_unassign.snapshot.sources[0].watchlist_ids == ()

        res_del_wl = await svc.apply_command(
            "delete_watchlist", {"watchlist_id": wl_id}
        )
        assert res_del_wl.accepted
        assert len(res_del_wl.snapshot.watchlists) == 0

        res_del_src = await svc.apply_command(
            "delete_source", {"source_id": src_row.item_id}
        )
        assert res_del_src.accepted
        assert len(res_del_src.snapshot.sources) == 0

        # Server backend unavailable -> declined cleanly
        res_srv = await svc.apply_command("switch_backend", {"backend": "server"})
        assert res_srv.accepted is False
        assert res_srv.status == "declined"

        assert len(seen_revs) >= 10
        assert seen_revs == sorted(seen_revs)
    finally:
        unsub_bad()
        unsub_good()
        await svc.aclose()

    # Post-aclose enforcement
    with pytest.raises(WatchlistsServiceClosedError, match="closed"):
        await svc.get_snapshot()
    with pytest.raises(WatchlistsServiceClosedError, match="closed"):
        await svc.apply_command("refresh")
    # Post-close subscribe does not leak
    unsub_closed = svc.subscribe(lambda _note: None)
    assert svc._subscribers == []
    unsub_closed()


@pytest.mark.asyncio
async def test_watchlists_protocol_host_handler_and_framing() -> None:
    svc, _subs_db, _notif_db = _build_local_watchlists_service()
    handler = WatchlistsProtocolHostHandler(svc)
    try:
        snap_req = WatchlistsSnapshotRequest(refresh=True).to_message("wl-s1", 5000)
        decoded_req = decode_control_frame(encode_control_frame(snap_req)[4:])
        snap_reply = await handler.handle_message(decoded_req)
        snap = WatchlistsSnapshotResponse.from_message(
            decode_control_frame(encode_control_frame(snap_reply)[4:])
        )
        assert snap.schema_version == 1
        assert snap.backend == "local"

        cmd_req = WatchlistsCommandRequest(
            action="create_watchlist", params={"name": "Infra"}
        ).to_message("wl-c1", 5000)
        cmd_reply = await handler.handle_message(
            decode_control_frame(encode_control_frame(cmd_req)[4:])
        )
        cmd_resp = WatchlistsCommandResponse.from_message(
            decode_control_frame(encode_control_frame(cmd_reply)[4:])
        )
        assert cmd_resp.accepted is True
        assert cmd_resp.snapshot is not None
        assert cmd_resp.snapshot.watchlists[0].name == "Infra"

        with pytest.raises(ControlProtocolError) as exc_info:
            await handler.handle_message(
                ControlMessage(
                    CONTROL_PROTOCOL_VERSION, "health.request", "h1", None, {}
                )
            )
        assert exc_info.value.code == "unexpected_message_type"
    finally:
        await svc.aclose()


def test_watchlists_golden_fixtures_positive_and_negative() -> None:
    snap_req_raw = json.loads(
        (FIXTURES_DIR / "watchlists_snapshot_request.json").read_text(encoding="utf-8")
    )
    snap_req = WatchlistsSnapshotRequest.from_message(
        ControlMessage(
            snap_req_raw["version"],
            snap_req_raw["type"],
            snap_req_raw["request_id"],
            snap_req_raw["deadline_ms"],
            snap_req_raw["payload"],
        )
    )
    assert snap_req.refresh is True

    snap_resp_raw = json.loads(
        (FIXTURES_DIR / "watchlists_snapshot_response.json").read_text(encoding="utf-8")
    )
    snap_resp = WatchlistsSnapshotResponse.from_message(
        ControlMessage(
            snap_resp_raw["version"],
            snap_resp_raw["type"],
            snap_resp_raw["request_id"],
            snap_resp_raw["deadline_ms"],
            snap_resp_raw["payload"],
        )
    )
    assert snap_resp.backend == "local"
    assert snap_resp.items[0].title == "Zero-Copy IPC in Rust"
    assert snap_resp.to_payload() == snap_resp_raw["payload"]

    cmd_req_raw = json.loads(
        (FIXTURES_DIR / "watchlists_command_request.json").read_text(encoding="utf-8")
    )
    cmd_req = WatchlistsCommandRequest.from_message(
        ControlMessage(
            cmd_req_raw["version"],
            cmd_req_raw["type"],
            cmd_req_raw["request_id"],
            cmd_req_raw["deadline_ms"],
            cmd_req_raw["payload"],
        )
    )
    assert cmd_req.action == "set_item_status"
    assert cmd_req.to_payload() == cmd_req_raw["payload"]

    cmd_resp_raw = json.loads(
        (FIXTURES_DIR / "watchlists_command_response.json").read_text(encoding="utf-8")
    )
    cmd_resp = WatchlistsCommandResponse.from_message(
        ControlMessage(
            cmd_resp_raw["version"],
            cmd_resp_raw["type"],
            cmd_resp_raw["request_id"],
            cmd_resp_raw["deadline_ms"],
            cmd_resp_raw["payload"],
        )
    )
    assert cmd_resp.accepted is True
    assert cmd_resp.to_payload() == cmd_resp_raw["payload"]

    chg_raw = json.loads(
        (FIXTURES_DIR / "watchlists_changed.json").read_text(encoding="utf-8")
    )
    chg = WatchlistsChangedEvent.from_message(
        ControlMessage(
            chg_raw["version"],
            chg_raw["type"],
            chg_raw["request_id"],
            chg_raw["deadline_ms"],
            chg_raw["payload"],
        )
    )
    assert chg.revision == 7
    assert chg.to_payload() == chg_raw["payload"]

    invalid_doc = json.loads(
        (FIXTURES_DIR / "watchlists_invalid_messages.json").read_text(encoding="utf-8")
    )
    cases = invalid_doc["cases"]
    assert len(cases) >= 30
    for case in cases:
        kind = case["kind"]
        expected = case["expected_error"]
        raw = case["message"]
        with pytest.raises(ControlProtocolError) as exc_info:
            msg = ControlMessage(
                raw["version"],
                raw["type"],
                raw["request_id"],
                raw["deadline_ms"],
                raw["payload"],
            )
            if kind == "snapshot_request":
                WatchlistsSnapshotRequest.from_message(msg)
            elif kind == "snapshot_response":
                WatchlistsSnapshotResponse.from_message(msg)
            elif kind == "command_request":
                WatchlistsCommandRequest.from_message(msg)
            elif kind == "command_response":
                WatchlistsCommandResponse.from_message(msg)
            elif kind == "changed":
                WatchlistsChangedEvent.from_message(msg)
            else:
                raise AssertionError(f"unexpected kind: {kind}")
        assert exc_info.value.code == expected, f"case {case['name']} failed"


class _FakeServerWatchlistsService:
    """Minimal server backend stub matching ServerWatchlistsService's surface (no cancel_run)."""

    def __init__(self) -> None:
        self.sources = [
            {
                "id": "server:watchlist_source:77",
                "source_id": 77,
                "name": "Server Feed",
                "url": "https://server.example.test/rss",
                "source_type": "rss",
                "active": True,
                "paused": False,
                "status_summary": "active",
                "tags": ["cloud"],
                "description": "Remote feed",
            }
        ]
        self.runs = [
            {
                "id": "server:watchlist_run:901",
                "run_id": "901",
                "source_id": 77,
                "source_title": "Server Feed",
                "status": "running",
                "error_msg": "Warn https://bob:p@ss@host/rss token=abc123",
            }
        ]
        self.rules: list[dict[str, Any]] = []

    async def list_sources(self, *, limit: int = 100, offset: int = 0, **_kw: Any) -> list[dict[str, Any]]:
        return self.sources[offset : offset + limit]

    async def list_runs(self, *, limit: int = 100, offset: int = 0, **_kw: Any) -> list[dict[str, Any]]:
        return self.runs[offset : offset + limit]

    async def get_run_detail(self, run_id: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "log_text": "line1 Bearer secret_tok_99\nline2 /Users/bob/key.pem",
            "truncated": False,
        }

    async def list_alert_rules(self, **_kw: Any) -> list[dict[str, Any]]:
        return list(self.rules)


@pytest.mark.asyncio
async def test_watchlists_server_backend_switching_capabilities_and_state_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    subs_db = SubscriptionsDB(":memory:", "test")
    local_svc = LocalWatchlistsService(db_factory=lambda: subs_db)
    server_svc = _FakeServerWatchlistsService()
    scope = WatchlistScopeService(local_service=local_svc, server_service=server_svc)
    bundles = WatchlistBundleService(subs_db)

    # 1. Unconfigured server blocks switching in both switch_backend and apply_nav_context
    svc_unconf = WatchlistsViewService(
        scope,
        bundle_service=bundles,
        backend="local",
        server_configured=False,
        owns_service=False,
    )
    snap_u = await svc_unconf.get_snapshot()
    assert snap_u.capabilities.server_available is True
    assert snap_u.capabilities.can_switch_backend is False
    res_decl = await svc_unconf.apply_command("switch_backend", {"backend": "server"})
    assert res_decl.accepted is False
    assert res_decl.status == "declined"
    res_nav_u = await svc_unconf.apply_command("apply_nav_context", {"backend": "server"})
    assert res_nav_u.snapshot.backend == "local"
    await svc_unconf.aclose()

    # 2. Configured server allows switching, resets local-only state, and declines server-unsupported commands
    svc = WatchlistsViewService(
        scope,
        bundle_service=bundles,
        backend="local",
        server_configured=True,
        owns_service=True,
    )
    try:
        svc._last_mark_all_read_ids = (1, 2)
        await svc.apply_command("set_filter", {"query": "local-only"})

        res_sw = await svc.apply_command("switch_backend", {"backend": "server"})
        assert res_sw.accepted is True
        assert res_sw.snapshot.backend == "server"
        assert res_sw.snapshot.filters.query == ""
        assert res_sw.snapshot.overview.can_undo_mark_all_read is False
        assert res_sw.snapshot.capabilities.can_switch_backend is True
        assert len(res_sw.snapshot.runs) == 1
        assert res_sw.snapshot.runs[0].can_cancel is False
        # Non-failed run error_msg and log_text are redacted
        assert "p@ss" not in res_sw.snapshot.runs[0].error_msg
        assert "abc123" not in res_sw.snapshot.runs[0].error_msg
        assert res_sw.snapshot.selected_run_detail is not None
        assert "secret_tok_99" not in res_sw.snapshot.selected_run_detail.log_text
        assert "/Users/bob" not in res_sw.snapshot.selected_run_detail.log_text
        assert "\n" in res_sw.snapshot.selected_run_detail.log_text

        # Server check_source_now and cancel_run decline cleanly instead of crashing
        res_chk = await svc.apply_command(
            "check_source_now", {"source_id": "server:watchlist_source:77"}
        )
        assert res_chk.accepted is False
        assert res_chk.status == "declined"

        res_can = await svc.apply_command(
            "cancel_run", {"run_id": "server:watchlist_run:901"}
        )
        assert res_can.accepted is False
        assert res_can.status == "declined"

        # Switching back to local via apply_nav_context works even if server_configured flips false
        svc._server_configured = False
        snap_srv = await svc.get_snapshot(refresh=True)
        assert snap_srv.capabilities.can_switch_backend is True
        res_back = await svc.apply_command("apply_nav_context", {"backend": "local"})
        assert res_back.snapshot.backend == "local"
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_watchlists_partial_failure_truncation_and_unread_notifications_sql_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    svc, subs_db, notif_db = _build_local_watchlists_service()
    try:
        # Insert 2 older unread notifications, then 105 newer read notifications
        for idx in range(2):
            notif_db.insert_notification(
                title=f"Unread {idx}",
                message="Important",
                category="watchlists",
                severity="warning",
                source_backend="local",
            )
        for idx in range(105):
            row = notif_db.insert_notification(
                title=f"Read {idx}",
                message="Old",
                category="watchlists",
                severity="info",
                source_backend="local",
            )
            notif_db.mark_read(int(row["id"]), is_read=True)

        # Unfiltered snapshot sees truncation (>100 rows) AND exact unread count == 2
        snap_all = await svc.get_snapshot(refresh=True)
        assert snap_all.truncated is True
        assert snap_all.overview.unread_notifications == 2

        # Filtering unread_notifications_only pushes is_read=False into SQL so both older unread rows appear
        res_flt = await svc.apply_command(
            "set_filter", {"unread_notifications_only": True}
        )
        assert res_flt.accepted is True
        assert len(res_flt.snapshot.notifications) == 2
        assert all(not n.is_read for n in res_flt.snapshot.notifications)
        assert res_flt.snapshot.overview.unread_notifications == 2

        # Partial failure resilience: one failing section sets partial=True + sanitized warning
        async def _boom_runs(**_kw: Any) -> list[dict[str, Any]]:
            raise RuntimeError("Runs DB failed at /Users/dev/runs.db Bearer secret_run_tok")

        monkeypatch.setattr(svc._scope, "list_runs", _boom_runs)
        snap_partial = await svc.get_snapshot(refresh=True)
        assert snap_partial.partial is True
        assert any("Runs load failed" in w for w in snap_partial.warnings)
        assert all("secret_run_tok" not in w and "/Users/dev" not in w for w in snap_partial.warnings)
        assert len(snap_partial.notifications) == 2
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_watchlists_remaining_commands_validation_and_boundary_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tldw_chatbook.DB.Subscriptions_DB.get_cli_setting",
        lambda _section, _key, default=None: default,
    )
    svc, subs_db, notif_db = _build_local_watchlists_service()
    try:
        # Seed two sources and a briefing/notification for movement & selection tests
        r1 = await svc.apply_command(
            "create_source",
            {"name": "Alpha", "url": "https://a.example.test/rss", "source_type": "rss"},
        )
        r2 = await svc.apply_command(
            "create_source",
            {"name": "Beta", "url": "https://b.example.test/rss", "source_type": "rss"},
        )
        assert r1.accepted and r2.accepted
        src1 = r1.snapshot.sources[0]

        # set_section + refresh + move_selection + boundary no-op (no revision bump!)
        res_sec = await svc.apply_command("set_section", {"section": "sources"})
        assert res_sec.accepted and res_sec.snapshot.section == "sources"

        res_ref = await svc.apply_command("refresh")
        assert res_ref.accepted

        res_sel1 = await svc.apply_command("select_row", {"row_id": src1.item_id})
        assert res_sel1.accepted
        rev_at_top = res_sel1.snapshot.revision
        res_up_noop = await svc.apply_command("move_selection", {"direction": "up"})
        assert res_up_noop.accepted
        assert res_up_noop.snapshot.revision == rev_at_top

        res_down = await svc.apply_command("move_selection", {"direction": "down"})
        assert res_down.accepted
        assert res_down.snapshot.revision == rev_at_top + 1
        assert res_down.snapshot.selected_source_id != src1.item_id

        # select_row with namespaced notification ID
        n_ins = notif_db.insert_notification(
            title="Ping", message="Hi", category="watchlists", severity="info", source_backend="local"
        )
        nid = int(n_ins["id"])
        await svc.apply_command("set_section", {"section": "notifications"})
        res_nsel = await svc.apply_command("select_row", {"row_id": f"local:notif:{nid}"})
        assert res_nsel.accepted
        assert res_nsel.snapshot.selected_notification_id == nid

        # select_scope variants + delete_source resets source scope
        for sk in ("today", "starred", "unassigned"):
            res_sk = await svc.apply_command("select_scope", {"scope_kind": sk})
            assert res_sk.accepted and res_sk.snapshot.filters.scope_kind == sk

        assert src1.source_id is not None
        res_sc_src = await svc.apply_command(
            "select_scope", {"scope_kind": "source", "source_id": str(src1.source_id)}
        )
        assert res_sc_src.accepted
        assert res_sc_src.snapshot.filters.scope_kind == "source"
        res_del = await svc.apply_command("delete_source", {"source_id": src1.item_id})
        assert res_del.accepted
        assert res_del.snapshot.filters.scope_kind == "all"
        assert res_del.snapshot.filters.source_id is None

        # Validation guards: string tags rejected, non-bool flagged/enabled rejected, missing watchlist declines
        res_bad_tags = await svc.apply_command(
            "create_source",
            {"name": "Bad", "url": "https://bad.example.test/rss", "tags": "rust"},
        )
        assert res_bad_tags.accepted is False and res_bad_tags.status == "declined"

        res_bad_upd = await svc.apply_command(
            "update_source", {"source_id": r2.snapshot.sources[-1].item_id, "tags": "rust"}
        )
        assert res_bad_upd.accepted is False and res_bad_upd.status == "declined"

        res_bad_star = await svc.apply_command(
            "toggle_item_star", {"item_id": "local:watchlist_item:1", "flagged": "yes"}
        )
        assert res_bad_star.accepted is False and res_bad_star.status == "declined"

        res_bad_rule = await svc.apply_command(
            "toggle_rule", {"rule_id": "local:watchlist_alert_rule:1", "enabled": "no"}
        )
        assert res_bad_rule.accepted is False and res_bad_rule.status == "declined"

        res_missing_wl_create = await svc.apply_command(
            "create_source",
            {
                "name": "Orphan",
                "url": "https://o.example.test/rss",
                "watchlist_id": 99999,
            },
        )
        assert res_missing_wl_create.accepted is False
        assert res_missing_wl_create.status == "declined"

        res_missing_wl_assign = await svc.apply_command(
            "assign_source_watchlist",
            {
                "watchlist_id": 99999,
                "source_id": r2.snapshot.sources[-1].item_id,
                "assigned": True,
            },
        )
        assert res_missing_wl_assign.accepted is False
        assert res_missing_wl_assign.status == "declined"

        # Local cancel_run path
        cancelled: list[str] = []

        async def _fake_cancel(*, run_id: Any, runtime_backend: str = "local") -> dict[str, Any]:
            cancelled.append(str(run_id))
            return {"status": "cancelled"}

        monkeypatch.setattr(svc._scope, "cancel_run", _fake_cancel)
        res_cancel = await svc.apply_command("cancel_run", {"run_id": "local:watchlist_run:5"})
        assert res_cancel.accepted is True
        assert cancelled == ["local:watchlist_run:5"]
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_watchlists_protocol_from_view_snapshot_edge_cases_closed_mapping_and_changed_event() -> None:
    huge = (1 << 63) + 500
    long_id = "local:watchlist_run:" + ("x" * 90)
    long_rule_id = "local:watchlist_alert_rule:" + ("y" * 90)
    synthetic = WatchlistsViewSnapshot(
        revision=3,
        backend="local",
        section="runs",
        header_line="Header",
        status_line="Status",
        partial=False,
        error_message="",
        warnings=(),
        filters=WatchlistsFilterStateView(),
        capabilities=WatchlistsCapabilitiesView(
            local_available=True,
            server_available=False,
            server_configured=False,
            can_switch_backend=False,
            supports_items=True,
            supports_bundles=True,
            supports_notifications=True,
            supports_briefings=True,
            create_source_types=("rss",),
            notices=(),
        ),
        watchlists=(
            WatchlistBundleRowView(
                watchlist_id=7,
                name="W1",
                description="",
                source_count=0,
                unread_count=0,
                is_active=True,
            ),
            WatchlistBundleRowView(
                watchlist_id=7,
                name="W1-dup",
                description="",
                source_count=0,
                unread_count=0,
                is_active=True,
            ),
        ),
        items=(),
        selected_item_id="",
        selected_item=None,
        sources=(),
        selected_source_id="",
        runs=(
            WatchlistRunRowView(
                item_id=long_id,
                run_id="",
                source_id=None,
                source_name="S",
                watchlist_names=(),
                status="completed",
                started_at="",
                finished_at="",
                duration="",
                found_count=0,
                processed_count=0,
                filtered_count=0,
                error_count=0,
                error_msg="",
                next_action="",
                can_cancel=False,
            ),
        ),
        selected_run_id=long_id,
        selected_run_detail=WatchlistRunDetailView(
            item_id=long_id,
            run_id="",
            status="completed",
            source_name="S",
            duration="",
            error_msg="",
            next_action="",
            log_text="",
            truncated=False,
        ),
        rules=(
            WatchlistAlertRuleRowView(
                item_id=long_rule_id,
                rule_id="",
                name="R",
                condition_type="run_failed",
                severity="warning",
                enabled=True,
                job_id=None,
                updated_at="",
            ),
        ),
        selected_rule_id=long_rule_id,
        notifications=(
            WatchlistNotificationRowView(
                notification_id=huge,
                title="N1",
                message="",
                category="watchlists",
                severity="info",
                is_read=False,
                source_backend="local",
                created_at="",
            ),
            WatchlistNotificationRowView(
                notification_id=huge + 1,
                title="N2-clamp-dup",
                message="",
                category="watchlists",
                severity="info",
                is_read=False,
                source_backend="local",
                created_at="",
            ),
        ),
        selected_notification_id=huge,
        briefings=(
            WatchlistBriefingRowView(
                briefing_id=huge,
                watchlist_id=None,
                watchlist_name="",
                title="B1",
                status="complete",
                created_at="",
                summary="",
            ),
            WatchlistBriefingRowView(
                briefing_id=huge + 1,
                watchlist_id=None,
                watchlist_name="",
                title="B2-clamp-dup",
                status="complete",
                created_at="",
                summary="",
            ),
        ),
        selected_briefing_id=None,
        selected_briefing_body="must be cleared when no briefing is selected",
        overview=WatchlistsOverviewView(
            total_watchlists=1,
            total_sources=0,
            active_sources=0,
            paused_sources=0,
            unread_items=0,
            starred_items=0,
            total_runs=1,
            failed_runs=0,
            active_rules=1,
            unread_notifications=1,
            total_briefings=1,
            can_undo_mark_all_read=False,
        ),
        truncated=False,
    )
    resp = WatchlistsSnapshotResponse.from_view_snapshot(synthetic)
    roundtripped = WatchlistsSnapshotResponse.from_payload(resp.to_payload())
    assert len(roundtripped.watchlists) == 1
    assert len(roundtripped.runs[0].run_id.encode("utf-8")) <= 64
    assert roundtripped.selected_run_detail is not None
    assert len(roundtripped.selected_run_detail.run_id.encode("utf-8")) <= 64
    assert len(roundtripped.rules[0].rule_id.encode("utf-8")) <= 64
    assert len(roundtripped.notifications) == 1
    assert len(roundtripped.briefings) == 1

    # to_payload cannot let params overwrite action
    req = WatchlistsCommandRequest(action="refresh", params={"action": "delete_source"})
    assert req.to_payload()["action"] == "refresh"

    # Closed service maps to authority_unavailable in host handler, and shared DB closes once
    svc, subs_db, _notif_db = _build_local_watchlists_service()
    close_calls = 0
    orig_close = subs_db.close

    def _counting_close() -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close()

    subs_db.close = _counting_close  # type: ignore[method-assign]
    handler = WatchlistsProtocolHostHandler(svc)
    await svc.aclose()
    assert close_calls == 1

    with pytest.raises(ControlProtocolError) as exc_snap:
        await handler.handle_message(
            WatchlistsSnapshotRequest(refresh=True).to_message("closed-1")
        )
    assert exc_snap.value.code == "authority_unavailable"

    with pytest.raises(ControlProtocolError) as exc_cmd:
        await handler.handle_message(
            WatchlistsCommandRequest(action="refresh", params={}).to_message("closed-2")
        )
    assert exc_cmd.value.code == "authority_unavailable"

    # WatchlistsChangedEvent + CanvasControlClient.send_watchlists_changed_event framing
    import asyncio

    note = WatchlistsChangeNotification(
        revision=11,
        backend="local",
        section="notifications",
        unread_items=4,
        unread_notifications=2,
    )
    evt = WatchlistsChangedEvent.from_notification(note)
    evt_msg = evt.to_message("chg-11")
    rt_evt = WatchlistsChangedEvent.from_message(
        decode_control_frame(encode_control_frame(evt_msg)[4:])
    )
    assert rt_evt == evt

    class _BufWriter:
        def __init__(self) -> None:
            self.chunks: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.chunks.append(data)

        async def drain(self) -> None:
            return None

    class _FakeTask:
        def done(self) -> bool:
            return False

    buf_writer = _BufWriter()
    client = CanvasControlClient.__new__(CanvasControlClient)
    client._writer = buf_writer  # type: ignore[assignment]
    client._reader_task = _FakeTask()  # type: ignore[assignment]
    client._disconnected = asyncio.Event()
    client._write_lock = asyncio.Lock()

    await client.send_watchlists_changed_event(evt.to_payload())
    raw_bytes = b"".join(buf_writer.chunks)
    wire_msg = decode_control_frame(raw_bytes[4:])
    assert wire_msg.message_type == "watchlists.changed"
    assert WatchlistsChangedEvent.from_message(wire_msg) == evt

    client._disconnected.set()
    with pytest.raises(ControlProtocolError) as exc_disc:
        await client.send_watchlists_changed_event(evt.to_payload())
    assert exc_disc.value.code == "client_not_connected"
