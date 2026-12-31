"""Tests for app-free WatchlistsViewService and strict v3 watchlists.* protocol (TASK-51272)."""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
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
    WatchlistsViewService,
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
                    assert not alias.name.startswith("tldw_chatbook.app"), f"{rel} imports app"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("textual"), f"{rel} imports textual"
                assert not mod.startswith("tldw_chatbook.UI"), f"{rel} imports UI"
                assert not mod.startswith("tldw_chatbook.app"), f"{rel} imports app"


def test_error_sanitization_redacts_paths_userinfo_and_auth_tokens() -> None:
    raw = (
        "Fetch failed for https://alice:s3cret@feeds.example.test/rss "
        "Authorization: Bearer tok_12345 at /Users/dev/secret.db and ~/private/key"
    )
    clean = _sanitize_error_message(raw)
    assert "s3cret" not in clean
    assert "tok_12345" not in clean
    assert "/Users/dev" not in clean
    assert "~/private" not in clean
    assert "<redacted>" in clean
    assert "<path>" in clean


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
    with pytest.raises(RuntimeError, match="closed"):
        await svc.get_snapshot()
    with pytest.raises(RuntimeError, match="closed"):
        await svc.apply_command("refresh")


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
    assert len(cases) >= 20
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
