"""Tests for HomeViewService and the Home v3 protocol surface (TASK-51255 / ADR-385)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Constants import (
    CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID,
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID,
    LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE,
    MEDIA_BROWSE_SUBVIEW_READ_IT_LATER,
    MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW,
    TAB_CHAT,
    TAB_LIBRARY,
    TAB_WATCHLISTS_COLLECTIONS,
    WATCHLISTS_NAV_CONTEXT_SECTION,
    WATCHLISTS_SECTION_NOTIFICATIONS,
    WATCHLISTS_SECTION_RUNS,
)
from tldw_chatbook.Home.dashboard_state import (
    HOME_OPEN_ITEM_CONTROL_ID,
    HOME_RESUME_KIND_CONVERSATION,
    HOME_RESUME_KIND_MEDIA,
    HOME_RESUME_KIND_NOTE,
    HOME_RESUME_LATEST_CONTROL_ID,
    HOME_ROUTE_LABEL_OVERRIDES,
    HOME_START_CONVERSATION_CONTROL_ID,
    LOCAL_CONVERSATION_ITEM_ID_PREFIX,
    LOCAL_MEDIA_ITEM_ID_PREFIX,
    LOCAL_NOTE_ITEM_ID_PREFIX,
    HomeActiveWorkItem,
    HomeDashboardInput,
    _HOME_SHELL_ROUTE_LABELS,
    _home_route_label,
)
from tldw_chatbook.Home.home_view_service import (
    HOME_CONTROL_METHODS,
    HOME_RESUME_TITLE_MAX_CHARS,
    HomeNavigationIntent,
    HomeViewService,
    home_content_records,
    home_content_resume_fields,
    home_primary_action_context,
    home_record_timestamp,
    home_response_total,
    home_runtime_status_label,
    resolve_home_content_item_navigation,
)
from tldw_chatbook.Home.protocol import (
    HOME_PROTOCOL_SCHEMA_VERSION,
    MAX_HOME_ID_CHARS,
    MAX_HOME_SECTION_ROWS,
    MAX_HOME_TEXT_BYTES,
    HomeChangedEvent,
    HomeCommandRequest,
    HomeCommandResponse,
    HomeProtocolHandler,
    HomeSnapshotRequest,
    HomeSnapshotResponse,
    export_home_protocol_fixtures,
)

_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "protocol" / "home"
_FIXED_NOW = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)


def _sample_dashboard_input() -> HomeDashboardInput:
    return HomeDashboardInput(
        runtime_source="local",
        model_ready=True,
        console_ready=True,
        acp_ready=True,
        pending_approval_count=1,
        active_run_count=2,
        running_run_count=1,
        conversation_count=3,
        note_count=5,
        media_count=2,
        resume_kind=HOME_RESUME_KIND_CONVERSATION,
        resume_id="conv-42",
        resume_title="Architecture planning",
        resume_updated_at="2026-12-29T11:50:00+00:00",
        active_work_items=(
            HomeActiveWorkItem(
                item_id="run-approval-1",
                title="Approve repo patch",
                status="approval_required",
                source="Console",
                detail_route="chat",
                updated_at="2026-12-29T11:58:00+00:00",
            ),
            HomeActiveWorkItem(
                item_id="run-active-2",
                title="Index documentation",
                status="running",
                source="Library",
                detail_route="library",
                updated_at="2026-12-29T11:55:00+00:00",
            ),
        ),
    )


def test_home_service_and_protocol_import_without_textual(tmp_path: Path) -> None:
    """ADR-250 / ADR-385 Rule 5 Step 1: zero Textual imports in Home host service & protocol."""
    env = dict(os.environ)
    env["TLDW_DATA_DIR"] = str(tmp_path / "data")
    env["TLDW_CONFIG_DIR"] = str(tmp_path / "config")
    env.pop("TLDW_CLI_CONFIG_PATH", None)
    code = (
        "import sys; "
        "import tldw_chatbook.Home.home_view_service; "
        "import tldw_chatbook.Home.protocol; "
        "assert not any(m == 'textual' or m.startswith('textual.') for m in sys.modules), "
        "[m for m in sys.modules if m == 'textual' or m.startswith('textual.')]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_home_pure_helpers() -> None:
    # Immutability of exported control table and navigation intent context.
    with pytest.raises(TypeError):
        HOME_CONTROL_METHODS["home-bad"] = "nope"  # type: ignore[index]
    intent = HomeNavigationIntent(target_route=TAB_CHAT, screen_context={"k": "v"})
    with pytest.raises(TypeError):
        intent.screen_context["k"] = "mutated"  # type: ignore[index]

    assert home_runtime_status_label(HomeDashboardInput(runtime_source="local")) == "Local"
    assert (
        home_runtime_status_label(
            HomeDashboardInput(runtime_source="server", server_label="prod-east")
        )
        == "Server: prod-east"
    )
    assert home_runtime_status_label(HomeDashboardInput(runtime_source="server")) == "Server"

    assert home_response_total({"pagination": {"total": 7}}) == 7
    assert home_response_total({"pagination": {"total_items": "4"}}) == 4
    assert home_response_total({"total": -3}) == 0
    assert home_response_total({"total": True}) is None
    assert home_response_total({"items": [1, 2, 3]}) is None

    ts = home_record_timestamp({"updated_at": "2026-12-29T11:55:00Z"})
    assert ts == datetime(2026, 12, 29, 11, 55, 0, tzinfo=timezone.utc)
    assert home_record_timestamp({"updated_at": "bad"}) == datetime.min.replace(
        tzinfo=timezone.utc
    )

    long_title = "A" * (HOME_RESUME_TITLE_MAX_CHARS + 12)
    merged = home_content_records(
        notes_result={
            "items": [{"id": "n-1", "title": "Older note", "updated_at": "2026-12-29T10:00:00Z"}]
        },
        conversations_result={
            "items": [
                {"id": "c-1", "title": long_title, "last_modified": "2026-12-29T11:00:00Z"},
                {"id": "", "title": "Missing id"},
            ]
        },
        media_result=[{"id": "m-1", "title": "Media", "created_at": "2026-12-29T09:00:00Z"}],
    )
    assert [pair[0] for pair in merged] == [
        HOME_RESUME_KIND_CONVERSATION,
        HOME_RESUME_KIND_NOTE,
        HOME_RESUME_KIND_MEDIA,
    ]
    kind, item_id, title, updated_at = home_content_resume_fields(merged)
    assert kind == HOME_RESUME_KIND_CONVERSATION
    assert item_id == "c-1"
    assert len(title) == HOME_RESUME_TITLE_MAX_CHARS
    assert title.endswith("…")
    assert updated_at == "2026-12-29T11:00:00+00:00"
    assert home_content_resume_fields(merged, max_title_chars=0)[2] == ""
    assert home_content_resume_fields(merged, max_title_chars=1)[2] == "…"
    assert home_content_resume_fields([]) == ("", "", "", "")

    assert home_primary_action_context(SimpleNamespace(action_id="fix_model_setup")) == {
        "category": "providers-models"
    }
    assert home_primary_action_context(SimpleNamespace(action_id="import_sources")) == {
        LIBRARY_NAV_CONTEXT_INGEST: True
    }
    assert home_primary_action_context(
        SimpleNamespace(action_id="resume_last_conversation"),
        HomeDashboardInput(resume_id="conv-99"),
    ) == {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-99"}
    assert home_primary_action_context(SimpleNamespace(action_id="review_read_later")) == {
        MEDIA_NAV_CONTEXT_BROWSE_SUBVIEW: MEDIA_BROWSE_SUBVIEW_READ_IT_LATER
    }
    assert home_primary_action_context(
        SimpleNamespace(action_id="review_notifications", target_route=TAB_WATCHLISTS_COLLECTIONS)
    ) == {WATCHLISTS_NAV_CONTEXT_SECTION: WATCHLISTS_SECTION_NOTIFICATIONS}
    assert home_primary_action_context(
        SimpleNamespace(action_id="review_failed_work", target_route="subscriptions")
    ) == {WATCHLISTS_NAV_CONTEXT_SECTION: WATCHLISTS_SECTION_RUNS}

    conv_nav = resolve_home_content_item_navigation(
        f"{LOCAL_CONVERSATION_ITEM_ID_PREFIX}conv-7"
    )
    assert conv_nav is not None
    assert conv_nav.target_route == TAB_CHAT
    assert dict(conv_nav.screen_context) == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-7"
    }

    note_nav = resolve_home_content_item_navigation(f"{LOCAL_NOTE_ITEM_ID_PREFIX}note-9")
    assert note_nav is not None
    assert note_nav.target_route == TAB_LIBRARY
    assert dict(note_nav.screen_context) == {LIBRARY_NAV_CONTEXT_NOTE_ID: "note-9"}

    media_nav = resolve_home_content_item_navigation(f"{LOCAL_MEDIA_ITEM_ID_PREFIX}media-3")
    assert media_nav is not None
    assert media_nav.target_route == TAB_LIBRARY
    assert dict(media_nav.screen_context) == {
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: "media-3",
    }
    assert resolve_home_content_item_navigation("unknown:1") is None


def test_home_route_label_matches_shell_destinations_exact_set() -> None:
    """Keep the Textual-free Home route label map locked 1:1 to shell_destinations."""
    from tldw_chatbook.UI.Navigation.shell_destinations import (
        get_shell_destination,
        registered_shell_route_ids,
        resolve_shell_route,
    )

    registered = set(registered_shell_route_ids())
    assert set(_HOME_SHELL_ROUTE_LABELS) == registered
    for route in registered:
        if route in HOME_ROUTE_LABEL_OVERRIDES:
            assert _home_route_label(route) == HOME_ROUTE_LABEL_OVERRIDES[route]
            continue
        expected = get_shell_destination(
            resolve_shell_route(route).destination_id
        ).accessible_label
        assert _home_route_label(route) == expected, f"route={route!r}"


def test_home_view_service_state_transitions_atomicity_and_counts() -> None:
    saved_prefs: list[tuple[str, bool]] = []
    dispatched: list[str] = []

    def _dispatch(control):
        dispatched.append(control.control_id)
        return True, None

    service = HomeViewService(
        read_dashboard_input=_sample_dashboard_input,
        read_rail_preferences=lambda: {"details_open": True},
        save_rail_preference=lambda key, value: saved_prefs.append((key, value)),
        dispatch_control=_dispatch,
        now_fn=lambda: _FIXED_NOW,
    )

    snap1 = service.snapshot()
    assert snap1.revision == 1
    assert snap1.pending_approvals == 1
    assert snap1.active_work_count == 2
    assert snap1.triage.selected_row_id == "run-approval-1"
    assert snap1.rail_preferences.details_open is True

    # Unknown row is rejected without bumping revision.
    ok, snap_bad, reason = service.select_row("no-such-row")
    assert ok is False
    assert reason == "unknown_row_id"
    assert snap_bad.revision == 1

    # Known row selection updates snapshot and increments revision.
    ok, snap2, reason = service.select_row("run-active-2")
    assert ok is True
    assert reason is None
    assert snap2.revision == 2
    assert snap2.triage.selected_row_id == "run-active-2"

    # Idempotent re-selection keeps revision stable.
    ok, snap2_same, reason = service.select_row("run-active-2")
    assert ok is True
    assert reason is None
    assert snap2_same.revision == 2

    # Rail section toggle & persistence.
    ok, snap3, persisted, reason = service.toggle_rail_section("details", persist=True)
    assert ok is True
    assert persisted is True
    assert reason is None
    assert snap3.rail_preferences.details_open is False
    assert saved_prefs == [("details_open", False)]

    # Idempotent set_rail_section does NOT bump revision or write config again.
    ok, snap3_same, persisted, reason = service.set_rail_section(
        "details", False, persist=True
    )
    assert ok is True
    assert persisted is False
    assert snap3_same.revision == snap3.revision
    assert saved_prefs == [("details_open", False)]

    # Non-persisted set_rail_section does not call save callback.
    ok, snap4, persisted, reason = service.set_rail_section(
        "running", False, persist=False
    )
    assert ok is True
    assert persisted is False
    assert snap4.rail_preferences.running_open is False
    assert saved_prefs == [("details_open", False)]

    # Control dispatch: start conversation always routes to Console.
    start_res = service.activate_control(HOME_START_CONVERSATION_CONTROL_ID)
    assert start_res.accepted is True
    assert start_res.navigation is not None
    assert start_res.navigation.target_route == TAB_CHAT
    assert start_res.revision == snap4.revision

    # Known canvas control dispatches via callback.
    pause_res = service.activate_control("home-pause")
    assert pause_res.accepted is True
    assert dispatched == ["home-pause"]

    # Unknown control fails cleanly.
    unknown_res = service.activate_control("home-does-not-exist")
    assert unknown_res.accepted is False
    assert unknown_res.reason == "unknown_control_id"

    # Primary action produces navigation intent.
    primary_res = service.activate_primary_action()
    assert primary_res.accepted is True
    assert primary_res.navigation is not None

    # Count-only dashboard matches details_lines (single source of truth) and clamps negatives.
    count_only = HomeDashboardInput(
        model_ready=True,
        console_ready=True,
        active_run_count=3,
        pending_approval_count=2,
    )
    snap_counts = service.refresh(count_only)
    assert snap_counts.active_work_count == 3
    assert snap_counts.pending_approvals == 2
    assert "Active: 3 | Approvals: 2" in snap_counts.triage.details_lines[0]

    negative_counts = HomeDashboardInput(
        model_ready=True,
        console_ready=True,
        active_run_count=-5,
        pending_approval_count=-2,
    )
    snap_neg = service.refresh(negative_counts)
    assert snap_neg.active_work_count == 0
    assert snap_neg.pending_approvals == 0
    assert "Active: 0 | Approvals: 0" in snap_neg.triage.details_lines[0]

    # Idle canvas resume control respects now_fn deterministically.
    content_input = HomeDashboardInput(
        model_ready=True,
        console_ready=True,
        conversation_count=1,
        resume_kind=HOME_RESUME_KIND_CONVERSATION,
        resume_id="conv-42",
        resume_title="Architecture planning",
        resume_updated_at="2026-12-29T11:50:00+00:00",
        content_recent_items=(
            HomeActiveWorkItem(
                item_id=f"{LOCAL_NOTE_ITEM_ID_PREFIX}note-77",
                title="Design notes",
                status="recent",
                source="Notes",
                detail_route=TAB_LIBRARY,
                updated_at="2026-12-29T11:45:00+00:00",
            ),
        ),
    )
    idle_only = HomeDashboardInput(
        model_ready=True,
        console_ready=True,
        conversation_count=1,
        resume_kind=HOME_RESUME_KIND_CONVERSATION,
        resume_id="conv-42",
        resume_title="Architecture planning",
        resume_updated_at="2026-12-29T11:50:00+00:00",
    )
    snap_idle = service.refresh(idle_only)
    resume_ctrl = next(
        c for c in snap_idle.triage.canvas.actions if c.control_id == HOME_RESUME_LATEST_CONTROL_ID
    )
    assert "(10m)" in resume_ctrl.label

    service.refresh(content_input)
    resume_res = service.activate_control(HOME_RESUME_LATEST_CONTROL_ID)
    assert resume_res.accepted is True
    assert resume_res.navigation is not None
    assert resume_res.navigation.target_route == TAB_CHAT
    assert dict(resume_res.navigation.screen_context) == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-42"
    }
    ok, _, _ = service.select_row(f"{LOCAL_NOTE_ITEM_ID_PREFIX}note-77")
    assert ok is True
    open_res = service.activate_control(HOME_OPEN_ITEM_CONTROL_ID)
    assert open_res.accepted is True
    assert open_res.navigation is not None
    assert open_res.navigation.target_route == TAB_LIBRARY
    assert dict(open_res.navigation.screen_context) == {
        LIBRARY_NAV_CONTEXT_NOTE_ID: "note-77"
    }


def test_home_view_service_atomic_rollback_and_thread_safety() -> None:
    fail_clock = {"boom": False}

    def _now() -> datetime:
        if fail_clock["boom"]:
            raise RuntimeError("clock failure")
        return _FIXED_NOW

    service = HomeViewService(
        read_dashboard_input=_sample_dashboard_input,
        now_fn=_now,
    )
    before = service.snapshot()
    fail_clock["boom"] = True
    with pytest.raises(RuntimeError, match="clock failure"):
        service.select_row("run-active-2")
    with pytest.raises(RuntimeError, match="clock failure"):
        service.set_rail_section("details", True)
    with pytest.raises(RuntimeError, match="clock failure"):
        service.refresh()
    # Revision, selected_row_id, preferences, and snapshot remain completely intact.
    assert service.revision == before.revision
    assert service.selected_row_id == before.triage.selected_row_id
    assert service.rail_preferences == before.rail_preferences
    assert service.snapshot() == before

    # Concurrent mutations maintain strictly monotonic revisions without crashing.
    fail_clock["boom"] = False
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for step in range(25):
                if (idx + step) % 3 == 0:
                    service.select_row(
                        "run-active-2" if step % 2 == 0 else "run-approval-1"
                    )
                elif (idx + step) % 3 == 1:
                    service.toggle_rail_section("details", persist=False)
                else:
                    service.refresh()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert service.snapshot().revision == service.revision


def test_home_protocol_handler_typed_decoders_projection_and_caps() -> None:
    saved: list[tuple[str, bool]] = []
    service = HomeViewService(
        read_dashboard_input=_sample_dashboard_input,
        save_rail_preference=lambda k, v: saved.append((k, v)),
        now_fn=lambda: _FIXED_NOW,
    )
    handler = HomeProtocolHandler(service)

    # Wrong message type rejected.
    with pytest.raises(ControlProtocolError, match="unsupported_type"):
        handler.handle_message(
            ControlMessage(CONTROL_PROTOCOL_VERSION, "health.request", "h1", 1000, {})
        )

    snap_resp_msg = handler.handle_message(
        HomeSnapshotRequest().to_control_message("req-snap", 1900000005000)
    )
    snap_resp = HomeSnapshotResponse.from_control_message(snap_resp_msg)
    assert snap_resp.schema_version == HOME_PROTOCOL_SCHEMA_VERSION
    assert snap_resp.revision == 1
    assert snap_resp.selected_row_id == "run-approval-1"

    # Refresh via snapshot request bumps revision.
    snap_refresh_msg = handler.handle_message(
        HomeSnapshotRequest(refresh=True).to_control_message("req-snap-2", 1900000005000)
    )
    assert HomeSnapshotResponse.from_control_message(snap_refresh_msg).revision == 2

    # Valid select_row & unknown select_row (accepted=False, reason set, no snapshot).
    cmd_ok = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(action="select_row", row_id="run-active-2").to_control_message(
                "req-sel-1", 1900000005000
            )
        )
    )
    assert cmd_ok.accepted is True
    assert cmd_ok.revision == 3
    assert cmd_ok.snapshot is not None
    assert cmd_ok.snapshot.selected_row_id == "run-active-2"

    cmd_miss = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(action="select_row", row_id="missing-row").to_control_message(
                "req-sel-2", 1900000005000
            )
        )
    )
    assert cmd_miss.accepted is False
    assert cmd_miss.reason == "unknown_row_id"
    assert cmd_miss.snapshot is None

    # set_rail_section + toggle_rail_section with persist=True.
    set_resp = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(
                action="set_rail_section", section_id="details", open=True, persist=True
            ).to_control_message("req-set", 1900000005000)
        )
    )
    assert set_resp.accepted is True
    assert set_resp.persisted is True
    assert set_resp.snapshot is not None
    assert set_resp.snapshot.rail_preferences.details_open is True
    assert saved == [("details_open", True)]

    toggle_resp = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(
                action="toggle_rail_section", section_id="details", persist=True
            ).to_control_message("req-tog", 1900000005000)
        )
    )
    assert toggle_resp.accepted is True
    assert toggle_resp.persisted is True
    assert toggle_resp.snapshot is not None
    assert toggle_resp.snapshot.rail_preferences.details_open is False

    # activate_primary + activate_control returning navigation and unconnected refusal.
    prim_resp = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(action="activate_primary").to_control_message(
                "req-prim", 1900000005000
            )
        )
    )
    assert prim_resp.accepted is True
    assert prim_resp.navigation is not None
    assert prim_resp.navigation.target_route

    start_resp = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(
                action="activate_control", control_id=HOME_START_CONVERSATION_CONTROL_ID
            ).to_control_message("req-start", 1900000005000)
        )
    )
    assert start_resp.accepted is True
    assert start_resp.navigation is not None
    assert start_resp.navigation.target_route == TAB_CHAT

    ctrl_resp = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(
                action="activate_control", control_id="home-pause"
            ).to_control_message("req-ctrl", 1900000005000)
        )
    )
    assert ctrl_resp.accepted is False
    assert ctrl_resp.reason == "control_not_connected"

    # Multi-byte 128-char identifier passes; 129-char identifier & C1 \u009b fail.
    ok_unicode = "é" * MAX_HOME_ID_CHARS
    ok_req = HomeCommandRequest(action="select_row", row_id=ok_unicode)
    ok_req.validate()
    with pytest.raises(ControlProtocolError, match="invalid_home_row_id"):
        HomeCommandRequest(action="select_row", row_id="é" * (MAX_HOME_ID_CHARS + 1)).validate()
    with pytest.raises(ControlProtocolError, match="invalid_home_row_id"):
        HomeCommandRequest(action="select_row", row_id="bad\u009bcsi").validate()

    # Unbounded/control-char real item_id is safely projected onto wire & round-trips select_row.
    raw_weird_id = "local:watchlist:" + ("x" * 200) + "\n\x9b"
    oversized_items = tuple(
        HomeActiveWorkItem(
            item_id=raw_weird_id if idx == 0 else f"run-{idx}",
            title=("T" * (MAX_HOME_TEXT_BYTES + 500)) if idx == 0 else f"Run {idx}",
            status="running",
            source="Library",
            detail_route="library",
            updated_at="2026-12-29T11:55:00+00:00",
        )
        for idx in range(MAX_HOME_SECTION_ROWS + 30)
    )
    service.refresh(
        HomeDashboardInput(
            model_ready=True,
            console_ready=True,
            active_work_items=oversized_items,
        )
    )
    bounded_msg = handler.handle_message(
        HomeSnapshotRequest().to_control_message("req-bounded", 1900000005000)
    )
    bounded_snap = HomeSnapshotResponse.from_control_message(bounded_msg)
    running_sec = next(s for s in bounded_snap.rail_sections if s.section_id == "running")
    assert running_sec.count == MAX_HOME_SECTION_ROWS
    assert len(running_sec.rows) == MAX_HOME_SECTION_ROWS
    projected_wire_id = running_sec.rows[0].row_id
    assert projected_wire_id.startswith("hid:")
    assert len(running_sec.rows[0].title.encode("utf-8")) <= MAX_HOME_TEXT_BYTES
    # Selecting the projected wire id selects the real underlying item in HomeViewService.
    sel_wire = HomeCommandResponse.from_control_message(
        handler.handle_message(
            HomeCommandRequest(
                action="select_row", row_id=projected_wire_id
            ).to_control_message("req-sel-wire", 1900000005000)
        )
    )
    assert sel_wire.accepted is True
    assert service.selected_row_id == raw_weird_id

    # Python typed decoders reject every malformed snapshot/command/event frame.
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        HomeChangedEvent(
            revision=-1, pending_approvals=0, active_work_count=0, selected_row_id=""
        )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        HomeChangedEvent(
            revision=True, pending_approvals=0, active_work_count=0, selected_row_id=""  # type: ignore[arg-type]
        )
    with pytest.raises(ControlProtocolError, match="invalid_home_row_id"):
        HomeChangedEvent(
            revision=1, pending_approvals=0, active_work_count=0, selected_row_id="bad\x9b"
        )

    bad_snap = dict(snap_resp_msg.payload)
    bad_snap["schema_version"] = (1 << 32) + 5
    with pytest.raises(ControlProtocolError, match="unsupported_home_schema_version"):
        HomeSnapshotResponse.from_payload(bad_snap)

    bad_snap_details = dict(snap_resp_msg.payload)
    bad_snap_details["rail_sections"] = [
        {
            "section_id": "details",
            "title": "Details",
            "count": 0,
            "empty_copy": "",
            "rows": [],
        }
    ]
    with pytest.raises(ControlProtocolError, match="invalid_home_section_id"):
        HomeSnapshotResponse.from_payload(bad_snap_details)

    bad_snap_sel = dict(snap_resp_msg.payload)
    bad_snap_sel["selected_row_id"] = "does-not-exist"
    with pytest.raises(ControlProtocolError, match="invalid_home_row_id"):
        HomeSnapshotResponse.from_payload(bad_snap_sel)

    bad_cmd_resp = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "home.command.response",
        "bad-resp",
        None,
        {
            "action": "select_row",
            "accepted": True,
            "revision": 99,
            "snapshot": dict(snap_resp_msg.payload),
        },
    )
    with pytest.raises(ControlProtocolError, match="invalid_payload_field"):
        HomeCommandResponse.from_control_message(bad_cmd_resp)


def test_home_shared_protocol_fixtures_match_exporter_and_roundtrip() -> None:
    """Zero-drift check: committed JSON fixtures must match live exporter byte-for-byte."""
    exported = export_home_protocol_fixtures()
    committed_files = sorted(p.name for p in _FIXTURES_DIR.glob("*.json"))
    assert committed_files == sorted(exported.keys())
    for name, expected_dict in exported.items():
        raw = (_FIXTURES_DIR / name).read_bytes()
        assert json.loads(raw.decode("utf-8")) == expected_dict
        msg = decode_control_frame(raw)
        reencoded = encode_control_frame(msg)
        assert decode_control_frame(reencoded[4:]) == msg
        if msg.message_type == "home.snapshot.response":
            HomeSnapshotResponse.from_control_message(msg)
        elif msg.message_type == "home.command.request":
            HomeCommandRequest.from_control_message(msg)
        elif msg.message_type == "home.command.response":
            HomeCommandResponse.from_control_message(msg)
        elif msg.message_type == "home.changed":
            HomeChangedEvent.from_control_message(msg)


@pytest.mark.loopback_network
def test_home_changed_coalesces_independently_and_roundtrips_in_control_broker() -> None:
    async def _run() -> None:
        service = HomeViewService(
            read_dashboard_input=_sample_dashboard_input,
            now_fn=lambda: _FIXED_NOW,
        )
        handler = HomeProtocolHandler(service)
        broker = CanvasControlBroker(
            runtime_snapshot_id="0" * 64,
            max_queued_events=4,
        )
        await broker.start()
        try:
            launch = broker.issue_child("home-child-1")
            client = CanvasControlClient(
                launch.environment,
                runtime_snapshot_id="0" * 64,
                handler=handler.handle_message_async,
            )
            # Disconnected client refuses send_home_changed_event.
            with pytest.raises(ControlProtocolError, match="client_not_connected"):
                await client.send_home_changed_event(
                    HomeChangedEvent(1, 0, 0, "").to_payload()
                )

            await client.start()
            await broker.wait_connected("home-child-1", timeout=2.0)
            try:
                snap_reply = await broker.request(
                    "home-child-1", "home.snapshot.request", {}, timeout=5.0
                )
                snap = HomeSnapshotResponse.from_control_message(snap_reply)
                assert snap.selected_row_id == "run-approval-1"

                cmd_reply = await broker.request(
                    "home-child-1",
                    "home.command.request",
                    {"action": "select_row", "row_id": "run-active-2"},
                    timeout=5.0,
                )
                cmd = HomeCommandResponse.from_control_message(cmd_reply)
                assert cmd.accepted is True
                assert cmd.snapshot is not None
                assert cmd.snapshot.selected_row_id == "run-active-2"

                # Interleave 20 home.changed bursts with logs.changed: each coalesces
                # independently without clobbering the other.
                for rev in range(1, 21):
                    await client.send_home_changed_event(
                        HomeChangedEvent(
                            revision=rev,
                            pending_approvals=1,
                            active_work_count=2,
                            selected_row_id="run-active-2",
                        ).to_payload()
                    )
                    if rev <= 3:
                        await client.send_logs_changed_event(
                            {
                                "revision": rev,
                                "total_buffered": rev,
                                "error_count": 0,
                                "paused": False,
                                "pending_while_paused": 0,
                            }
                        )
                # FIFO barrier: completing one request proves the broker reader loop
                # already processed every preceding event frame (no flaky sleep).
                await broker.request(
                    "home-child-1", "home.snapshot.request", {}, timeout=5.0
                )
                evt1 = await broker.next_event("home-child-1", timeout=2.0)
                evt2 = await broker.next_event("home-child-1", timeout=2.0)
                by_type = {evt1.message_type: evt1, evt2.message_type: evt2}
                assert set(by_type) == {"home.changed", "logs.changed"}
                home_evt = HomeChangedEvent.from_control_message(by_type["home.changed"])
                assert home_evt.revision == 20
                assert by_type["logs.changed"].payload["revision"] == 3
                with pytest.raises(TimeoutError):
                    await broker.next_event("home-child-1", timeout=0.05)
            finally:
                await client.aclose()
        finally:
            await broker.aclose()

    asyncio.run(_run())
