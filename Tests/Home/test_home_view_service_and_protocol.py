"""Tests for HomeViewService and the Home v3 protocol surface (TASK-51255 / ADR-385)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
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
    _home_route_label,
)
from tldw_chatbook.Home.home_view_service import (
    HOME_RESUME_TITLE_MAX_CHARS,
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
    HomeChangedEvent,
    HomeProtocolHandler,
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
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_home_pure_helpers() -> None:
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
        notes_result={"items": [{"id": "n-1", "title": "Older note", "updated_at": "2026-12-29T10:00:00Z"}]},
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

    conv_nav = resolve_home_content_item_navigation(f"{LOCAL_CONVERSATION_ITEM_ID_PREFIX}conv-7")
    assert conv_nav is not None
    assert conv_nav.target_route == TAB_CHAT
    assert conv_nav.screen_context == {CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-7"}

    note_nav = resolve_home_content_item_navigation(f"{LOCAL_NOTE_ITEM_ID_PREFIX}note-9")
    assert note_nav is not None
    assert note_nav.target_route == TAB_LIBRARY
    assert note_nav.screen_context == {LIBRARY_NAV_CONTEXT_NOTE_ID: "note-9"}

    media_nav = resolve_home_content_item_navigation(f"{LOCAL_MEDIA_ITEM_ID_PREFIX}media-3")
    assert media_nav is not None
    assert media_nav.target_route == TAB_LIBRARY
    assert media_nav.screen_context == {
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_TYPE: "media",
        LIBRARY_NAV_CONTEXT_OPEN_SOURCE_ID: "media-3",
    }
    assert resolve_home_content_item_navigation("unknown:1") is None


def test_home_route_label_matches_shell_destinations() -> None:
    """Keep the Textual-free Home route label map locked to shell_destinations."""
    from tldw_chatbook.UI.Navigation.shell_destinations import (
        get_shell_destination,
        registered_shell_route_ids,
        resolve_shell_route,
    )

    for route in registered_shell_route_ids():
        if route in HOME_ROUTE_LABEL_OVERRIDES:
            assert _home_route_label(route) == HOME_ROUTE_LABEL_OVERRIDES[route]
            continue
        expected = get_shell_destination(resolve_shell_route(route).destination_id).accessible_label
        assert _home_route_label(route) == expected, f"route={route!r}"


def test_home_view_service_state_transitions_and_dispatch() -> None:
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

    # Non-persisted set_rail_section does not call save callback.
    ok, snap4, persisted, reason = service.set_rail_section("running", False, persist=False)
    assert ok is True
    assert persisted is False
    assert snap4.rail_preferences.running_open is False
    assert saved_prefs == [("details_open", False)]

    # Control dispatch: start conversation always routes to Console.
    start_res = service.activate_control(HOME_START_CONVERSATION_CONTROL_ID)
    assert start_res.accepted is True
    assert start_res.navigation is not None
    assert start_res.navigation.target_route == TAB_CHAT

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

    # Content-only dashboard exercises resume/open control resolution.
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
    service.refresh(content_input)
    resume_res = service.activate_control(HOME_RESUME_LATEST_CONTROL_ID)
    assert resume_res.accepted is True
    assert resume_res.navigation is not None
    assert resume_res.navigation.target_route == TAB_CHAT
    assert resume_res.navigation.screen_context == {
        CONSOLE_NAV_CONTEXT_RESUME_LOCAL_CONVERSATION_ID: "conv-42"
    }
    ok, _, _ = service.select_row(f"{LOCAL_NOTE_ITEM_ID_PREFIX}note-77")
    assert ok is True
    open_res = service.activate_control(HOME_OPEN_ITEM_CONTROL_ID)
    assert open_res.accepted is True
    assert open_res.navigation is not None
    assert open_res.navigation.target_route == TAB_LIBRARY
    assert open_res.navigation.screen_context == {LIBRARY_NAV_CONTEXT_NOTE_ID: "note-77"}


def test_home_protocol_handler_and_validation() -> None:
    service = HomeViewService(
        read_dashboard_input=_sample_dashboard_input,
        now_fn=lambda: _FIXED_NOW,
    )
    handler = HomeProtocolHandler(service)

    snap_resp = handler.handle_message(
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.snapshot.request",
            "req-snap",
            1900000005000,
            {},
        )
    )
    assert snap_resp.message_type == "home.snapshot.response"
    assert snap_resp.payload["schema_version"] == HOME_PROTOCOL_SCHEMA_VERSION
    assert snap_resp.payload["revision"] == 1
    assert snap_resp.payload["selected_row_id"] == "run-approval-1"

    # Refresh via snapshot request bumps revision.
    snap_refresh = handler.handle_message(
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.snapshot.request",
            "req-snap-refresh",
            1900000005000,
            {"refresh": True},
        )
    )
    assert snap_refresh.payload["revision"] == 2

    # Command: select_row
    cmd_resp = handler.handle_message(
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.request",
            "req-select",
            1900000005000,
            {"action": "select_row", "row_id": "run-active-2"},
        )
    )
    assert cmd_resp.payload["accepted"] is True
    assert cmd_resp.payload["revision"] == 3
    assert cmd_resp.payload["snapshot"]["selected_row_id"] == "run-active-2"

    # Command: toggle_rail_section
    toggle_resp = handler.handle_message(
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.request",
            "req-toggle",
            1900000005000,
            {"action": "toggle_rail_section", "section_id": "details", "persist": False},
        )
    )
    assert toggle_resp.payload["accepted"] is True
    assert toggle_resp.payload["persisted"] is False
    assert toggle_resp.payload["snapshot"]["rail_preferences"]["details_open"] is True

    # Command: activate_control (unconnected returns accepted=False, reason=control_not_connected)
    ctrl_resp = handler.handle_message(
        ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.request",
            "req-ctrl",
            1900000005000,
            {"action": "activate_control", "control_id": "home-pause"},
        )
    )
    assert ctrl_resp.payload["accepted"] is False
    assert ctrl_resp.payload["reason"] == "control_not_connected"

    # Validation rejections
    bad_payloads = [
        {"action": "nope"},
        {"action": "select_row"},
        {"action": "select_row", "row_id": ""},
        {"action": "select_row", "row_id": "x" * (MAX_HOME_ID_CHARS + 1)},
        {"action": "select_row", "row_id": "bad\nrow"},
        {"action": "select_row", "row_id": "run-active-2", "section_id": "running"},
        {"action": "set_rail_section", "section_id": "unknown", "open": True},
        {"action": "set_rail_section", "section_id": "running"},
        {"action": "toggle_rail_section", "section_id": "running", "open": True},
        {"action": "activate_control", "control_id": "bad\x00id"},
        {"action": "refresh", "row_id": "run-active-2"},
    ]
    for bad in bad_payloads:
        msg = ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "home.command.request",
            "req-bad",
            1900000005000,
            bad,
        )
        with pytest.raises(ControlProtocolError):
            handler.handle_message(msg)


@pytest.mark.parametrize(
    "fixture_name",
    [
        "home_snapshot_response.json",
        "home_command_request.json",
        "home_command_response.json",
        "home_changed.json",
    ],
)
def test_home_shared_protocol_fixtures_roundtrip(fixture_name: str) -> None:
    raw = (_FIXTURES_DIR / fixture_name).read_bytes()
    msg = decode_control_frame(raw)
    reencoded = encode_control_frame(msg)
    assert decode_control_frame(reencoded[4:]) == msg
    assert json.loads(reencoded[4:].decode("utf-8")) == json.loads(raw.decode("utf-8"))


@pytest.mark.loopback_network
def test_home_changed_coalesces_and_requests_roundtrip_in_control_broker() -> None:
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
            await client.start()
            await broker.wait_connected("home-child-1", timeout=2.0)
            try:
                # Request/reply round-trip over the v3 broker.
                snap_reply = await broker.request(
                    "home-child-1", "home.snapshot.request", {}, timeout=5.0
                )
                assert snap_reply.message_type == "home.snapshot.response"
                assert snap_reply.payload["selected_row_id"] == "run-approval-1"

                cmd_reply = await broker.request(
                    "home-child-1",
                    "home.command.request",
                    {"action": "select_row", "row_id": "run-active-2"},
                    timeout=5.0,
                )
                assert cmd_reply.message_type == "home.command.response"
                assert cmd_reply.payload["accepted"] is True
                assert cmd_reply.payload["snapshot"]["selected_row_id"] == "run-active-2"

                # Burst of 20 home.changed events coalesces to the newest revision.
                for rev in range(1, 21):
                    await client.send_home_changed_event(
                        HomeChangedEvent(
                            revision=rev,
                            pending_approvals=1,
                            active_work_count=2,
                            selected_row_id="run-active-2",
                        ).to_payload()
                    )
                # Let the broker's reader loop drain all 20 frames before reading.
                await asyncio.sleep(0.05)
                received = await broker.next_event("home-child-1", timeout=2.0)
                assert received.message_type == "home.changed"
                assert received.payload["revision"] == 20
                with pytest.raises(TimeoutError):
                    await broker.next_event("home-child-1", timeout=0.05)
            finally:
                await client.aclose()
        finally:
            await broker.aclose()

    asyncio.run(_run())
