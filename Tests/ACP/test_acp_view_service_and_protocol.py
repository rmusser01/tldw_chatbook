"""Tests for app-free ACPViewService and v3 acp.* protocol surface (TASK-51260)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.ACP_Interop.acp_view_service import (
    ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP,
    ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP,
    ACPViewService,
    format_acp_display_status,
)
from tldw_chatbook.ACP_Interop.protocol import (
    ACP_PROTOCOL_SCHEMA_VERSION,
    FIXTURE_REQUEST_DEADLINE_MS,
    MAX_ACP_ID_CHARS,
    MAX_ACP_TITLE_CHARS,
    ACPChangedEvent,
    ACPCommandRequest,
    ACPCommandResponse,
    ACPProtocolHandler,
    ACPSnapshotRequest,
    ACPSnapshotResponse,
    export_acp_protocol_fixtures,
)
from tldw_chatbook.ACP_Interop.runtime_process import (
    ACPRuntimeProcessResult,
    ACPRuntimeProcessStatus,
)
from tldw_chatbook.ACP_Interop.runtime_session import ACPRuntimeSessionState
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "Tests" / "fixtures" / "protocol" / "acp"


def test_acp_service_and_protocol_import_without_textual_or_ui() -> None:
    """Verify ADR-385 Rule 5 Step 1/2: zero Textual or UI.* imports at runtime."""
    script = (
        "import sys; "
        "import tldw_chatbook.ACP_Interop.acp_view_service; "
        "import tldw_chatbook.ACP_Interop.protocol; "
        "bad = [m for m in sys.modules if m == 'textual' or m.startswith('textual.') "
        "or m == 'tldw_chatbook.UI' or m.startswith('tldw_chatbook.UI.') "
        "or m == 'tldw_chatbook.app']; "
        "assert not bad, f'forbidden imports loaded: {bad}'"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_format_acp_display_status() -> None:
    assert format_acp_display_status("not_configured") == "Not configured"
    assert format_acp_display_status("running") == "Running"
    assert format_acp_display_status("") == "Unknown"


def test_acp_view_service_not_configured_and_revision_monotonic() -> None:
    service = ACPViewService()
    snap1 = service.snapshot()
    snap2 = service.snapshot()

    assert snap1.revision == 1
    assert snap2.revision == 1
    assert snap1.runtime_configured is False
    assert snap1.has_session_payload is False
    assert snap1.process_status == "not_configured"
    assert snap1.title_state == "Runtime needed"
    assert snap1.session_detail_title == "Runtime Setup"
    assert snap1.launch_available is False
    assert snap1.stop_available is False
    assert snap1.pending_launch is None


def test_acp_view_service_explicit_state_overrides_unconfigured_manager() -> None:
    explicit = ACPRuntimeSessionState(
        runtime_id="codex-local",
        runtime_label="Codex local ACP",
        runtime_version="0.2",
    )
    service = ACPViewService(
        read_explicit_session_state=lambda: explicit,
        read_process_snapshot=lambda: {
            "status": "not_configured",
            "launch_available": False,
            "stop_available": False,
            "recovery": "none",
            "command_display": "not configured",
        },
    )
    snap = service.snapshot()
    assert snap.runtime_configured is True
    assert snap.has_session_payload is False
    assert snap.process_status == "configured"
    assert snap.command_display == "Codex local ACP"
    assert snap.title_state == "Runtime ready"
    assert snap.session_detail_title == "Runtime Ready"


def test_acp_view_service_lifecycle_commands_and_refusals() -> None:
    box: dict[str, Any] = {
        "session": ACPRuntimeSessionState(
            runtime_id="rt-1",
            runtime_label="Local ACP",
            runtime_version="1.0",
        ),
        "status": "configured",
        "launch_available": True,
        "stop_available": False,
        "recovery": "Ready to launch.",
    }
    opened_payloads: list[dict[str, Any]] = []

    def _read_proc() -> dict[str, Any]:
        return {
            "status": box["status"],
            "launch_available": box["launch_available"],
            "stop_available": box["stop_available"],
            "recovery": box["recovery"],
            "command_display": "acp --stdio",
        }

    def _start(*, title: str = "ACP agent session") -> ACPRuntimeProcessResult:
        state = ACPRuntimeSessionState(
            runtime_id="rt-1",
            runtime_label="Local ACP",
            runtime_version="1.0",
            session_id="sess-99",
            session_title=title,
            session_status="running",
            session_payload={
                "pid": 9001,
                "started_at": "2026-12-29T23:00:00+00:00",
            },
        )
        box["session"] = state
        box["status"] = "running"
        box["launch_available"] = False
        box["stop_available"] = True
        box["recovery"] = "ACP runtime is running."
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.RUNNING,
            recovery="ACP runtime is running.",
            session_state=state,
        )

    def _stop() -> ACPRuntimeProcessResult:
        state = ACPRuntimeSessionState(
            runtime_id="rt-1",
            runtime_label="Local ACP",
            runtime_version="1.0",
        )
        box["session"] = state
        box["status"] = "stopped"
        box["launch_available"] = True
        box["stop_available"] = False
        box["recovery"] = "ACP runtime stopped."
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.STOPPED,
            recovery="ACP runtime stopped.",
            session_state=state,
        )

    service = ACPViewService(
        read_session_state=lambda: box["session"],
        read_explicit_session_state=lambda: box["session"],
        write_session_state=lambda s: box.__setitem__("session", s),
        read_process_snapshot=_read_proc,
        start_runtime_session=_start,
        stop_runtime=_stop,
        open_console_live_work=lambda payload: opened_payloads.append(dict(payload)),
    )

    # Initial configured snapshot: stop & follow are refused.
    stop_early = service.stop()
    assert stop_early.accepted is False
    assert stop_early.reason == "runtime_not_running"

    follow_early = service.follow_in_console()
    assert follow_early.accepted is False
    assert follow_early.reason == "no_session_payload"
    assert follow_early.message == ACP_SESSION_FOLLOW_UNAVAILABLE_TOOLTIP

    # Launch succeeds and bumps revision.
    launched = service.launch(title="Coder")
    assert launched.accepted is True
    assert launched.status == "running"
    assert launched.severity == "information"
    assert launched.snapshot.process_id == 9001
    assert launched.snapshot.session_id == "sess-99"
    assert launched.revision > stop_early.revision

    # Second launch while running is refused, whereas restart succeeds.
    dup = service.launch(title="Coder 2")
    assert dup.accepted is False
    assert dup.reason == "runtime_already_running"

    restarted = service.restart(title="Coder 2")
    assert restarted.accepted is True
    assert restarted.snapshot.session_display_name == "Coder 2"

    # Follow in Console succeeds and emits intent + invokes handoff callback.
    followed = service.follow_in_console()
    assert followed.accepted is True
    assert followed.follow_intent is not None
    assert followed.follow_intent.destination == "chat"
    assert followed.follow_intent.target_id == "local:acp_session:sess-99"
    assert len(opened_payloads) == 1
    assert opened_payloads[0]["source"] == "ACP"

    # Stop succeeds and clears session payload.
    stopped = service.stop()
    assert stopped.accepted is True
    assert stopped.status == "stopped"
    assert stopped.snapshot.has_session_payload is False


def test_acp_view_service_unavailable_and_error_refusals() -> None:
    empty = ACPViewService()
    assert empty.launch().reason == "runtime_launch_unavailable"
    assert empty.stop().reason == "runtime_stop_unavailable"
    follow = empty.follow_in_console()
    assert follow.accepted is False
    assert follow.message == ACP_CONSOLE_FOLLOW_UNAVAILABLE_TOOLTIP

    def _boom_start(*, title: str = "x") -> Any:
        raise OSError("spawn failed")

    def _boom_stop() -> Any:
        raise OSError("kill failed")

    failing = ACPViewService(
        read_process_snapshot=lambda: {
            "status": "running",
            "launch_available": True,
            "stop_available": True,
            "recovery": "running",
            "command_display": "acp",
        },
        start_runtime_session=_boom_start,
        stop_runtime=_boom_stop,
    )
    res_restart = failing.restart(title="x")
    assert res_restart.accepted is False
    assert res_restart.reason == "runtime_launch_failed"
    assert "OSError" in res_restart.message

    res_stop = failing.stop()
    assert res_stop.accepted is False
    assert res_stop.reason == "runtime_stop_failed"


def test_acp_view_service_serializes_concurrent_launches() -> None:
    running = False
    start_calls = 0
    entered = threading.Event()
    release = threading.Event()

    def _read_proc() -> dict[str, Any]:
        return {
            "status": "running" if running else "configured",
            "launch_available": not running,
            "stop_available": running,
            "recovery": "ok",
            "command_display": "acp",
        }

    def _start(*, title: str = "ACP agent session") -> ACPRuntimeProcessResult:
        nonlocal running, start_calls
        start_calls += 1
        entered.set()
        release.wait(timeout=2.0)
        running = True
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.RUNNING,
            recovery="running",
            session_state=ACPRuntimeSessionState(
                runtime_id="rt-1",
                session_id="s-1",
                session_title=title,
                session_status="running",
                session_payload={"pid": 111},
            ),
        )

    service = ACPViewService(
        read_process_snapshot=_read_proc,
        start_runtime_session=_start,
    )
    results: list[Any] = []

    t1 = threading.Thread(target=lambda: results.append(service.launch(title="A")))
    t2 = threading.Thread(target=lambda: results.append(service.launch(title="B")))
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert start_calls == 1
    assert sorted(r.accepted for r in results) == [False, True]
    refused = next(r for r in results if not r.accepted)
    assert refused.reason == "runtime_already_running"


def test_acp_view_service_rejects_out_of_range_process_id() -> None:
    for bad_pid in (-1, True, 0x1_0000_0000, "1234"):
        state = ACPRuntimeSessionState(
            runtime_id="rt-1",
            session_id="s-1",
            session_status="running",
            session_payload={"pid": bad_pid},
        )
        svc = ACPViewService(read_session_state=lambda s=state: s)
        assert svc.snapshot().process_id is None


@pytest.mark.asyncio
async def test_acp_protocol_handler_roundtrip_and_wire_id_projection() -> None:
    dirty_state = ACPRuntimeSessionState(
        runtime_id="bad\x1b" + "x" * 200,
        runtime_label="Dirty Runtime",
        runtime_version="1.0",
        session_id="sess\x00" + "y" * 200,
        session_title="Dirty Session",
        session_status="running",
        session_payload={"pid": 77, "started_at": "2026-12-29T00:00:00Z"},
    )
    service = ACPViewService(
        read_session_state=lambda: dirty_state,
        read_explicit_session_state=lambda: dirty_state,
    )
    handler = ACPProtocolHandler(service)

    req = ACPSnapshotRequest(refresh=True).to_control_message(
        "req-1", FIXTURE_REQUEST_DEADLINE_MS
    )
    reply = await handler.handle_message_async(req)
    wire = encode_control_frame(reply)
    decoded = decode_control_frame(wire[4:])
    snap = ACPSnapshotResponse.from_control_message(decoded)
    assert snap.schema_version == ACP_PROTOCOL_SCHEMA_VERSION
    assert snap.runtime_id.startswith("aid:")
    assert snap.session_id.startswith("aid:")
    assert snap.process_id == 77

    refresh_req = ACPCommandRequest(action="refresh").to_control_message(
        "req-2", FIXTURE_REQUEST_DEADLINE_MS
    )
    refresh_reply = handler.handle_message(refresh_req)
    parsed_cmd = ACPCommandResponse.from_control_message(
        decode_control_frame(encode_control_frame(refresh_reply)[4:])
    )
    assert parsed_cmd.accepted is True
    assert parsed_cmd.snapshot == snap

    evt_msg = handler.changed_event_from_snapshot(service.snapshot()).to_control_message(
        "evt-1"
    )
    evt = ACPChangedEvent.from_control_message(
        decode_control_frame(encode_control_frame(evt_msg)[4:])
    )
    assert evt.revision == snap.revision
    assert evt.session_id == snap.session_id


def test_acp_protocol_strict_negative_validation() -> None:
    # Null optional refresh on snapshot request.
    with pytest.raises(ControlProtocolError) as exc:
        ACPSnapshotRequest.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.snapshot.request",
                "req-null",
                FIXTURE_REQUEST_DEADLINE_MS,
                {"refresh": None},
            )
        )
    assert exc.value.code == "invalid_payload_field"

    bad_commands: list[tuple[dict[str, Any], str]] = [
        ({"action": "bogus"}, "invalid_acp_action"),
        ({"action": "launch", "title": ""}, "invalid_acp_title"),
        ({"action": "launch", "title": "   "}, "invalid_acp_title"),
        (
            {"action": "launch", "title": "é" * (MAX_ACP_TITLE_CHARS + 1)},
            "invalid_acp_title",
        ),
        ({"action": "restart", "title": "bad\ntitle"}, "invalid_acp_title"),
        ({"action": "launch", "title": "bad\x7fdel"}, "invalid_acp_title"),
        ({"action": "launch", "title": "bad\u009bcsi"}, "invalid_acp_title"),
        ({"action": "stop", "title": "nope"}, "invalid_payload_field"),
        ({"action": "follow_in_console", "title": "nope"}, "invalid_payload_field"),
        ({"action": "refresh", "title": "nope"}, "invalid_payload_field"),
    ]
    for payload, expected_code in bad_commands:
        msg = ControlMessage(
            CONTROL_PROTOCOL_VERSION,
            "acp.command.request",
            "req-bad",
            FIXTURE_REQUEST_DEADLINE_MS,
            payload,
        )
        with pytest.raises(ControlProtocolError) as err:
            ACPCommandRequest.from_control_message(msg)
        assert err.value.code == expected_code

    # Schema version validation parity with Rust.
    fixtures = export_acp_protocol_fixtures()
    snap_payload = dict(fixtures["acp_snapshot_response.json"]["payload"])
    for bad_ver, expected_code in [
        (5_000_000_000, "unsupported_acp_schema_version"),
        (2, "unsupported_acp_schema_version"),
        (-1, "invalid_payload_field"),
        (True, "invalid_payload_field"),
        ("1", "invalid_payload_field"),
    ]:
        mut = dict(snap_payload, schema_version=bad_ver)
        with pytest.raises(ControlProtocolError) as err:
            ACPSnapshotResponse.from_payload(mut)
        assert err.value.code == expected_code

    # Bad status, oversized session_id, control char in runtime_id, u32 overflow pid.
    with pytest.raises(ControlProtocolError) as err:
        ACPSnapshotResponse.from_payload(dict(snap_payload, process_status="bogus"))
    assert err.value.code == "invalid_acp_status"

    with pytest.raises(ControlProtocolError) as err:
        ACPSnapshotResponse.from_payload(
            dict(snap_payload, session_id="s" * (MAX_ACP_ID_CHARS + 1))
        )
    assert err.value.code == "invalid_acp_session_id"

    with pytest.raises(ControlProtocolError) as err:
        ACPSnapshotResponse.from_payload(dict(snap_payload, runtime_id="bad\x1bansi"))
    assert err.value.code == "invalid_acp_runtime_id"

    with pytest.raises(ControlProtocolError) as err:
        ACPSnapshotResponse.from_payload(dict(snap_payload, process_id=5_000_000_000))
    assert err.value.code == "invalid_payload_field"

    # Command response invariants.
    follow_payload = dict(fixtures["acp_command_follow_response.json"]["payload"])
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-rev",
                None,
                dict(follow_payload, revision=99),
            )
        )
    assert err.value.code == "invalid_payload_field"

    bad_intent = dict(follow_payload["follow_intent"], destination="settings")
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-dest",
                None,
                dict(follow_payload, follow_intent=bad_intent),
            )
        )
    assert err.value.code == "invalid_acp_destination"

    # acp.changed negative check.
    with pytest.raises(ControlProtocolError) as err:
        ACPChangedEvent.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.changed",
                "evt-bad",
                None,
                {
                    "revision": 2,
                    "process_status": "running",
                    "runtime_configured": True,
                    "has_session_payload": True,
                    "session_id": "bad\u009bcsi",
                },
            )
        )
    assert err.value.code == "invalid_acp_session_id"


def test_acp_golden_fixtures_are_byte_exact_and_roundtrip() -> None:
    expected = export_acp_protocol_fixtures()
    assert FIXTURES_DIR.is_dir()
    disk_files = sorted(p.name for p in FIXTURES_DIR.glob("*.json"))
    assert disk_files == sorted(expected.keys())

    for name, expected_dict in expected.items():
        raw_text = (FIXTURES_DIR / name).read_text(encoding="utf-8")
        canonical = (
            json.dumps(expected_dict, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n"
        )
        assert raw_text == canonical, f"fixture drift in {name}"
        raw_bytes = raw_text.encode("utf-8")
        msg = decode_control_frame(raw_bytes)
        if msg.message_type == "acp.snapshot.response":
            ACPSnapshotResponse.from_control_message(msg)
        elif msg.message_type == "acp.command.request":
            ACPCommandRequest.from_control_message(msg)
        elif msg.message_type == "acp.command.response":
            ACPCommandResponse.from_control_message(msg)
        elif msg.message_type == "acp.changed":
            ACPChangedEvent.from_control_message(msg)
        else:
            pytest.fail(f"unexpected fixture message_type {msg.message_type}")
