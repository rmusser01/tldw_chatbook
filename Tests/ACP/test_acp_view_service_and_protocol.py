"""Tests for app-free ACPViewService and v3 acp.* protocol surface (TASK-51260)."""

from __future__ import annotations

import asyncio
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
from tldw_chatbook.ACP_Interop.runtime_session import (
    ACPRuntimeSessionState,
    is_current_acp_session_record,
)
from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    CanvasControlClient,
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
        "or m == 'tldw_chatbook.Widgets' or m.startswith('tldw_chatbook.Widgets.') "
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


def test_acp_view_service_snapshot_single_read_and_starting_refusal() -> None:
    proc_reads = 0
    explicit_reads = 0

    def _read_proc() -> dict[str, Any]:
        nonlocal proc_reads
        proc_reads += 1
        return {
            "status": "starting",
            "launch_available": False,
            "stop_available": True,
            "recovery": "Starting ACP runtime...",
            "command_display": "acp",
        }

    def _read_explicit() -> ACPRuntimeSessionState:
        nonlocal explicit_reads
        explicit_reads += 1
        return ACPRuntimeSessionState(runtime_id="rt-1")

    service = ACPViewService(
        read_explicit_session_state=_read_explicit,
        read_process_snapshot=_read_proc,
        start_runtime_session=lambda *, title="x": pytest.fail("must not launch while starting"),
    )
    snap = service.snapshot()
    assert snap.process_status == "starting"
    assert proc_reads == 1
    assert explicit_reads == 1

    refused = service.launch(title="Again")
    assert refused.accepted is False
    assert refused.reason == "runtime_already_running"


def test_acp_protocol_128_char_session_id_preserves_target_id_invariant() -> None:
    long_sid = "s" * MAX_ACP_ID_CHARS
    state = ACPRuntimeSessionState(
        runtime_id="rt-1",
        runtime_label="Local ACP",
        runtime_version="1.0",
        session_id=long_sid,
        session_title="Long session",
        session_status="running",
        session_payload={"pid": 42},
    )
    service = ACPViewService(
        read_session_state=lambda: state,
        read_explicit_session_state=lambda: state,
    )
    handler = ACPProtocolHandler(service)
    reply = handler.handle_message(
        ACPCommandRequest(action="follow_in_console").to_control_message(
            "req-long-sid", FIXTURE_REQUEST_DEADLINE_MS
        )
    )
    parsed = ACPCommandResponse.from_control_message(
        decode_control_frame(encode_control_frame(reply)[4:])
    )
    assert parsed.accepted is True
    assert parsed.follow_intent is not None
    assert parsed.follow_intent.session_id == long_sid
    assert is_current_acp_session_record(parsed.follow_intent.target_id, long_sid)


@pytest.mark.asyncio
async def test_acp_protocol_handle_message_async_offloads_blocking_launch() -> None:
    started = threading.Event()
    release = threading.Event()

    def _slow_start(*, title: str = "ACP agent session") -> ACPRuntimeProcessResult:
        started.set()
        release.wait(timeout=2.0)
        return ACPRuntimeProcessResult(
            status=ACPRuntimeProcessStatus.RUNNING,
            recovery="running",
            session_state=ACPRuntimeSessionState(
                runtime_id="rt-1",
                session_id="s-1",
                session_title=title,
                session_status="running",
                session_payload={"pid": 55},
            ),
        )

    service = ACPViewService(
        read_process_snapshot=lambda: {
            "status": "configured",
            "launch_available": True,
            "stop_available": False,
            "recovery": "ok",
            "command_display": "acp",
        },
        start_runtime_session=_slow_start,
    )
    handler = ACPProtocolHandler(service)
    req = ACPCommandRequest(action="launch", title="Offloaded").to_control_message(
        "req-async", FIXTURE_REQUEST_DEADLINE_MS
    )
    task = asyncio.create_task(handler.handle_message_async(req))
    # Event loop must stay responsive while the blocking launch waits in worker thread.
    ticks = 0
    while not started.is_set() and ticks < 50:
        await asyncio.sleep(0.01)
        ticks += 1
    assert started.is_set()
    await asyncio.sleep(0.01)
    assert not task.done()
    release.set()
    reply = await task
    parsed = ACPCommandResponse.from_control_message(reply)
    assert parsed.accepted is True


@pytest.mark.loopback_network
def test_acp_changed_coalesces_independently_and_roundtrips_in_control_broker() -> None:
    async def _run() -> None:
        state_box: dict[str, Any] = {
            "session": ACPRuntimeSessionState(
                runtime_id="rt-1",
                runtime_label="Local ACP",
                runtime_version="1.0",
            ),
            "status": "configured",
            "launch_available": True,
            "stop_available": False,
            "recovery": "ACP runtime is configured.",
        }

        def _start(*, title: str = "ACP agent session") -> ACPRuntimeProcessResult:
            launched = ACPRuntimeSessionState(
                runtime_id="rt-1",
                runtime_label="Local ACP",
                runtime_version="1.0",
                session_id="sess-loop-1",
                session_title=title,
                session_status="running",
                session_payload={"pid": 321},
            )
            state_box["session"] = launched
            state_box["status"] = "running"
            state_box["launch_available"] = False
            state_box["stop_available"] = True
            state_box["recovery"] = "ACP runtime is running."
            return ACPRuntimeProcessResult(
                status=ACPRuntimeProcessStatus.RUNNING,
                recovery="ACP runtime is running.",
                session_state=launched,
            )

        service = ACPViewService(
            read_session_state=lambda: state_box["session"],
            read_explicit_session_state=lambda: state_box["session"],
            write_session_state=lambda s: state_box.__setitem__("session", s),
            read_process_snapshot=lambda: {
                "status": state_box["status"],
                "launch_available": state_box["launch_available"],
                "stop_available": state_box["stop_available"],
                "recovery": state_box["recovery"],
                "command_display": "acp --stdio",
            },
            start_runtime_session=_start,
        )
        handler = ACPProtocolHandler(service)
        broker = CanvasControlBroker(
            runtime_snapshot_id="0" * 64,
            max_queued_events=4,
        )
        await broker.start()
        try:
            launch = broker.issue_child("acp-child-1")
            client = CanvasControlClient(
                launch.environment,
                runtime_snapshot_id="0" * 64,
                handler=handler.handle_message_async,
            )
            with pytest.raises(ControlProtocolError, match="client_not_connected"):
                await client.send_acp_changed_event(
                    ACPChangedEvent(1, "configured", True, False, "").to_payload()
                )

            await client.start()
            await broker.wait_connected("acp-child-1", timeout=2.0)
            try:
                snap_reply = await broker.request(
                    "acp-child-1", "acp.snapshot.request", {}, timeout=5.0
                )
                snap = ACPSnapshotResponse.from_control_message(snap_reply)
                assert snap.process_status == "configured"

                cmd_reply = await broker.request(
                    "acp-child-1",
                    "acp.command.request",
                    {"action": "launch", "title": "Broker Agent"},
                    timeout=5.0,
                )
                cmd = ACPCommandResponse.from_control_message(cmd_reply)
                assert cmd.accepted is True
                assert cmd.snapshot is not None
                assert cmd.snapshot.session_id == "sess-loop-1"

                # Interleave 20 acp.changed bursts with home.changed & logs.changed:
                # each channel coalesces independently without overflowing the queue.
                for rev in range(1, 21):
                    await client.send_acp_changed_event(
                        ACPChangedEvent(
                            revision=rev,
                            process_status="running",
                            runtime_configured=True,
                            has_session_payload=True,
                            session_id="sess-loop-1",
                        ).to_payload()
                    )
                    if rev % 5 == 0:
                        await client.send_home_changed_event(
                            {
                                "revision": rev,
                                "pending_approvals": 0,
                                "active_work_count": 1,
                                "selected_row_id": "",
                            }
                        )
                        await client.send_logs_changed_event(
                            {
                                "revision": rev,
                                "total_buffered": rev,
                                "error_count": 0,
                                "paused": False,
                                "pending_while_paused": 0,
                            }
                        )

                # FIFO barrier: by the time the broker processes this snapshot reply,
                # every preceding child->parent push event has been queued and coalesced.
                barrier_reply = await broker.request(
                    "acp-child-1", "acp.snapshot.request", {}, timeout=5.0
                )
                assert barrier_reply.message_type == "acp.snapshot.response"
                seen: dict[str, ControlMessage] = {}
                for _ in range(3):
                    evt = await broker.next_event("acp-child-1", timeout=2.0)
                    seen[evt.message_type] = evt

                assert set(seen) == {"acp.changed", "home.changed", "logs.changed"}
                acp_evt = ACPChangedEvent.from_control_message(seen["acp.changed"])
                assert acp_evt.revision == 20
                assert acp_evt.session_id == "sess-loop-1"
            finally:
                await client.aclose()
        finally:
            await broker.aclose()

    asyncio.run(_run())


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

    # Non-follow action carrying invalid follow_intent returns invalid_payload_field (parity with Rust).
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-wrong-action-bad-intent",
                None,
                dict(follow_payload, action="launch", follow_intent=bad_intent),
            )
        )
    assert err.value.code == "invalid_payload_field"

    # Rejected follow_in_console must not carry follow_intent.
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-rejected-intent",
                None,
                dict(follow_payload, accepted=False),
            )
        )
    assert err.value.code == "invalid_payload_field"

    # Nested snapshot/follow_intent missing or unknown keys surface exact key error codes.
    nested_missing_snap = dict(follow_payload["snapshot"])
    del nested_missing_snap["title_state"]
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-nested-missing",
                None,
                dict(follow_payload, snapshot=nested_missing_snap),
            )
        )
    assert err.value.code == "missing_payload_field"

    nested_extra_intent = dict(follow_payload["follow_intent"], extra_key="nope")
    with pytest.raises(ControlProtocolError) as err:
        ACPCommandResponse.from_control_message(
            ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "acp.command.response",
                "req-nested-extra",
                None,
                dict(follow_payload, follow_intent=nested_extra_intent),
            )
        )
    assert err.value.code == "unknown_payload_field"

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
