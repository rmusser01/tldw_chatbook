"""Tests for ADR-385 Console Q6 wire protocol, relay cutover, and shared fixtures (TASK-51251)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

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
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore, ConsoleMessageRole
from tldw_chatbook.Chat.console_protocol_fixtures import (
    _canonical_json,
    build_console_protocol_fixtures,
)
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import ConsoleRemoteProjection
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Logs.shell_host_bridge import LogsShellHostBridge
from tldw_chatbook.Utils.logs_service import LogsViewService
from tldw_chatbook.Web_Server.served_console_app import _handle_served_control_request
from tldw_chatbook.Web_Server.served_relay_publisher import ServedRelayPublisher

_FIXTURE_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "protocol" / "console"
)


def _make_runtime_and_projection() -> tuple[
    ConsoleChatStore,
    ConsoleRuntime,
    ConsoleHostIdentity,
    ConsoleEventBuffer,
    ConsoleRemoteProjection,
    object,
]:
    app = SimpleNamespace()
    store = ConsoleChatStore()
    session = store.create_session(title="Q6 Wire Test")
    store.active_session_id = session.id
    controller = ConsoleChatController(store=store, provider_gateway=None)
    runtime = ConsoleRuntime(app)  # type: ignore[arg-type]
    runtime._chat_store = store
    runtime._chat_controller = controller
    identity = ConsoleHostIdentity(server_epoch="epoch-wire-1", console_id="console-wire-1")
    events = ConsoleEventBuffer(limit=64)
    projection = ConsoleRemoteProjection(runtime, identity, events)
    runtime._remote_projection = projection
    return store, runtime, identity, events, projection, session


@pytest.mark.unit
def test_console_protocol_golden_fixtures_are_deterministic_and_lf_only() -> None:
    """Every checked-in Console fixture matches the generator byte-for-byte with LF endings."""
    expected = build_console_protocol_fixtures()
    assert expected
    for filename, payload in expected.items():
        path = _FIXTURE_DIR / filename
        assert path.is_file(), f"missing Console fixture {filename}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {filename}"
        assert raw.decode("utf-8") == _canonical_json(payload), (
            f"fixture drift in {filename}; regenerate via "
            "python -m tldw_chatbook.Chat.console_protocol_fixtures"
        )
        if filename != "console_invalid_messages.json":
            msg = ControlMessage(
                payload["version"],
                payload["type"],
                payload["request_id"],
                payload["deadline_ms"],
                payload["payload"],
            )
            decoded = decode_control_frame(encode_control_frame(msg)[4:])
            assert decoded.message_type == payload["type"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_served_console_app_handles_reply_tail_request_and_invalid_fixtures() -> None:
    """console.reply_tail.request serves bounded incremental tails, reset signals, and strict errors."""
    store, runtime, identity, _events, projection, session = _make_runtime_and_projection()
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="")
    store.append_stream_chunk(msg.id, "Hello")
    store.append_stream_chunk(msg.id, ", Q6!")

    fake_app = SimpleNamespace(
        console_runtime=runtime,
        served_canvas_control=SimpleNamespace(host_identity=identity),
        served_canvas_handler=MagicMock(),
    )
    target = {
        "server_epoch": identity.server_epoch,
        "console_id": identity.console_id,
        "session_id": session.id,
        "incarnation_id": session.incarnation_id,
    }
    prefix_sha = hashlib.sha256(b"Hello").hexdigest()

    request = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "console.reply_tail.request",
        "req-tail-1",
        1_900_000_000_000,
        {
            "request": {
                "target": target,
                "message_id": msg.id,
                "after_offset": 5,
                "max_chars": 256,
                "expected_prefix_sha256": prefix_sha,
            }
        },
    )
    response = await _handle_served_control_request(fake_app, request)
    assert response.message_type == "console.reply_tail.response"
    decoded = decode_control_frame(encode_control_frame(response)[4:])
    tail = decoded.payload["tail"]
    assert tail["offset"] == 5
    assert tail["delta"] == ", Q6!"
    assert tail["total_chars"] == 10
    assert tail["reset_required"] is False
    assert tail["has_more"] is False

    # Mismatched expected_prefix_sha256 triggers reset_required=True from offset 0.
    reset_req = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "console.reply_tail.request",
        "req-tail-2",
        1_900_000_000_000,
        {
            "request": {
                "target": target,
                "message_id": msg.id,
                "after_offset": 5,
                "expected_prefix_sha256": "f" * 64,
            }
        },
    )
    reset_resp = await _handle_served_control_request(fake_app, reset_req)
    assert reset_resp.payload["tail"]["reset_required"] is True
    assert reset_resp.payload["tail"]["offset"] == 0
    assert reset_resp.payload["tail"]["delta"] == "Hello, Q6!"

    # Verify every invalid fixture case is rejected with the exact wire error code.
    invalid_data = json.loads(
        (_FIXTURE_DIR / "console_invalid_messages.json").read_text(encoding="utf-8")
    )
    for case in invalid_data["cases"]:
        if case["message_type"] == "console.changed":
            bad_frame = json.dumps(
                {
                    "version": CONTROL_PROTOCOL_VERSION,
                    "type": "console.changed",
                    "request_id": "bad-evt-1",
                    "deadline_ms": None,
                    "payload": case["payload"],
                }
            ).encode("utf-8")
            with pytest.raises(ControlProtocolError) as exc_info:
                decode_control_frame(bad_frame)
            assert exc_info.value.code == case["expected_error"], case["name"]
        else:
            bad_req = ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                case["message_type"],
                "bad-req-1",
                1_900_000_000_000,
                case["payload"],
            )
            with pytest.raises(ControlProtocolError) as exc_info:
                await _handle_served_control_request(fake_app, bad_req)
            assert exc_info.value.code == case["expected_error"], case["name"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_served_relay_publisher_pushes_q6_append_immediately_without_waiting_on_timer() -> None:
    """ADR-385 Q6: ServedRelayPublisher delivers console.changed immediately on reply append."""
    store, _runtime, _identity, _events, projection, session = _make_runtime_and_projection()
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="")

    delivered: list[tuple[str, dict]] = []
    got_event = asyncio.Event()

    class _FakeClient:
        async def send_relay_event(self, message_type: str, payload: dict) -> None:
            delivered.append((message_type, dict(payload)))
            got_event.set()

    # Deliberately huge poll_interval (10 s) proves delivery does NOT wait on timer.
    publisher = ServedRelayPublisher(_FakeClient(), poll_interval=10.0)
    publisher.attach(projection_source=lambda: projection)
    try:
        # Let _poll_projection run its initial attach step.
        await asyncio.sleep(0.02)
        assert projection._reply_append_unsub is not None

        started = time.monotonic()

        def _worker_append() -> None:
            store.append_stream_chunk(msg.id, "fast token ")
            store.append_stream_chunk(msg.id, "burst")

        worker = threading.Thread(target=_worker_append)
        worker.start()
        worker.join(timeout=2.0)

        await asyncio.wait_for(got_event.wait(), timeout=1.0)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
        assert delivered
        assert delivered[-1][0] == "console.changed"
        assert "sequence" in delivered[-1][1]
        assert "fast token" not in json.dumps(delivered)
    finally:
        await publisher.aclose()
        assert projection._reply_append_unsub is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_served_relay_publisher_coalesces_100_chunks_without_per_token_poll_changes() -> None:
    """100+ rapid Q6 token appends must not call poll_changes per token or overflow projection.events."""
    store, _runtime, _identity, events, projection, session = _make_runtime_and_projection()
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="")

    delivered: list[tuple[str, dict]] = []
    poll_calls = 0
    original_poll_changes = projection.poll_changes

    def _counting_poll_changes() -> bool:
        nonlocal poll_calls
        poll_calls += 1
        return original_poll_changes()

    projection.poll_changes = _counting_poll_changes  # type: ignore[method-assign]

    class _FakeClient:
        async def send_relay_event(self, message_type: str, payload: dict) -> None:
            delivered.append((message_type, dict(payload)))

    publisher = ServedRelayPublisher(_FakeClient(), poll_interval=10.0)
    publisher.attach(projection_source=lambda: projection)
    try:
        await asyncio.sleep(0.02)
        for i in range(120):
            store.append_stream_chunk(msg.id, f"t{i} ")
        await asyncio.sleep(0.05)

        assert events.read(0).reset_required is False
        assert poll_calls <= 2, f"poll_changes ran {poll_calls} times during Q6 token burst"
        assert delivered
        assert all(kind == "console.changed" for kind, _ in delivered)
        assert delivered[-1][1]["sequence"] == events.sequence
        assert delivered[-1][1].get("reset_required") is not True
    finally:
        await publisher.aclose()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_served_relay_publisher_forwards_reset_required_from_projection_overflow() -> None:
    """When projection.events overflows between pushes, ServedRelayPublisher forwards reset_required=True."""
    _store, _runtime, _identity, _events, projection, _session = _make_runtime_and_projection()
    small_events = ConsoleEventBuffer(limit=4)
    projection.events = small_events

    delivered: list[tuple[str, dict]] = []

    class _FakeClient:
        async def send_relay_event(self, message_type: str, payload: dict) -> None:
            delivered.append((message_type, dict(payload)))

    publisher = ServedRelayPublisher(_FakeClient(), poll_interval=0.02)
    # Pre-seed more events than buffer capacity before attach so read(0) requires reset.
    for idx in range(10):
        small_events.publish("run.status", {"idx": idx})

    publisher.attach(projection_source=lambda: projection)
    try:
        deadline = time.monotonic() + 1.0
        while not delivered and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert delivered
        assert delivered[0][0] == "console.changed"
        assert delivered[0][1].get("reset_required") is True
        assert 10 <= delivered[0][1]["sequence"] <= small_events.sequence
    finally:
        await publisher.aclose()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_shell_host_bridge_unwired_console_returns_authority_unavailable_and_post_close_noop() -> None:
    """Unwired LogsShellHostBridge reports authority_unavailable and ignores post-close publishes."""
    bridge = LogsShellHostBridge(
        {
            "CHATBOOK_CANVAS_CONTROL_HOST": "127.0.0.1",
            "CHATBOOK_CANVAS_CONTROL_PORT": "1",
            "CHATBOOK_CANVAS_CONTROL_CHILD_ID": "child-unwired",
            "CHATBOOK_CANVAS_CONTROL_SECRET": "x" * 32,
            "CHATBOOK_CANVAS_CONTROL_VERSION": str(CONTROL_PROTOCOL_VERSION),
        },
        logs_service=LogsViewService(),
        runtime_snapshot_id="c" * 64,
        console_handler=None,
    )
    req = ControlMessage(
        CONTROL_PROTOCOL_VERSION,
        "console.snapshot.request",
        "req-unwired-1",
        1_900_000_000_000,
        {"request": {}},
    )
    with pytest.raises(ControlProtocolError) as exc_info:
        await bridge._handle_control_message(req)
    assert exc_info.value.code == "authority_unavailable"

    # Closing clears loop/client so subsequent publish_console_changed is a safe no-op.
    await bridge.close()
    bridge.publish_console_changed(99, reset_required=True)
    assert bridge._console_flush_task is None


@pytest.mark.unit
@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_control_broker_coalesces_console_changed_bursts_without_starving_approvals() -> None:
    """ADR-385 Rule 4: 100 rapid console.changed events coalesce without overflowing or dropping approvals."""
    snapshot_id = "a" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        child_id = "child-q6-coalesce"
        env = broker.issue_child(child_id).environment

        async def _noop_handler(message: ControlMessage) -> ControlMessage:
            return ControlMessage(
                CONTROL_PROTOCOL_VERSION,
                "health.response",
                message.request_id,
                None,
                {"status": "ok"},
            )

        client = CanvasControlClient(
            env, runtime_snapshot_id=snapshot_id, handler=_noop_handler
        )
        await client.start()
        try:
            await broker.wait_connected(child_id, timeout=2.0)
            await client.send_relay_event(
                "relay.approval.raised",
                {
                    "round_id": "round-1",
                    "session_id": "sess-1",
                    "calls": [],
                    "timeout_seconds": 30,
                },
            )
            for seq in range(1, 101):
                await client.send_relay_event("console.changed", {"sequence": seq})

            # Wait briefly for all frames to land in the broker's host_events buffer.
            deadline = time.monotonic() + 2.0
            events_buf = broker.console_events(child_id)
            while events_buf.sequence < 101 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)

            batch = events_buf.read(0)
            assert batch.reset_required is False
            kinds = [ev["kind"] for ev in batch.events]
            assert "relay.approval.raised" in kinds
            assert kinds.count("console.changed") == 1
            console_ev = next(ev for ev in batch.events if ev["kind"] == "console.changed")
            assert console_ev["payload"]["sequence"] == 100
        finally:
            await client.aclose()
    finally:
        await broker.aclose()


@pytest.mark.unit
@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_shell_host_bridge_dispatches_console_rpcs_and_coalesces_console_changed() -> None:
    """LogsShellHostBridge routes console.* RPCs to console_handler and coalesces console.changed."""
    store, runtime, identity, _events, projection, session = _make_runtime_and_projection()
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="")
    store.append_stream_chunk(msg.id, "Bridge reply")

    fake_app = SimpleNamespace(
        console_runtime=runtime,
        served_canvas_control=SimpleNamespace(host_identity=identity),
        served_canvas_handler=MagicMock(),
    )

    snapshot_id = "b" * 64
    broker = CanvasControlBroker(runtime_snapshot_id=snapshot_id)
    await broker.start()
    try:
        child_id = "child-shell-console"
        env = broker.issue_child(child_id).environment
        bridge = LogsShellHostBridge(
            env,
            logs_service=LogsViewService(),
            runtime_snapshot_id=snapshot_id,
            console_handler=lambda req: _handle_served_control_request(fake_app, req),
        )
        await bridge.start()
        try:
            await broker.wait_connected(child_id, timeout=2.0)
            target = ConsoleTarget(
                server_epoch=identity.server_epoch,
                console_id=identity.console_id,
                session_id=session.id,
                incarnation_id=session.incarnation_id,
            ).model_dump(exclude_none=True)
            tail_resp = await broker.request(
                child_id,
                "console.reply_tail.request",
                {"request": {"target": target, "message_id": msg.id, "after_offset": 0}},
                timeout=2.0,
            )
            assert tail_resp.payload["tail"]["delta"] == "Bridge reply"

            # Coalesced console.changed preserves reset_required=True across bursts.
            bridge.publish_console_changed(1, reset_required=True)
            bridge.publish_console_changed(2, reset_required=False)
            evt = await broker.next_event(child_id, timeout=2.0)
            assert evt.message_type == "console.changed"
            assert evt.payload.get("reset_required") is True
            buffered = broker.console_events(child_id).read(0).events
            assert len(buffered) == 1
            assert buffered[0]["payload"] == {"sequence": 2, "reset_required": True}
        finally:
            await bridge.close()
    finally:
        await broker.aclose()
