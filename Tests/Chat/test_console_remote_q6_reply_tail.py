"""Contract tests for ADR-385 Rule 4 & Rule 8 Q6 (event-on-append + target-checked reply tail)."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_remote_models import (
    ConsoleEventBuffer,
    ConsoleHostIdentity,
    ConsoleTarget,
)
from tldw_chatbook.Chat.console_remote_projection import (
    LATEST_MESSAGE_BYTES,
    ConsoleRemoteProjection,
)
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.Chat.console_setup_probe_observer import (
    OBSERVERS_ATTRIBUTE,
    subscribe_stream_chunks,
)


def _make_projection() -> tuple[
    ConsoleChatStore,
    ConsoleChatController,
    ConsoleRuntime,
    ConsoleHostIdentity,
    ConsoleEventBuffer,
    ConsoleRemoteProjection,
    object,
]:
    app = SimpleNamespace()
    store = ConsoleChatStore()
    session = store.create_session(title="Q6 Streaming Session")
    store.active_session_id = session.id
    controller = ConsoleChatController(store=store, provider_gateway=MagicMock())
    runtime = ConsoleRuntime(app)  # type: ignore[arg-type]
    runtime._chat_store = store
    runtime._chat_controller = controller
    identity = ConsoleHostIdentity(server_epoch="epoch-q6", console_id="console-q6")
    events = ConsoleEventBuffer(limit=64)
    projection = ConsoleRemoteProjection(runtime, identity, events)
    return store, controller, runtime, identity, events, projection, session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reply_append_publishes_immediate_content_free_event_and_read_reply_tail_streams_incrementally() -> (
    None
):
    """ADR-385 Q6: append_stream_chunk immediately wakes wait_changed without leaking text, and read_reply_tail streams chunks."""
    store, _controller, _runtime, identity, events, projection, session = _make_projection()
    msg = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )
    target = ConsoleTarget(
        server_epoch=identity.server_epoch,
        console_id=identity.console_id,
        session_id=session.id,
        incarnation_id=session.incarnation_id,
    )

    assert projection.attach_reply_append_stream() is True
    try:
        cursor = events.sequence
        waiter = asyncio.create_task(events.wait_changed(cursor))
        await asyncio.sleep(0)

        # Append from a background worker thread (real streaming path).
        worker_err: list[BaseException] = []

        def _append_off_loop() -> None:
            try:
                store.append_stream_chunk(msg.id, "Hello ")
                store.append_stream_chunk(msg.id, "from Q6!")
            except BaseException as exc:  # noqa: BLE001
                worker_err.append(exc)

        t = threading.Thread(target=_append_off_loop)
        t.start()
        t.join(timeout=5.0)
        assert worker_err == []

        await asyncio.wait_for(waiter, timeout=2.0)
        batch = projection.subscribe(cursor)
        assert len(batch.events) >= 1
        # Event payload must carry ZERO reply text content (ADR-385 Rule 4 Q6).
        for evt in batch.events:
            assert evt["kind"] == "console.changed"
            assert evt["payload"]["reason"] == "reply_append"
            assert evt["payload"]["session_id"] == session.id
            assert evt["payload"]["message_id"] == msg.id
            assert "Hello" not in str(evt)
            assert "from Q6!" not in str(evt)

        tail1 = projection.read_reply_tail(target, msg.id, after_offset=0, max_chars=6)
        assert tail1["delta"] == "Hello "
        assert tail1["offset"] == 0
        assert tail1["total_chars"] == 14
        assert tail1["has_more"] is True
        assert tail1["reset_required"] is False

        tail2 = projection.read_reply_tail(target, msg.id, after_offset=6, max_chars=64)
        assert tail2["delta"] == "from Q6!"
        assert tail2["offset"] == 6
        assert tail2["has_more"] is False
        assert tail2["reset_required"] is False

        # Out-of-range offset (e.g. rewritten message) signals reset_required and returns from 0.
        tail_reset = projection.read_reply_tail(target, msg.id, after_offset=999)
        assert tail_reset["reset_required"] is True
        assert tail_reset["offset"] == 0
        assert tail_reset["delta"] == "Hello from Q6!"
    finally:
        projection.close()

    # Unsubscribing cleans up the wildcard observer so idle store keeps empty dict.
    assert getattr(store, OBSERVERS_ATTRIBUTE) == {}


@pytest.mark.unit
def test_read_reply_tail_checks_target_and_enforces_byte_budget() -> None:
    """read_reply_tail rejects wrong incarnation/message IDs and caps response bytes at LATEST_MESSAGE_BYTES."""
    store, _controller, _runtime, identity, _events, projection, session = _make_projection()
    big_text = "x" * 20_000
    msg = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=big_text
    )

    good_target = ConsoleTarget(
        server_epoch=identity.server_epoch,
        console_id=identity.console_id,
        session_id=session.id,
        incarnation_id=session.incarnation_id,
    )
    tail = projection.read_reply_tail(good_target, msg.id, after_offset=0, max_chars=8192)
    assert tail["has_more"] is True
    assert len(tail["delta"]) > 0
    import json

    assert len(json.dumps(tail, sort_keys=True).encode("utf-8")) <= LATEST_MESSAGE_BYTES

    bad_target = ConsoleTarget(
        server_epoch=identity.server_epoch,
        console_id=identity.console_id,
        session_id=session.id,
        incarnation_id="wrong-incarnation",
    )
    with pytest.raises(ValueError):
        projection.read_reply_tail(bad_target, msg.id)

    with pytest.raises(ValueError, match="Console target message changed"):
        projection.read_reply_tail(good_target, "nonexistent-msg-id")


@pytest.mark.unit
def test_wildcard_stream_observer_coexists_with_per_session_probe_observer() -> None:
    """Wildcard Q6 stream observer must not interfere with console_setup_probe_observer per-session probes."""
    store, _controller, _runtime, _identity, events, projection, session = _make_projection()
    msg = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content=""
    )

    seen_probe: list[tuple[str, str]] = []
    unsub_probe = subscribe_stream_chunks(
        store, session.id, lambda mid, chunk: seen_probe.append((mid, chunk))
    )
    projection.attach_reply_append_stream()
    try:
        store.append_stream_chunk(msg.id, "token-1")
        assert seen_probe == [(msg.id, "token-1")]
        batch = projection.subscribe(0)
        assert len(batch.events) == 1
        assert batch.events[0]["payload"]["reason"] == "reply_append"
    finally:
        unsub_probe()
        projection.close()
    assert getattr(store, OBSERVERS_ATTRIBUTE) == {}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_long_streaming_reply_coalesces_beyond_event_buffer_limit_without_reset() -> None:
    """Carbon #2: >64 streamed chunks must coalesce without overflowing ConsoleEventBuffer or tripping reset_required."""
    store, _controller, _runtime, identity, events, projection, session = _make_projection()
    msg = store.append_message(session.id, role=ConsoleMessageRole.ASSISTANT, content="")
    target = ConsoleTarget(
        server_epoch=identity.server_epoch,
        console_id=identity.console_id,
        session_id=session.id,
        incarnation_id=session.incarnation_id,
    )
    assert projection.attach_reply_append_stream() is True
    try:
        cursor = events.sequence
        for idx in range(120):
            store.append_stream_chunk(msg.id, f"tok{idx} ")
            batch = projection.subscribe(cursor)
            assert batch.reset_required is False, f"unexpected reset_required at token {idx}"
            assert len(batch.events) == 1
            cursor = batch.sequence

        tail = projection.read_reply_tail(target, msg.id, after_offset=0, max_chars=4096)
        assert tail["delta"].startswith("tok0 tok1 ")
        assert tail["delta"].endswith("tok119 ")
        assert tail["has_more"] is False
        assert tail["reset_required"] is False
    finally:
        projection.close()


@pytest.mark.unit
def test_read_reply_tail_detects_equal_or_longer_inplace_replacement_via_prefix_sha256() -> None:
    """Carbon #4: expected_prefix_sha256 detects in-place body replacement even when new text is longer."""
    store, _controller, _runtime, identity, _events, projection, session = _make_projection()
    msg = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Provisional attempt 1",
    )
    target = ConsoleTarget(
        server_epoch=identity.server_epoch,
        console_id=identity.console_id,
        session_id=session.id,
        incarnation_id=session.incarnation_id,
    )
    first = projection.read_reply_tail(target, msg.id, after_offset=0)
    assert first["delta"] == "Provisional attempt 1"
    digest1 = first["prefix_sha256"]

    # Mutate body in-place to a LONGER different string (simulating replace_deferred_terminal_body).
    live_msg = store._message_or_raise(msg.id)
    live_msg.content = "Selected final answer body that is much longer"

    second = projection.read_reply_tail(
        target,
        msg.id,
        after_offset=len(first["delta"]),
        expected_prefix_sha256=digest1,
    )
    assert second["reset_required"] is True
    assert second["offset"] == 0
    assert second["delta"] == "Selected final answer body that is much longer"


@pytest.mark.unit
def test_attach_reply_append_stream_handles_lazy_and_replaced_store_and_rejects_wildcard_probe() -> (
    None
):
    """Carbon #6: attach_reply_append_stream re-attaches when chat_store is created/replaced; '*' probe is rejected."""
    store1, controller1, runtime, _identity, events, projection, session1 = _make_projection()
    with pytest.raises(ValueError, match="reserved"):
        subscribe_stream_chunks(store1, "*", lambda _m, _c: None)

    runtime._chat_store = None
    assert projection.attach_reply_append_stream() is False

    runtime._chat_store = store1
    assert projection.attach_reply_append_stream() is True
    assert "*" in getattr(store1, OBSERVERS_ATTRIBUTE)

    # Swap to a new store: re-calling attach detaches old store and attaches new store.
    store2 = ConsoleChatStore()
    session2 = store2.create_session(title="Replacement Store")
    store2.active_session_id = session2.id
    runtime._chat_store = store2
    runtime._chat_controller = ConsoleChatController(store=store2, provider_gateway=MagicMock())
    assert projection.attach_reply_append_stream() is True
    assert getattr(store1, OBSERVERS_ATTRIBUTE) == {}
    assert "*" in getattr(store2, OBSERVERS_ATTRIBUTE)

    msg2 = store2.append_message(session2.id, role=ConsoleMessageRole.ASSISTANT, content="")
    cursor = events.sequence
    store2.append_stream_chunk(msg2.id, "from-new-store")
    batch = projection.subscribe(cursor)
    assert len(batch.events) == 1
    assert batch.events[0]["payload"]["session_id"] == session2.id
    projection.close()
    assert getattr(store2, OBSERVERS_ATTRIBUTE) == {}
