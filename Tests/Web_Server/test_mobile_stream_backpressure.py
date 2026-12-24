"""Bound each served phone's live frames and recover authoritative state after a gap."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from aiohttp import ClientSession, CookieJar, WSMsgType, web

from Tests.Web_Server.test_mobile_api import (
    FakeMobileService,
    _EngineErrorService,
    _MOBILE_ACCESS_TOKEN,
    _MOBILE_REQUEST_HEADERS,
    _assert_subscribers_drained,
    _csrf,
    _logged_in_client,
    mobile_surface_gate as mobile_surface_gate,
)
from tldw_chatbook.Chat.console_remote_models import ConsoleEventBuffer
from tldw_chatbook.Web_Server import mobile_api, serve

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.skipif(
        not serve.check_web_server_available(), reason="requires served web"
    ),
]


@asynccontextmanager
async def second_phone(client):
    async with ClientSession(
        base_url=client.make_url("/"),
        headers=_MOBILE_REQUEST_HEADERS,
        cookie_jar=CookieJar(unsafe=True),
    ) as phone:
        async with phone.post(
            "/auth/login",
            data={"access_token": _MOBILE_ACCESS_TOKEN, "remember": "1"},
            allow_redirects=False,
        ) as login:
            assert login.status == 303
        csrf = await _csrf(phone)
        async with phone.ws_connect(
            mobile_api.MOBILE_STREAM_PATH, protocols=["chatbook-v1", f"csrf.{csrf}"]
        ) as socket:
            yield socket


async def wait_for_subscribers(queues, count):
    for _ in range(1_000):
        if len(queues) == count:
            return
        await asyncio.sleep(0.005)
    assert len(queues) == count


async def test_broker_buffer_bounds_10000_events_and_signals_reset_for_slow_readers():
    """ADR-244 ConsoleEventBuffer bounds memory and signals reset to slow readers."""
    buffer = ConsoleEventBuffer(limit=64)
    for index in range(10_000):
        buffer.publish("console.changed", {"index": index})
    assert len(buffer._events) == 64
    batch = buffer.read(1)
    assert batch.reset_required is True
    assert len(batch.events) == 64
    latest_seq = buffer.sequence
    buffer.acknowledge_snapshot(latest_seq)
    buffer.publish("console.changed", {"index": 10_000})
    tail = buffer.read(latest_seq)
    assert tail.reset_required is False
    assert len(tail.events) == 1
    assert tail.events[0]["payload"] == {"index": 10_000}


@pytest.mark.parametrize("frame_type", ["ping", "pong", "session_updated"])
async def test_permanently_blocked_outbound_frame_closes_and_unregisters_the_socket(
    tmp_path, monkeypatch, frame_type
):
    service = FakeMobileService()
    entered = asyncio.Event()
    release = asyncio.Event()
    writer_exited = asyncio.Event()
    original_send = web.WebSocketResponse.send_json

    async def stall(websocket, frame, *args, **kwargs):
        if frame.get("type") == frame_type:
            entered.set()
            try:
                await release.wait()
            finally:
                writer_exited.set()
        return await original_send(websocket, frame, *args, **kwargs)

    monkeypatch.setattr(web.WebSocketResponse, "send_json", stall)
    monkeypatch.setattr(mobile_api, "STREAM_SEND_TIMEOUT_SECONDS", 0.05, raising=False)
    if frame_type == "ping":
        monkeypatch.setattr(mobile_api, "IDLE_PING_SECONDS", 0.05)
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            mobile_api.MOBILE_STREAM_PATH, protocols=["chatbook-v1", f"csrf.{csrf}"]
        ) as ws:
            try:
                async with asyncio.timeout(3):
                    await wait_for_subscribers(service._event_queues, 1)
                    if frame_type == "pong":
                        await ws.send_json({"type": "ping"})
                    elif frame_type == "session_updated":
                        service.emit(frame_type)
                    await entered.wait()
                    closed = await ws.receive()
                assert closed.type == WSMsgType.CLOSE
                assert closed.data == mobile_api.CLOSE_ENGINE_ERROR
                assert writer_exited.is_set()
                await _assert_subscribers_drained(service)
            finally:
                release.set()


async def test_stalled_close_handshake_releases_the_server_handler(
    tmp_path, monkeypatch
):
    service = _EngineErrorService()
    entered = asyncio.Event()
    settled = asyncio.Event()
    release = asyncio.Event()
    original_close = web.WebSocketResponse.close

    async def delayed_close(websocket, *args, **kwargs):
        if kwargs.get("code") == mobile_api.CLOSE_ENGINE_ERROR and not entered.is_set():
            entered.set()
            try:
                await release.wait()
            finally:
                settled.set()
        return await original_close(websocket, *args, **kwargs)

    monkeypatch.setattr(web.WebSocketResponse, "close", delayed_close)
    monkeypatch.setattr(mobile_api, "STREAM_SEND_TIMEOUT_SECONDS", 0.05, raising=False)
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            mobile_api.MOBILE_STREAM_PATH, protocols=["chatbook-v1", f"csrf.{csrf}"]
        ):
            try:
                async with asyncio.timeout(3):
                    await entered.wait()
                    await settled.wait()
                await _assert_subscribers_drained(service)
            finally:
                release.set()
