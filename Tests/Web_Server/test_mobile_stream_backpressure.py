"""Bound each served phone's live frames and recover authoritative state after a gap."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from aiohttp import ClientSession, CookieJar, WSMsgType, web

from Tests.console_provider_doubles import AgentModeGateway
from Tests.Web_Server.test_mobile_api import (
    FakeMobileService,
    _MOBILE_ACCESS_TOKEN,
    _MOBILE_REQUEST_HEADERS,
    _assert_subscribers_drained,
    _csrf,
    _logged_in_client,
    mobile_surface_gate as mobile_surface_gate,
)
from tldw_chatbook.Canvas.web_auth import CSRF_HEADER_NAME
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Web_Server import mobile_api, serve
from tldw_chatbook.Web_Server.mobile_service import MobileChatService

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


async def test_stalled_socket_drops_10000_events_while_a_healthy_phone_keeps_receiving(
    tmp_path, monkeypatch
):
    class TextGateway(AgentModeGateway):
        async def stream_chat(self, resolution, messages, **kwargs):
            yield "Saved reply"

    data_dir = tmp_path / "chat"
    service = MobileChatService(data_dir=data_dir, provider_gateway=TextGateway())
    entered = asyncio.Event()
    release = asyncio.Event()
    original_send = web.WebSocketResponse.send_json

    async def hold_first_frame(websocket, frame, *args, **kwargs):
        if frame.get("payload", {}).get("reason") == "hold":
            entered.set()
            await release.wait()
        return await original_send(websocket, frame, *args, **kwargs)

    monkeypatch.setattr(web.WebSocketResponse, "send_json", hold_first_frame)
    monkeypatch.setattr(mobile_api, "STREAM_SEND_TIMEOUT_SECONDS", 120, raising=False)
    try:
        async with _logged_in_client(tmp_path, service=service) as client:
            csrf = await _csrf(client)
            headers = {CSRF_HEADER_NAME: csrf}
            ws_args = {"protocols": ["chatbook-v1", f"csrf.{csrf}"]}
            created = await client.post(
                "/api/v1/mobile/conversations",
                json={"title": "Two phones"},
                headers=headers,
            )
            assert created.status == 201
            session_id = (await created.json())["session"]["id"]
            path = f"/api/v1/mobile/conversations/{session_id}/messages"
            store = service._require_engine().store
            persisted_id = store.persist_session_if_needed(session_id)
            assert persisted_id
            store.append_message(
                session_id,
                role=ConsoleMessageRole.USER,
                content="Before the gap",
                persist=True,
            )
            prior = await client.get(path)
            assert prior.status == 200
            cursor = (await prior.json())["cursor"]
            assert cursor

            async with client.ws_connect(
                mobile_api.MOBILE_STREAM_PATH, **ws_args
            ) as slow:
                await wait_for_subscribers(service._subscribers, 1)
                slow_queue = next(iter(service._subscribers))
                service._emit("session_updated", session_id, {"reason": "hold"})
                await asyncio.wait_for(entered.wait(), timeout=5)
                try:
                    async with second_phone(client) as fast:
                        await wait_for_subscribers(service._subscribers, 2)
                        start = service._seq
                        peak = 0
                        async with asyncio.timeout(60):
                            for index in range(10_000):
                                service._emit(
                                    "delta",
                                    session_id,
                                    {"message_id": "m", "offset": index, "text": "x"},
                                )
                                peak = max(peak, slow_queue.qsize())
                                frame = await fast.receive_json()
                                assert frame["seq"] == start + index + 1
                                assert frame["payload"]["offset"] == index

                        assert peak == 64
                        assert slow_queue.qsize() == 1
                        assert slow_queue not in service._subscribers
                        assert len(service._subscribers) == 1
                        sent = await client.post(
                            path, json={"text": "Remember this turn"}, headers=headers
                        )
                        assert sent.status == 202
                        async with asyncio.timeout(20):
                            while True:
                                status = (await fast.receive_json())["type"]
                                if status in {"run_completed", "run_failed"}:
                                    break
                        assert status == "run_completed"

                        release.set()
                        assert (await slow.receive_json(timeout=5))["payload"][
                            "reason"
                        ] == "hold"
                        closed = await slow.receive(timeout=5)
                        assert closed.type == WSMsgType.CLOSE
                        assert closed.data == mobile_api.CLOSE_ENGINE_ERROR

                        async with client.ws_connect(
                            mobile_api.MOBILE_STREAM_PATH, **ws_args
                        ) as reconnected:
                            await wait_for_subscribers(service._subscribers, 2)
                            history = await client.get(path, params={"after": cursor})
                            assert history.status == 200
                            rows = (await history.json())["messages"]
                            assert [
                                row["content"] for row in rows if row["role"] == "user"
                            ] == ["Remember this turn"]
                            assert any(
                                row["role"] == "assistant" and row["content"]
                                for row in rows
                            )
                            service._emit(
                                "session_updated", session_id, {"reason": "reconnected"}
                            )
                            assert (await reconnected.receive_json(timeout=5))[
                                "payload"
                            ]["reason"] == "reconnected"
                finally:
                    release.set()
            await wait_for_subscribers(service._subscribers, 0)
    finally:
        release.set()
        await service.shutdown()

    restored = MobileChatService(data_dir=data_dir, provider_gateway=AgentModeGateway())
    try:
        history = await restored.session_messages(persisted_id)
        assert [row["content"] for row in history["messages"]] == [
            "Before the gap",
            "Remember this turn",
            "Saved reply",
        ]
    finally:
        await restored.shutdown()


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
    from Tests.Web_Server.test_mobile_api import _EngineErrorService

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
