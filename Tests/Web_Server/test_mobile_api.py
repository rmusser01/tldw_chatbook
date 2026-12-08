"""Mobile REST API under /api/v1/mobile — tasks 4-5, ADR-234 Phase 1b.

HTTP-contract tests over the authed route table: auth, CSRF, response
shapes/statuses, the unknown-session 404, the text bounds, and the
``mobile_surface`` registration gate — plus the task-5 event stream
WebSocket (``GET /api/v1/mobile/stream``): subprotocol upgrade auth, the
server->client event frames, the JSON ping/pong contract, and the 4401 /
1011 close codes. Most tests inject a fake service. The accepted-turn
cancel regression drives the real engine across the HTTP boundary.
"""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from Tests.console_provider_doubles import AgentModeGateway
from tldw_chatbook.Canvas.web_auth import CSRF_HEADER_NAME, build_web_auth_policy
from tldw_chatbook.Canvas.config_policy import build_canvas_config_policy
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleDispatchRecoveryKind,
    ConsoleRunStatus,
)
from tldw_chatbook.Chat.console_turn_preparation import ConsoleTurnPreparationState
from tldw_chatbook.Web_Server import mobile_api, serve
from tldw_chatbook.Web_Server.mobile_service import MobileChatService
from tldw_chatbook.Web_Server.session_store import WebSessionStore

pytestmark = [
    pytest.mark.skipif(
        not serve.check_web_server_available(),
        reason="web server optional dependencies are unavailable",
    ),
    pytest.mark.loopback_network,
]


# The server/client scaffolding below (_FakeBaseServer, _mobile_server,
# _app_without_control_broker, _logged_in_client, _csrf) is duplicated from
# Tests/Web_Server/test_web_auth_integration.py: no shared
# Tests/Web_Server/conftest.py exists (task-4 pre-flight ruling), so each
# file carries its own copy. Keep the two in sync.


class _FakeBaseServer:
    def __init__(
        self,
        command: str,
        host: str,
        port: int,
        title: str,
        *,
        public_url: str | None = None,
        statics_path: str,
        templates_path: str,
    ) -> None:
        self.command = command
        self.host = host
        self.port = port
        self.title = title
        self.public_url = public_url or f"http://{host}:{port}"
        self.statics_path = statics_path
        self.templates_path = templates_path
        self.download_manager = object()
        self.debug = False

    async def on_startup(self, _app) -> None:
        return None

    async def on_shutdown(self, _app) -> None:
        return None

    async def handle_download(self, _request):
        from aiohttp import web

        return web.Response(text="download")


class FakeMobileService:
    """Stub MobileChatService: records calls, returns canned dicts.

    Models the Task-3 non-blocking send contract (live-check round 1):
    ``send`` pre-validates synchronously (unknown session ``KeyError``,
    configured ``send_error``, one turn in flight → ``MobileSendRefused``),
    appends the user row, then schedules the scripted event sequence on a
    background task — so the REST 202 returns while the turn is pending,
    exactly like the real service scheduling ``_run_turn``. Park the
    scripted turn by setting ``turn_gate`` (an ``asyncio.Event`` the task
    waits on) to observe the pending window deterministically.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.shutdown_count = 0
        self.cancel_result = True
        self.send_error: Exception | None = None
        self.turn_gate: asyncio.Event | None = None
        self.turn_running = False
        self._turn_task: asyncio.Task | None = None
        self._next_message_number = 3
        self._event_queues: set[asyncio.Queue] = set()
        self._event_seq = 0
        self._sessions: dict[str, dict[str, Any]] = {
            "s-known": {
                "id": "s-known",
                "title": "phone chat",
                "workspace_id": "global",
                "has_folder_tools": False,
            }
        }
        self._messages: dict[str, list[dict[str, Any]]] = {
            "s-known": [
                {
                    "id": "m1",
                    "role": "user",
                    "content": "hi",
                    "status": "complete",
                    "created_at": None,
                },
                {
                    "id": "m2",
                    "role": "assistant",
                    "content": "hello",
                    "status": "complete",
                    "created_at": None,
                },
            ]
        }

    @property
    def sessions(self) -> list[dict[str, Any]]:
        self.calls.append(("sessions", {}))
        # Task-3 contract: the sessions list is newest-first.
        return [dict(session) for session in reversed(list(self._sessions.values()))]

    def sessions_page(
        self, *, page: int = 1, per_page: int = 50
    ) -> dict[str, Any]:
        """Task-2 efficiency follow-up: window the merged listing (real
        service windows its in-memory + persisted merge; the stub windows
        its in-memory sessions) into the reading routes' page envelope."""
        self.calls.append(
            ("sessions_page", {"page": page, "per_page": per_page})
        )
        listing = [dict(session) for session in reversed(list(self._sessions.values()))]
        start = (page - 1) * per_page
        return {
            "items": listing[start : start + per_page],
            "page": page,
            "has_more": start + per_page < len(listing),
        }

    async def create_session(
        self, *, title: str, workspace_id: str | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            ("create_session", {"title": title, "workspace_id": workspace_id})
        )
        session_id = f"s-new-{len(self._sessions)}"
        session = {
            "id": session_id,
            "title": title,
            "workspace_id": workspace_id or "global",
            "has_folder_tools": False,
        }
        self._sessions[session_id] = session
        self._messages[session_id] = []
        return dict(session)

    async def session_messages(
        self, session_id: str, *, after_message_id: str | None = None
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "session_messages",
                {"session_id": session_id, "after_message_id": after_message_id},
            )
        )
        messages = self._messages.get(session_id)
        if messages is None:
            raise KeyError(session_id)
        if after_message_id is not None:
            ids = [message["id"] for message in messages]
            if after_message_id not in ids:
                raise ValueError("cursor message not found")
            messages = messages[ids.index(after_message_id) + 1 :]
        wire = [dict(message) for message in messages]
        cursor = wire[-1]["id"] if wire else (after_message_id or None)
        return {"messages": wire, "cursor": cursor}

    async def send(self, session_id: str, draft: str) -> None:
        from tldw_chatbook.Web_Server.mobile_service import MobileSendRefused

        self.calls.append(("send", {"session_id": session_id, "draft": draft}))
        messages = self._messages.get(session_id)
        if messages is None:
            raise KeyError(session_id)
        if self.send_error is not None:
            raise self.send_error
        if self.turn_running:
            raise MobileSendRefused("a turn is already in flight")
        messages.append(
            {
                "id": f"m{self._next_message_number}",
                "role": "user",
                "content": draft,
                "status": "complete",
                "created_at": None,
            }
        )
        self._next_message_number += 1
        self.turn_running = True
        self._turn_task = asyncio.create_task(self._scripted_turn(session_id))

    async def _scripted_turn(self, session_id: str) -> None:
        """Background scripted run (Task 3's wire contract): the same event
        sequence the real service fans out for one turn — run_started,
        deltas, message_done, run_completed, and the trailing
        session_updated — emitted from a task so ``send`` can return 202
        while the turn is pending."""
        try:
            if self.turn_gate is not None:
                await self.turn_gate.wait()
            self.emit("run_started", session_id, {"status": "generating"})
            self.emit(
                "delta", session_id, {"message_id": "m9", "offset": 0, "text": "Hel"}
            )
            self.emit(
                "delta", session_id, {"message_id": "m9", "offset": 3, "text": "lo"}
            )
            self.emit(
                "message_done", session_id, {"message_id": "m9", "status": "complete"}
            )
            self.emit("run_completed", session_id, {"status": "completed"})
            self.emit(
                "session_updated",
                session_id,
                {"session_id": session_id, "reason": "run_completed"},
            )
        finally:
            self.turn_running = False

    def emit(self, type_: str, session_id: str = "", payload: dict | None = None):
        """Fan one event out to every current subscriber (Task 3 shape)."""
        from tldw_chatbook.Web_Server.mobile_service import MobileEvent

        self._event_seq += 1
        event = MobileEvent(
            type=type_,
            session_id=session_id,
            payload=dict(payload or {}),
            seq=self._event_seq,
        )
        for queue in list(self._event_queues):
            queue.put_nowait(event)
        return event

    async def events(self):
        """One queue per subscriber; discarded on close (Task 3 shape)."""
        queue: asyncio.Queue = asyncio.Queue()
        self._event_queues.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._event_queues.discard(queue)

    def cancel(self, session_id: str) -> bool:
        self.calls.append(("cancel", {"session_id": session_id}))
        if session_id not in self._sessions:
            raise KeyError(session_id)
        return self.cancel_result

    def list_approvals(self) -> list[dict[str, Any]]:
        self.calls.append(("list_approvals", {}))
        return [
            {
                "round_id": "r1",
                "session_id": "s-known",
                "calls": [
                    {
                        "call_id": "c1",
                        "llm_name": "fs_list",
                        "options": ["approve_once", "allow_matching", "deny"],
                        "arguments": {"path": "."},
                    }
                ],
                "timeout_seconds": 300,
            },
            # ADR-236 desktop-relayed round: merged entries carry surface +
            # child_id, and the route must pass both through untouched.
            {
                "round_id": "r-desktop-1",
                "session_id": "desktop-session-1",
                "calls": [
                    {
                        "call_id": "call-1",
                        "llm_name": "fs_write",
                        "options": ["approve_once", "deny"],
                        "arguments": {"path": "notes/scratch.md"},
                    }
                ],
                "timeout_seconds": 300,
                "surface": "desktop",
                "child_id": "child-a",
            },
        ]

    async def decide_approval(
        self,
        round_id: str,
        decisions: dict[str, str],
        *,
        child_id: str | None = None,
    ) -> bool:
        self.calls.append(
            (
                "decide_approval",
                {
                    "round_id": round_id,
                    "decisions": dict(decisions),
                    "child_id": child_id,
                },
            )
        )
        return round_id == "r1"

    # Task 2 (reading routes): recording stubs mirroring the Task-1
    # service methods — one known note ("n1") and one known media item
    # (media_id 7); anything else reads as missing.

    def notes_page(self, *, page: int = 1, per_page: int = 50) -> dict[str, Any]:
        self.calls.append(("notes_page", {"page": page}))
        return {
            "items": [
                {
                    "id": "n1",
                    "title": "First note",
                    "preview": "first lines…",
                    "created_at": None,
                    "last_modified": None,
                }
            ],
            "page": page,
            "has_more": True,
        }

    def note_detail(self, note_id: str) -> dict[str, Any] | None:
        self.calls.append(("note_detail", {"note_id": note_id}))
        if note_id != "n1":
            return None
        return {
            "id": "n1",
            "title": "First note",
            "content": "the full body",
            "created_at": None,
            "last_modified": None,
        }

    def library_page(self, *, page: int = 1, per_page: int = 25) -> dict[str, Any]:
        self.calls.append(("library_page", {"page": page}))
        return {
            "items": [
                {
                    "media_id": 7,
                    "title": "Demo clip",
                    "media_type": "video",
                    "ingestion_date": None,
                    "last_modified": None,
                }
            ],
            "page": page,
            "has_more": False,
        }

    def library_detail(self, media_id: int) -> dict[str, Any] | None:
        self.calls.append(("library_detail", {"media_id": media_id}))
        if media_id != 7:
            return None
        return {
            "media_id": 7,
            "title": "Demo clip",
            "media_type": "video",
            "ingestion_date": None,
            "last_modified": None,
            "transcripts": [{"content": "transcript text"}],
        }

    async def shutdown(self) -> None:
        self.shutdown_count += 1


_MOBILE_ACCESS_TOKEN = "mobile-api-secret"
_MOBILE_PUBLIC_ORIGIN = "http://chatbook.example"
_MOBILE_REQUEST_HEADERS = {
    "Origin": _MOBILE_PUBLIC_ORIGIN,
    "X-Forwarded-For": "203.0.113.9",
    "X-Forwarded-Proto": "http",
    "X-Forwarded-Host": "chatbook.example",
}


def _mobile_server(
    tmp_path,
    policy,
    *,
    service: FakeMobileService | MobileChatService | None = None,
    provider_gateway: Any | None = None,
):
    """Build a config-free served server, injecting only what is given.

    ``service``/``provider_gateway`` left ``None`` reproduce the
    production ``create_server`` wiring (no mobile kwargs): the mobile
    service is constructed lazily on first use.
    """

    templates = tmp_path / "templates"
    statics = tmp_path / "static"
    (statics / "js").mkdir(parents=True, exist_ok=True)
    templates.mkdir(exist_ok=True)
    (templates / "app_index.html").write_text(
        (
            '<html><head><script src="{{ config.static.url }}js/textual.js">'
            "</script></head><body>{{ application.name }}</body></html>"
        ),
        encoding="utf-8",
    )
    (statics / "js" / "textual.js").write_text("fixed-runtime", encoding="utf-8")
    cls = serve.build_chatbook_web_server_class(_FakeBaseServer)
    mobile_kwargs: dict[str, Any] = {}
    if service is not None:
        mobile_kwargs["mobile_service"] = service
    if provider_gateway is not None:
        mobile_kwargs["mobile_provider_gateway"] = provider_gateway
    return cls(
        command="python -m tldw_chatbook.app",
        host=policy.bind_host,
        port=policy.port,
        title="Test",
        public_url=f"{policy.external_scheme}://{next(iter(policy.allowed_hosts))}",
        statics_path=str(statics),
        templates_path=str(templates),
        web_auth_policy=policy,
        canvas_policy=build_canvas_config_policy(
            {}, environ={"TLDW_CANVAS_ENABLED": "false"}
        ),
        session_store=WebSessionStore(tmp_path / "web_sessions.json"),
        **mobile_kwargs,
    )


async def _app_without_control_broker(server):
    app = await server._make_app()
    app.on_startup.clear()
    app.on_shutdown.clear()
    return app


@asynccontextmanager
async def _logged_in_client(tmp_path, *, service: FakeMobileService | MobileChatService):
    """Yield one token-authenticated TestClient against a fresh server."""

    policy = build_web_auth_policy(
        host="127.0.0.1",
        port=8000,
        access_token=_MOBILE_ACCESS_TOKEN,
        public_url=_MOBILE_PUBLIC_ORIGIN,
        allow_insecure_remote_http=True,
        trusted_proxy_addresses=["127.0.0.1"],
    )
    server = _mobile_server(tmp_path, policy, service=service)
    client = TestClient(
        TestServer(await _app_without_control_broker(server)),
        headers=dict(_MOBILE_REQUEST_HEADERS),
    )
    client.chatbook_test_server = server
    async with client:
        login = await client.post(
            "/auth/login",
            data={"access_token": _MOBILE_ACCESS_TOKEN, "remember": "1"},
            allow_redirects=False,
        )
        assert login.status == 303
        assert login.headers["Location"] == "/"
        yield client


async def _csrf(client) -> str:
    """Read the per-session CSRF token from the devices page's meta tag."""

    page = await client.get("/auth/devices")
    assert page.status == 200
    match = re.search(
        r'<meta name="chatbook-csrf" content="([^"]*)">', await page.text()
    )
    assert match is not None
    return match.group(1)


def _loopback_policy():
    """Minimal loopback auth policy for construction-level tests."""
    return build_web_auth_policy(
        host="127.0.0.1", port=8000, access_token="construction-only"
    )


def test_production_mobile_service_gets_real_gateway_without_override(
    tmp_path, monkeypatch
) -> None:
    """C1 regression: the lazy production path binds the REAL gateway.

    ``create_server`` passes no mobile kwargs, so the first mobile request
    used to construct ``MobileChatService`` with a ``None``
    ``provider_gateway`` — every production send then died inside the
    engine's provider resolution. Without the override the lazily
    constructed service must carry a real ``ConsoleProviderGateway``.
    """

    # The gateway's owned httpx client reads ``[network] ssl_verify``
    # through the guarded loader at construction time
    # (``tls_trust.httpx_verify`` — the same read every TUI-side gateway
    # construction performs). The per-test sandbox fails guarded reads
    # closed (the standing web_auth baseline's environmental cause), so
    # patch the module-local reference exactly like the
    # ``mobile_surface_gate`` fixture does.
    from tldw_chatbook.Utils import tls_trust

    monkeypatch.setattr(
        tls_trust,
        "get_cli_setting",
        lambda section, key=None, default=None: (
            True if (section, key) == ("network", "ssl_verify") else default
        ),
    )
    monkeypatch.setattr(serve, "get_user_data_dir", lambda: tmp_path)
    server = _mobile_server(tmp_path, _loopback_policy())

    service = server._get_mobile_service()

    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway

    assert isinstance(service.provider_gateway, ConsoleProviderGateway)


def test_mobile_provider_gateway_override_wins(tmp_path, monkeypatch) -> None:
    """The injected ``mobile_provider_gateway`` seam still wins."""

    monkeypatch.setattr(serve, "get_user_data_dir", lambda: tmp_path)
    sentinel = object()
    server = _mobile_server(
        tmp_path, _loopback_policy(), provider_gateway=sentinel
    )

    service = server._get_mobile_service()

    assert service.provider_gateway is sentinel


async def _current_session_id(client) -> str:
    """Read the requesting device's session id from the devices page."""

    page = await client.get("/auth/devices")
    assert page.status == 200
    match = re.search(
        r'data-session-id="([^"]*)"\s+data-current-device="true"', await page.text()
    )
    assert match is not None
    return match.group(1)


async def _assert_subscribers_drained(service: FakeMobileService) -> None:
    """Wait briefly for the server to drain the WS subscriber queue set."""

    for _ in range(100):
        if not service._event_queues:
            return
        await asyncio.sleep(0.02)
    assert service._event_queues == set()


@pytest.fixture(autouse=True)
def mobile_surface_gate(monkeypatch):
    """Pin the ``[web_server] mobile_surface`` gate without loading config.

    These tests must not touch the guarded config loader (the per-test
    sandbox fails those reads closed), so the gate's ``get_cli_setting``
    reference is patched; the returned installer flips the gate per test
    BEFORE the server app (and its route table) is built.
    """

    def install(enabled: bool) -> None:
        monkeypatch.setattr(
            mobile_api,
            "get_cli_setting",
            lambda section, key=None, default=None: (
                enabled
                if (section, key) == ("web_server", "mobile_surface")
                else default
            ),
        )

    install(True)
    return install


@pytest.mark.asyncio
async def test_mobile_routes_require_an_authenticated_session(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    policy = build_web_auth_policy(
        host="127.0.0.1",
        port=8000,
        access_token=_MOBILE_ACCESS_TOKEN,
        public_url=_MOBILE_PUBLIC_ORIGIN,
        allow_insecure_remote_http=True,
        trusted_proxy_addresses=["127.0.0.1"],
    )
    server = _mobile_server(tmp_path, policy, service=service)
    async with TestClient(
        TestServer(await _app_without_control_broker(server)),
        headers=dict(_MOBILE_REQUEST_HEADERS),
    ) as client:
        response = await client.get("/api/v1/mobile/conversations")
        assert response.status == 401

        for path in (
            "/api/v1/mobile/notes",
            "/api/v1/mobile/notes/n1",
            "/api/v1/mobile/library",
            "/api/v1/mobile/library/7",
        ):
            reading = await client.get(path)
            assert reading.status == 401, path

    assert service.calls == []


@pytest.mark.asyncio
async def test_send_requires_the_csrf_header(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        denied = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "phone question"},
        )
        assert denied.status == 401
        assert service.calls == []

        accepted = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "phone question"},
            headers={CSRF_HEADER_NAME: await _csrf(client)},
        )
        assert accepted.status == 202


@pytest.mark.asyncio
async def test_conversations_list_shape(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        response = await client.get("/api/v1/mobile/conversations")

        assert response.status == 200
        assert response.headers["Cache-Control"] == "no-store"
        body = await response.json()
        assert body == {
            "items": [
                {
                    "id": "s-known",
                    "title": "phone chat",
                    "workspace_id": "global",
                    "has_folder_tools": False,
                }
            ],
            "page": 1,
            "has_more": False,
        }
        assert ("sessions_page", {"page": 1, "per_page": 50}) in service.calls


@pytest.mark.asyncio
async def test_conversations_pagination_contract(
    tmp_path, mobile_surface_gate
) -> None:
    """Task-2 (#3128 minor 7): ``?page=``/``?per_page`` with the reading
    routes' validation — ``400 invalid_page`` via the shared parser, plus
    the per_page bounds (default 50, max 100).
    """
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        # Explicit page/per_page pass through to the service.
        paged = await client.get(
            "/api/v1/mobile/conversations?page=2&per_page=100"
        )
        assert paged.status == 200
        assert paged.headers["Cache-Control"] == "no-store"
        body = await paged.json()
        assert set(body) == {"items", "page", "has_more"}
        assert body["page"] == 2
        assert ("sessions_page", {"page": 2, "per_page": 100}) in service.calls

        boundary = await client.get(
            "/api/v1/mobile/conversations?page=1&per_page=1"
        )
        assert boundary.status == 200
        boundary_body = await boundary.json()
        assert [session["id"] for session in boundary_body["items"]] == ["s-known"]
        assert boundary_body["has_more"] is False
        assert ("sessions_page", {"page": 1, "per_page": 1}) in service.calls

        for query in (
            "page=0",
            "page=-1",
            "page=abc",
            "page=1.5",
            "page=10001",  # route-layer page ceiling (rider)
        ):
            response = await client.get(f"/api/v1/mobile/conversations?{query}")
            assert response.status == 400, query
            assert response.headers["Cache-Control"] == "no-store"
            assert (await response.json()) == {"error": "invalid_page"}, query

        for query in (
            "per_page=0",
            "per_page=-1",
            "per_page=abc",
            "per_page=1.5",
            "per_page=101",  # route-layer per_page ceiling
        ):
            response = await client.get(f"/api/v1/mobile/conversations?{query}")
            assert response.status == 400, query
            assert (await response.json()) == {"error": "invalid_per_page"}, query

        # An empty value reads as the default, like the page parameter.
        empty = await client.get("/api/v1/mobile/conversations?per_page=")
        assert empty.status == 200
        assert ("sessions_page", {"page": 1, "per_page": 50}) in service.calls


@pytest.mark.asyncio
async def test_new_conversation_creates_201_and_lists(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        explicit = await client.post(
            "/api/v1/mobile/conversations",
            json={"title": "New chat", "workspace_id": "ws-1"},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert explicit.status == 201
        assert explicit.headers["Cache-Control"] == "no-store"
        assert (await explicit.json())["session"] == {
            "id": "s-new-1",
            "title": "New chat",
            "workspace_id": "ws-1",
            "has_folder_tools": False,
        }

        # An empty body still creates a session (default title/workspace).
        default = await client.post(
            "/api/v1/mobile/conversations",
            json={},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert default.status == 201
        default_session = (await default.json())["session"]
        assert default_session["id"] == "s-new-2"
        assert default_session["title"]
        assert default_session["workspace_id"] == "global"

        listing = await (await client.get("/api/v1/mobile/conversations")).json()
        assert [session["id"] for session in listing["items"]] == [
            "s-new-2",
            "s-new-1",
            "s-known",
        ]
        assert ("create_session", {"title": "New chat", "workspace_id": "ws-1"}) in (
            service.calls
        )


@pytest.mark.asyncio
async def test_send_202_then_polled_history_shows_the_new_message(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        before = await (
            await client.get("/api/v1/mobile/conversations/s-known/messages")
        ).json()
        assert [message["id"] for message in before["messages"]] == ["m1", "m2"]
        assert before["cursor"] == "m2"

        sent = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "phone question"},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert sent.status == 202
        assert (await sent.json()) == {"ok": True}
        assert service.calls[-1] == (
            "send",
            {"session_id": "s-known", "draft": "phone question"},
        )

        after = await (
            await client.get(
                "/api/v1/mobile/conversations/s-known/messages?after=m2"
            )
        ).json()
        assert [message["id"] for message in after["messages"]] == ["m3"]
        assert after["messages"][0]["role"] == "user"
        assert after["messages"][0]["content"] == "phone question"
        assert after["cursor"] == "m3"


@pytest.mark.asyncio
async def test_unknown_session_is_404_on_every_route(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        history = await client.get("/api/v1/mobile/conversations/nope/messages")
        assert history.status == 404
        assert (await history.json()) == {"error": "unknown_session"}

        sent = await client.post(
            "/api/v1/mobile/conversations/nope/messages",
            json={"text": "anyone?"},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert sent.status == 404
        assert (await sent.json()) == {"error": "unknown_session"}

        cancelled = await client.post(
            "/api/v1/mobile/conversations/nope/cancel",
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert cancelled.status == 404
        assert (await cancelled.json()) == {"error": "unknown_session"}


@pytest.mark.asyncio
async def test_send_text_bounds(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        empty = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": ""},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert empty.status == 400
        assert (await empty.json()) == {"error": "invalid_text"}

        wrong_type = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": 42},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert wrong_type.status == 400
        assert (await wrong_type.json()) == {"error": "invalid_text"}

        oversized = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "x" * 32769},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert oversized.status == 413
        assert (await oversized.json()) == {"error": "text_too_large"}

        boundary = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "x" * 32768},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert boundary.status == 202


@pytest.mark.asyncio
async def test_oversized_body_answers_uniform_413_shape(
    tmp_path, mobile_surface_gate
) -> None:
    """A body over the route's byte cap gets the uniform JSON 413, not text.

    ``_read_mobile_json`` used to raise aiohttp's plain-text
    ``HTTPRequestEntityTooLarge``; the surface contract says every caller
    mistake answers ``{"error": ...}`` JSON.
    """
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        oversized_small_route = await client.post(
            "/api/v1/mobile/conversations",
            json={"title": "x" * 5000},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert oversized_small_route.status == 413
        assert (await oversized_small_route.json()) == {"error": "body_too_large"}

        oversized_send = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "x" * mobile_api.MOBILE_MAX_BODY_BYTES},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert oversized_send.status == 413
        assert (await oversized_send.json()) == {"error": "body_too_large"}


@pytest.mark.asyncio
async def test_chunked_body_over_the_app_cap_answers_uniform_413_shape(
    tmp_path, mobile_surface_gate
) -> None:
    """#3127 review minor: the over-app-cap path during read answers JSON 413.

    The test above covers the declared-length route (the Content-Length
    pre-check). A CHUNKED upload has no length up front, so the rejection
    comes from aiohttp's ``HTTPRequestEntityTooLarge`` raised by
    ``client_max_size`` enforcement while ``_read_mobile_json`` reads — the
    route boundary must still answer the surface's uniform
    ``{"error": "body_too_large"}``, never aiohttp's plain-text 413, and the
    service is never touched.
    """

    async def oversized_chunks():
        yield b'{"text": "'
        yield b"x" * (mobile_api.MOBILE_MAX_BODY_BYTES + 8192)
        yield b'"}'

    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        send = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            data=oversized_chunks(),
            headers={CSRF_HEADER_NAME: csrf, "Content-Type": "application/json"},
        )
        assert send.status == 413
        assert (await send.json()) == {"error": "body_too_large"}

        # Same app-cap answer on a small-cap route: the route's tighter
        # bound cannot be pre-checked on a chunked body, but the app cap
        # still stops the read and the shape stays uniform.
        new_conversation = await client.post(
            "/api/v1/mobile/conversations",
            data=oversized_chunks(),
            headers={CSRF_HEADER_NAME: csrf, "Content-Type": "application/json"},
        )
        assert new_conversation.status == 413
        assert (await new_conversation.json()) == {"error": "body_too_large"}

        assert service.calls == []


@pytest.mark.asyncio
async def test_unknown_cursor_message_is_400(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        response = await client.get(
            "/api/v1/mobile/conversations/s-known/messages?after=missing-id"
        )

        assert response.status == 400
        assert (await response.json()) == {"error": "invalid_cursor"}


@pytest.mark.asyncio
async def test_cancel_maps_the_service_bool(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        stopped = await client.post(
            "/api/v1/mobile/conversations/s-known/cancel",
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert stopped.status == 200
        assert (await stopped.json()) == {"ok": True}

        service.cancel_result = False
        idle = await client.post(
            "/api/v1/mobile/conversations/s-known/cancel",
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert idle.status == 200
        assert (await idle.json()) == {"ok": False}
        assert service.calls.count(("cancel", {"session_id": "s-known"})) == 2


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("window", ["before-reply", "native-postcommit"])
async def test_cancel_stops_exact_accepted_mobile_turn(
    tmp_path, monkeypatch, window
) -> None:
    gateway = AgentModeGateway()
    service = MobileChatService(data_dir=tmp_path / "engine", provider_gateway=gateway)
    held, release = asyncio.Event(), asyncio.Event()
    try:
        session = await service.create_session(title="Mobile Stop target")
        sibling = await service.create_session(title="Different mobile chat")
        session_id = session["id"]
        engine = service._require_engine()
        controller, store = engine.controller, engine.store

        async def hold():
            if not held.is_set():
                held.set()
                await release.wait()

        if window == "native-postcommit":
            original_effect = controller._run_durable_postcommit_effect

            async def hold_after_input(preparation_id, name, callback, *, fingerprint):
                result = await original_effect(
                    preparation_id, name, callback, fingerprint=fingerprint
                )
                if name == "staged_input_clearing":
                    await hold()
                return result

            monkeypatch.setattr(
                controller, "_run_durable_postcommit_effect", hold_after_input
            )
        else:
            admit = controller.hook_admission_reason

            async def hold_accepted_admission():
                if store.dispatch_recovery_for_session(session_id):
                    await hold()
                return await admit()

            monkeypatch.setattr(
                controller, "hook_admission_reason", hold_accepted_admission
            )
        async with _logged_in_client(tmp_path, service=service) as client:
            headers = {CSRF_HEADER_NAME: await _csrf(client)}
            url = f"/api/v1/mobile/conversations/{session_id}"
            sent = await client.post(
                f"{url}/messages", json={"text": "Stop this turn"}, headers=headers
            )
            assert sent.status == 202, await sent.text()
            await asyncio.wait_for(held.wait(), timeout=30)
            turn = service._turn_tasks[session_id]
            preparation = store.preparation_for_session(session_id)
            recovery = store.dispatch_recovery_for_session(session_id)
            if window == "native-postcommit":
                assert controller._ordinary_native_commit_tasks(session_id) == (turn,)
            else:
                assert preparation.state is ConsoleTurnPreparationState.ACCEPTED
                assert controller._ordinary_native_commit_tasks(session_id) == ()
            assert recovery.kind is ConsoleDispatchRecoveryKind.ACCEPTED
            assert recovery.preparation_id == preparation.preparation_id
            assert recovery.runtime_active and not recovery.in_flight
            assert session_id not in controller._active_stream_tasks
            assert gateway.stream_calls == []
            store.switch_session(sibling["id"])

            stopped = await client.post(f"{url}/cancel", headers=headers)
            assert stopped.status == 200 and await stopped.json() == {"ok": True}
            if window == "native-postcommit":
                assert not turn.done() and not turn.cancelling()
                release.set()
            await asyncio.wait_for(asyncio.shield(turn), timeout=15)
            assert (
                controller.run_state_for(session_id).status is ConsoleRunStatus.STOPPED
            )
            assert (
                controller.run_state_for(sibling["id"]).status is ConsoleRunStatus.IDLE
            )
            assert store.dispatch_recovery_for_session(session_id) is None
            assert store.preparation_for_session(session_id) is None
            assert store.get_message(recovery.assistant_message_id).status == "stopped"
            persisted = engine.storage.chachanotes.get_message_by_id(
                recovery.assistant_message_id
            )
            assert persisted["assistant_generation_state"] == "stopped"
            assert gateway.stream_calls == []

            next_send = await client.post(
                f"{url}/messages", json={"text": "Send after Stop"}, headers=headers
            )
            assert next_send.status == 202
            await asyncio.wait_for(
                asyncio.shield(service._turn_tasks[session_id]), timeout=30
            )
            assert gateway.stream_calls
            messages = (await service.session_messages(session_id))["messages"]
            assert any(
                row["role"] == "assistant" and row["content"] == gateway.final_answer
                for row in messages
            )
    finally:
        release.set()
        await asyncio.wait_for(service.shutdown(), timeout=15)


@pytest.mark.asyncio
async def test_approvals_list_and_decide(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        listing = await client.get("/api/v1/mobile/approvals")
        assert listing.status == 200
        assert listing.headers["Cache-Control"] == "no-store"
        body = await listing.json()
        assert body["approvals"][0]["round_id"] == "r1"
        assert body["approvals"][0]["calls"][0]["llm_name"] == "fs_list"

        # ADR-236: desktop-relayed rounds list alongside mobile ones and
        # their surface/child_id markers pass through the route untouched
        # (the phone tags each card desktop/phone off these fields).
        desktop = body["approvals"][1]
        assert desktop["round_id"] == "r-desktop-1"
        assert desktop["surface"] == "desktop"
        assert desktop["child_id"] == "child-a"

        decided = await client.post(
            "/api/v1/mobile/approvals/r1",
            json={"decisions": {"c1": "approve_once"}},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert decided.status == 200
        assert (await decided.json()) == {"ok": True}
        # Absent child_id forwards as None — the service keeps its
        # deterministic oldest-entry fallback for ambiguous rounds.
        assert (
            "decide_approval",
            {
                "round_id": "r1",
                "decisions": {"c1": "approve_once"},
                "child_id": None,
            },
        ) in service.calls

        matching_call = body["approvals"][0]["calls"][0]
        assert "allow_matching" in matching_call["options"]
        matching = await client.post(
            "/api/v1/mobile/approvals/r1",
            json={"decisions": {matching_call["call_id"]: "allow_matching"}},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert matching.status == 200
        assert (await matching.json()) == {"ok": True}
        assert service.calls[-1] == (
            "decide_approval",
            {
                "round_id": "r1",
                "decisions": {"c1": "allow_matching"},
                "child_id": None,
            },
        )

        unknown = await client.post(
            "/api/v1/mobile/approvals/no-such-round",
            json={"decisions": {"c1": "deny"}},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert unknown.status == 200
        assert (await unknown.json()) == {"ok": False}

        calls_before = len(service.calls)
        for verdict in ("not-a-verdict", None, False, 3, [], {}):
            invalid = await client.post(
                "/api/v1/mobile/approvals/r1",
                json={"decisions": {"c1": verdict}},
                headers={CSRF_HEADER_NAME: csrf},
            )
            assert invalid.status == 400
            assert (await invalid.json()) == {"error": "invalid_decisions"}
        assert len(service.calls) == calls_before

        missing = await client.post(
            "/api/v1/mobile/approvals/r1",
            json={},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert missing.status == 400
        assert (await missing.json()) == {"error": "invalid_decisions"}


@pytest.mark.asyncio
async def test_decide_forwards_child_id_and_rejects_malformed_ones(
    tmp_path, mobile_surface_gate
) -> None:
    """PR-#3142 minor: an optional ``child_id`` rides the decide body through
    to ``decide_approval`` — exact addressing for desktop rounds whose
    child-local round_id collides across children. The surface's family
    rules: absent stays absent (the service's deterministic oldest-entry
    fallback), and a present-but-malformed id (non-string, or beyond the
    control protocol's 200-char identifier ceiling) is the uniform
    ``400 invalid_child_id`` before the service is touched."""
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        addressed = await client.post(
            "/api/v1/mobile/approvals/r1",
            json={
                "decisions": {"c1": "approve_once"},
                "child_id": "child-a",
            },
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert addressed.status == 200
        assert (await addressed.json()) == {"ok": True}
        assert (
            "decide_approval",
            {
                "round_id": "r1",
                "decisions": {"c1": "approve_once"},
                "child_id": "child-a",
            },
        ) in service.calls

        calls_before = len(service.calls)
        for malformed in (
            123,  # non-string
            ["child-a"],  # non-string (list)
            "c" * 201,  # beyond the control protocol's identifier ceiling
        ):
            rejected = await client.post(
                "/api/v1/mobile/approvals/r1",
                json={
                    "decisions": {"c1": "deny"},
                    "child_id": malformed,
                },
                headers={CSRF_HEADER_NAME: csrf},
            )
            assert rejected.status == 400
            assert (await rejected.json()) == {"error": "invalid_child_id"}
        # Every malformed id was refused before the service was touched.
        assert len(service.calls) == calls_before


@pytest.mark.asyncio
async def test_send_refused_maps_to_409(tmp_path, mobile_surface_gate) -> None:
    from tldw_chatbook.Web_Server.mobile_service import MobileSendRefused

    service = FakeMobileService()
    service.send_error = MobileSendRefused("hooks not reviewed")
    async with _logged_in_client(tmp_path, service=service) as client:
        response = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "hello?"},
            headers={CSRF_HEADER_NAME: await _csrf(client)},
        )

        assert response.status == 409
        # TASK-34100.5.3.2.4 (review round r1): the refusal's reason rides
        # along for the phone to show, next to the unchanged code.
        assert (await response.json()) == {
            "error": "send_refused",
            "reason": "hooks not reviewed",
        }


@pytest.mark.asyncio
async def test_send_returns_202_while_the_turn_is_still_pending(
    tmp_path, mobile_surface_gate
) -> None:
    """Non-blocking send (spec 4.2 / live-check round 1, finding 1).

    The scripted turn parks on ``turn_gate``; the POST must answer 202 in
    bounded time with the turn observably still pending, a concurrent send
    must be refused 409, and releasing the gate must let the scripted
    events flow (the full frame sequence is proven by the stream tests,
    which now run against the same async fake).
    """
    service = FakeMobileService()
    service.turn_gate = asyncio.Event()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        loop = asyncio.get_running_loop()
        started = loop.time()

        response = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "slow turn"},
            headers={CSRF_HEADER_NAME: csrf},
        )

        assert response.status == 202
        assert (await response.json()) == {"ok": True}
        assert loop.time() - started < 1.0, "send blocked on the turn"
        assert service.turn_running is True

        second = await client.post(
            "/api/v1/mobile/conversations/s-known/messages",
            json={"text": "too soon"},
            headers={CSRF_HEADER_NAME: csrf},
        )
        assert second.status == 409
        assert (await second.json()) == {
            "error": "send_refused",
            "reason": "a turn is already in flight",
        }

        service.turn_gate.set()
        for _ in range(100):
            if not service.turn_running:
                break
            await asyncio.sleep(0.02)
        assert service.turn_running is False

    await _assert_subscribers_drained(service)


# --------------------------------------------------------------------- #
# Task 2: read-only notes + library GETs                                #
# --------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_unknown_note_and_item_answer_404(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        note = await client.get("/api/v1/mobile/notes/nope")
        assert note.status == 404
        assert note.headers["Cache-Control"] == "no-store"
        assert (await note.json()) == {"error": "unknown_note"}

        item = await client.get("/api/v1/mobile/library/999")
        assert item.status == 404
        assert item.headers["Cache-Control"] == "no-store"
        assert (await item.json()) == {"error": "unknown_item"}

    assert ("note_detail", {"note_id": "nope"}) in service.calls
    assert ("library_detail", {"media_id": 999}) in service.calls


@pytest.mark.asyncio
async def test_notes_and_library_page_shapes(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        notes = await client.get("/api/v1/mobile/notes")
        assert notes.status == 200
        assert notes.headers["Cache-Control"] == "no-store"
        body = await notes.json()
        assert body["items"][0]["id"] == "n1"
        assert body["items"][0]["preview"] != "the full body"
        assert body["page"] == 1
        assert body["has_more"] is True
        assert set(body) == {"items", "page", "has_more"}
        assert ("notes_page", {"page": 1}) in service.calls

        page_two = await client.get("/api/v1/mobile/notes?page=2")
        assert page_two.status == 200
        assert (await page_two.json())["page"] == 2
        assert ("notes_page", {"page": 2}) in service.calls

        library = await client.get("/api/v1/mobile/library")
        assert library.status == 200
        assert library.headers["Cache-Control"] == "no-store"
        library_body = await library.json()
        assert library_body["items"][0]["media_id"] == 7
        assert library_body["items"][0]["media_type"] == "video"
        assert library_body["page"] == 1
        assert library_body["has_more"] is False
        assert set(library_body) == {"items", "page", "has_more"}
        assert ("library_page", {"page": 1}) in service.calls

        library_two = await client.get("/api/v1/mobile/library?page=3")
        assert (await library_two.json())["page"] == 3
        assert ("library_page", {"page": 3}) in service.calls


@pytest.mark.asyncio
async def test_note_and_library_detail_shapes(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        note = await client.get("/api/v1/mobile/notes/n1")
        assert note.status == 200
        assert note.headers["Cache-Control"] == "no-store"
        body = await note.json()
        assert body == {
            "note": {
                "id": "n1",
                "title": "First note",
                "content": "the full body",
                "created_at": None,
                "last_modified": None,
            }
        }

        item = await client.get("/api/v1/mobile/library/7")
        assert item.status == 200
        assert item.headers["Cache-Control"] == "no-store"
        item_body = await item.json()
        assert item_body["item"]["media_id"] == 7
        assert item_body["item"]["transcripts"] == [{"content": "transcript text"}]
        assert set(item_body) == {"item"}


@pytest.mark.asyncio
async def test_invalid_page_and_item_answer_400(tmp_path, mobile_surface_gate) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        for path in (
            "/api/v1/mobile/notes?page=0",
            "/api/v1/mobile/notes?page=-1",
            "/api/v1/mobile/notes?page=abc",
            "/api/v1/mobile/notes?page=1.5",
            "/api/v1/mobile/notes?page=10001",  # route-layer page ceiling (rider)
            "/api/v1/mobile/library?page=0",
            "/api/v1/mobile/library?page=abc",
        ):
            response = await client.get(path)
            assert response.status == 400, path
            assert response.headers["Cache-Control"] == "no-store"
            assert (await response.json()) == {"error": "invalid_page"}, path

        for path in (
            "/api/v1/mobile/library/abc",
            "/api/v1/mobile/library/-1",
            "/api/v1/mobile/library/1.5",
            "/api/v1/mobile/library/1x",
        ):
            response = await client.get(path)
            assert response.status == 400, path
            assert response.headers["Cache-Control"] == "no-store"
            assert (await response.json()) == {"error": "invalid_item"}, path

    # Validation answers before the service is touched.
    assert service.calls == []


@pytest.mark.asyncio
async def test_mobile_surface_false_leaves_the_routes_unregistered(
    tmp_path, mobile_surface_gate
) -> None:
    mobile_surface_gate(False)
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)

        for method, path, kwargs in (
            ("GET", "/api/v1/mobile/conversations", {}),
            ("POST", "/api/v1/mobile/conversations", {"json": {}}),
            (
                "GET",
                "/api/v1/mobile/conversations/s-known/messages",
                {},
            ),
            (
                "POST",
                "/api/v1/mobile/conversations/s-known/messages",
                {"json": {"text": "hi"}},
            ),
            (
                "POST",
                "/api/v1/mobile/conversations/s-known/cancel",
                {},
            ),
            ("GET", "/api/v1/mobile/approvals", {}),
            (
                "POST",
                "/api/v1/mobile/approvals/r1",
                {"json": {"decisions": {}}},
            ),
            ("GET", "/api/v1/mobile/notes", {}),
            ("GET", "/api/v1/mobile/notes/n1", {}),
            ("GET", "/api/v1/mobile/library", {}),
            ("GET", "/api/v1/mobile/library/7", {}),
        ):
            headers = dict(_MOBILE_REQUEST_HEADERS)
            if method == "POST":
                headers[CSRF_HEADER_NAME] = csrf
            response = await client.request(
                method, path, headers=headers, **kwargs
            )
            assert response.status == 404, (method, path)

        # The stream WebSocket 404s too — with the gate off the middleware
        # must not even run the subprotocol challenge against a dead route.
        with pytest.raises(WSServerHandshakeError) as info:
            await client.ws_connect(
                "/api/v1/mobile/stream",
                protocols=["chatbook-v1", f"csrf.{csrf}"],
            )
        assert info.value.status == 404

    assert service.calls == []


@pytest.mark.asyncio
async def test_shutdown_stops_the_mobile_service(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        assert (await client.get("/api/v1/mobile/conversations")).status == 200
        await client.chatbook_test_server.on_shutdown(None)

    assert service.shutdown_count == 1


# --------------------------------------------------------------------- #
# Task 5: the mobile stream WebSocket (GET /api/v1/mobile/stream)       #
# --------------------------------------------------------------------- #


class _EngineErrorService(FakeMobileService):
    """Service whose event subscription fails before the first event."""

    async def events(self):
        raise RuntimeError("engine unavailable")
        yield  # pragma: no cover - makes this an async generator


@pytest.mark.asyncio
async def test_stream_requires_an_authenticated_session(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    policy = build_web_auth_policy(
        host="127.0.0.1",
        port=8000,
        access_token=_MOBILE_ACCESS_TOKEN,
        public_url=_MOBILE_PUBLIC_ORIGIN,
        allow_insecure_remote_http=True,
        trusted_proxy_addresses=["127.0.0.1"],
    )
    server = _mobile_server(tmp_path, policy, service=service)
    async with TestClient(
        TestServer(await _app_without_control_broker(server)),
        headers=dict(_MOBILE_REQUEST_HEADERS),
    ) as client:
        with pytest.raises(WSServerHandshakeError) as info:
            await client.ws_connect(
                "/api/v1/mobile/stream",
                protocols=["chatbook-v1", "csrf.anything"],
            )

    assert info.value.status == 401
    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_upgrade_requires_both_subprotocols(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        for protocols in (
            None,
            ["chatbook-v1"],
            [f"csrf.{csrf}"],
            ["chatbook-v1", "csrf.not-the-token"],
        ):
            with pytest.raises(WSServerHandshakeError) as info:
                await client.ws_connect("/api/v1/mobile/stream", protocols=protocols)
            assert info.value.status == 401, protocols

    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_delivers_run_frames_in_order(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            assert ws.protocol == "chatbook-v1"
            # The subscription lands only once the server handler starts
            # draining the generator; wait for it so the scripted emit
            # below cannot race ahead of the subscribe.
            for _ in range(100):
                if service._event_queues:
                    break
                await asyncio.sleep(0.02)
            assert service._event_queues
            sent = await client.post(
                "/api/v1/mobile/conversations/s-known/messages",
                json={"text": "stream me"},
                headers={CSRF_HEADER_NAME: csrf},
            )
            assert sent.status == 202

            frames = []
            while len(frames) < 6:
                message = await asyncio.wait_for(ws.receive(), timeout=5)
                assert message.type == WSMsgType.TEXT
                frames.append(message.json())

    assert [frame["type"] for frame in frames] == [
        "run_started",
        "delta",
        "delta",
        "message_done",
        "run_completed",
        "session_updated",
    ]
    assert all(frame["session_id"] == "s-known" for frame in frames)
    seqs = [frame["seq"] for frame in frames]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)
    assert frames[1]["payload"] == {"message_id": "m9", "offset": 0, "text": "Hel"}
    # The client-side close drains the server's subscriber queue.
    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_answers_client_pings_and_pings_when_idle(
    tmp_path, mobile_surface_gate, monkeypatch
) -> None:
    monkeypatch.setattr(mobile_api, "IDLE_PING_SECONDS", 0.05)
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            await ws.send_json({"type": "ping"})
            seen: set[str] = set()
            for _ in range(8):
                message = await asyncio.wait_for(ws.receive(), timeout=5)
                assert message.type == WSMsgType.TEXT
                frame = message.json()
                assert frame["type"] in {"ping", "pong"}
                seen.add(frame["type"])
                if seen == {"ping", "pong"}:
                    break
            assert seen == {"ping", "pong"}

    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_closes_4401_when_the_session_is_revoked(
    tmp_path, mobile_surface_gate
) -> None:
    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        session_id = await _current_session_id(client)
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            # The revocation channel registers before the subscription,
            # so a live subscriber implies the channel is armed too.
            for _ in range(100):
                if service._event_queues:
                    break
                await asyncio.sleep(0.02)
            assert service._event_queues
            revoked = await client.post(
                "/auth/devices/revoke",
                json={"session_id": session_id},
                headers={CSRF_HEADER_NAME: csrf},
            )
            assert revoked.status == 200
            assert (await revoked.json()) == {"ok": True}

            message = await asyncio.wait_for(ws.receive(), timeout=5)
            assert message.type == WSMsgType.CLOSE
            assert message.data == 4401

    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_closes_1011_when_the_engine_stream_fails(
    tmp_path, mobile_surface_gate
) -> None:
    service = _EngineErrorService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            message = await asyncio.wait_for(ws.receive(), timeout=5)
            assert message.type == WSMsgType.CLOSE
            assert message.data == 1011

    await _assert_subscribers_drained(service)


def _stream_handler_task() -> asyncio.Task | None:
    """Find the running ``handle_mobile_stream`` task on this loop.

    Test introspection only: aiohttp runs each request handler inside its
    connection task, so the route coroutine sits somewhere down the
    ``cr_await`` chain — walk it (bounded) looking for the handler's
    qualname. ``None`` means no mobile stream is being served right now.
    """

    for task in asyncio.all_tasks():
        coro: Any = task.get_coro()
        for _ in range(30):
            if coro is None:
                break
            if "handle_mobile_stream" in (getattr(coro, "__qualname__", "") or ""):
                return task
            coro = getattr(coro, "cr_await", None)
    return None


@pytest.mark.asyncio
async def test_stream_closes_1011_when_engine_start_fails(
    tmp_path, mobile_surface_gate, monkeypatch
) -> None:
    """Task 3 (#3128 minor 7): engine-start failure closes 1011.

    ``handle_mobile_stream`` acquires the service's event subscription via
    ``server._get_mobile_service()``; when THAT raises (service
    construction / relay attach — engine-side, never a caller mistake) the
    socket must close with ``CLOSE_ENGINE_ERROR`` (1011), not the generic
    transport-failure normal close, so the phone reconnects with backoff.
    """

    def _engine_start_failed() -> Any:
        raise RuntimeError("engine start failed")

    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        monkeypatch.setattr(
            client.chatbook_test_server, "_get_mobile_service", _engine_start_failed
        )
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            message = await asyncio.wait_for(ws.receive(), timeout=5)
            assert message.type == WSMsgType.CLOSE
            assert message.data == 1011

    await _assert_subscribers_drained(service)


@pytest.mark.asyncio
async def test_stream_closes_1011_when_server_shutdown_cancels_the_handler(
    tmp_path, mobile_surface_gate
) -> None:
    """Task 3 (#3128 minor 7): shutdown cancellation closes 1011, not 1000.

    Server shutdown ends ``handle_mobile_stream`` by cancelling it (the
    handler's ``except asyncio.CancelledError`` path — its own comment
    reads "server shutdown"). That close used to be a NORMAL close, which
    the phone could not distinguish from a stream that ended politely; it
    must carry ``CLOSE_ENGINE_ERROR`` (1011) so the client treats it as a
    transport failure and reconnects with backoff. The handler task is
    cancelled exactly the way aiohttp's teardown cancels it.
    """

    service = FakeMobileService()
    async with _logged_in_client(tmp_path, service=service) as client:
        csrf = await _csrf(client)
        async with client.ws_connect(
            "/api/v1/mobile/stream",
            protocols=["chatbook-v1", f"csrf.{csrf}"],
        ) as ws:
            for _ in range(100):
                if service._event_queues:
                    break
                await asyncio.sleep(0.02)
            assert service._event_queues
            handler = _stream_handler_task()
            assert handler is not None, "no handle_mobile_stream task is running"
            handler.cancel()

            message = await asyncio.wait_for(ws.receive(), timeout=5)
            assert message.type == WSMsgType.CLOSE
            assert message.data == 1011

    await _assert_subscribers_drained(service)
