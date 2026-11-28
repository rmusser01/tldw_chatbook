"""Mobile companion: the profile's provider, a known workspace, a named refusal.

TASK-34100.5.3.2.2 and TASK-34100.5.3.2.4. The served companion's engine
(``MobileChatService``) runs here over the REAL ``ConsoleProviderGateway``,
which reads the real (bootstrap) profile config. Only the gateway's provider
adapter seam -- ``chat_api_call_fn``, the one function that would put bytes
on the wire -- is a recorder, so each test sees exactly which provider and
model a phone send reaches, and that a refused send reaches none.

Before the fix the engine built its controller with ``provider="openai",
model="gpt-4o-mini"`` whatever the profile chose, so a phone send on a
local-only or Anthropic profile went to OpenAI (or failed for want of an
OpenAI key), and a session created with a desktop workspace id was accepted
only to have every send refused with no reason.
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Web_Server import mobile_api
from tldw_chatbook.Web_Server.mobile_service import MobileChatService

# The real engine's submit path and the real gateway read the guarded config
# loader; the per-test redirect fails those reads closed, so this module keeps
# the bootstrap profile (as Tests/Web_Server/test_mobile_service.py does). The
# profile writes below are restored after each test (TASK-36478); every
# database is tmp_path-owned.
pytestmark = pytest.mark.bootstrap_profile

#: Well-formed stand-ins: the readiness check accepts them, and nothing here
#: can reach a network (the adapter seam is a recorder).
_ANTHROPIC_KEY = "sk-ant-" + "a" * 40
_OPENAI_KEY = "sk-" + "b" * 48

_PROFILE_MODEL = "claude-haiku-4-5"
_REPLY = "PROFILE_PROVIDER_REPLY"
_TERMINAL = frozenset({"run_completed", "run_failed"})


class _RecordingAdapter:
    """The provider adapter seam: records each call, answers OpenAI-shaped."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        # Called on the agent worker thread; keep the record small and never
        # keep the key.
        with self._lock:
            self.calls.append(
                {
                    "api_endpoint": kwargs.get("api_endpoint"),
                    "model": kwargs.get("model"),
                }
            )
        return {"choices": [{"message": {"content": _REPLY}}]}


def _profile_config() -> Mapping[str, object]:
    """The gateway's config reader, as serve.py wires it (fresh, guarded)."""
    from tldw_chatbook.config import load_settings

    return load_settings()


def _set_profile(sections: dict[str, dict[str, Any]]) -> None:
    from tldw_chatbook.config import save_settings_to_cli_config

    assert save_settings_to_cli_config(sections)


class _RefusingTransport:
    """The gateway's own HTTP seam (llama.cpp probes and calls): records each
    request and refuses the connection, as a stopped local server does --
    deterministically, whatever happens to listen on this machine."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append((request.method, str(request.url)))
        raise httpx.ConnectError("connection refused", request=request)


def _gateway(
    adapter: _RecordingAdapter, transport: _RefusingTransport | None = None
) -> ConsoleProviderGateway:
    # ``environ={}``: a developer's exported provider key must not decide
    # readiness here; only the profile does.
    return ConsoleProviderGateway(
        config_provider=_profile_config,
        environ={},
        chat_api_call_fn=adapter,
        http_client=(
            httpx.AsyncClient(transport=httpx.MockTransport(transport))
            if transport is not None
            else None
        ),
    )


async def _subscribe(service: MobileChatService, sink: list[Any]) -> None:
    async for event in service.events():
        sink.append(event)


async def _wait_for(predicate, timeout: float, what: str) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"timed out after {timeout}s waiting for {what}")


async def _send_until_terminal(
    service: MobileChatService, events: list[Any], session_id: str, text: str
) -> Any:
    """Send one draft and return the session's terminal event."""
    before = len(events)
    await service.send(session_id, text)

    def terminal() -> Any:
        return next(
            (
                event
                for event in events[before:]
                if event.session_id == session_id and event.type in _TERMINAL
            ),
            None,
        )

    await _wait_for(lambda: terminal() is not None, 60, "the send's terminal event")
    return terminal()


async def _close(
    service: MobileChatService,
    subscriber: asyncio.Task,
    gateway: ConsoleProviderGateway,
) -> None:
    subscriber.cancel()
    try:
        await subscriber
    except asyncio.CancelledError:
        pass
    await asyncio.wait_for(service.shutdown(), timeout=15)
    await gateway.aclose()


# --------------------------------------------------------------------------- #
# TASK-34100.5.3.2.2: the profile's provider and model                        #
# --------------------------------------------------------------------------- #


async def test_phone_send_reaches_the_profiles_non_openai_provider_and_model(
    tmp_path: Path,
) -> None:
    """AC#1/AC#3: an Anthropic profile's phone send goes to Anthropic.

    RED on 2df861ec7d: the engine's fixed openai/gpt-4o-mini selection is
    resolved instead, so the adapter is never called for anthropic (the
    profile has no OpenAI key, so it is not called at all).
    """
    _set_profile(
        {
            "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
            "api_settings.anthropic": {"api_key": _ANTHROPIC_KEY},
        }
    )
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="profile provider")
        terminal = await _send_until_terminal(service, events, session["id"], "hi")

        assert terminal.type == "run_completed", terminal.payload
        assert adapter.calls, "the phone send reached no provider"
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
        rows = (await service.session_messages(session["id"]))["messages"]
        assert any(m["role"] == "assistant" and _REPLY in m["content"] for m in rows)
    finally:
        await _close(service, subscriber, gateway)


async def test_a_model_chosen_while_serving_applies_to_the_next_new_session(
    tmp_path: Path,
) -> None:
    """AC#1: the companion reads the profile per new session, not once at
    engine build -- a model picked in setup or Settings while ``tldw-serve``
    runs is what the next phone chat uses; an existing chat keeps its own."""
    _set_profile(
        {
            "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
            "api_settings.anthropic": {"api_key": _ANTHROPIC_KEY},
        }
    )
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        first = await service.create_session(title="before the change")
        assert (
            await _send_until_terminal(service, events, first["id"], "one")
        ).type == "run_completed"

        _set_profile({"chat_defaults": {"model": "claude-opus-4-5"}})
        second = await service.create_session(title="after the change")
        adapter.calls.clear()
        assert (
            await _send_until_terminal(service, events, second["id"], "two")
        ).type == "run_completed"
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", "claude-opus-4-5")
        }

        adapter.calls.clear()
        assert (
            await _send_until_terminal(service, events, first["id"], "three")
        ).type == "run_completed"
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
    finally:
        await _close(service, subscriber, gateway)


async def test_restored_phone_session_keeps_the_profiles_provider(
    tmp_path: Path,
) -> None:
    """AC#1: a session restored after a served restart still sends to the
    profile's provider (restore used to hydrate against an empty config)."""
    _set_profile(
        {
            "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
            "api_settings.anthropic": {"api_key": _ANTHROPIC_KEY},
        }
    )
    data_dir = tmp_path / "mobile"
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=data_dir, provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="before restart")
        first = await _send_until_terminal(service, events, session["id"], "one")
        assert first.type == "run_completed", first.payload
    finally:
        await _close(service, subscriber, gateway)

    adapter2 = _RecordingAdapter()
    gateway2 = _gateway(adapter2)
    service2 = MobileChatService(data_dir=data_dir, provider_gateway=gateway2)
    events2: list[Any] = []
    subscriber2 = asyncio.create_task(_subscribe(service2, events2))
    try:
        # The restored identity is the persisted conversation id, read from
        # the listing as a reconnecting phone does.
        listing = service2.sessions
        assert [row["title"] for row in listing] == ["before restart"]
        restored_id = listing[0]["id"]
        terminal = await _send_until_terminal(service2, events2, restored_id, "two")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter2.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
    finally:
        await _close(service2, subscriber2, gateway2)


async def test_restored_conversation_saved_without_settings_takes_the_profiles_provider(
    tmp_path: Path,
) -> None:
    """AC#1: a conversation saved before the fix (its session had no
    settings, so no provider/model was persisted with it) restores onto the
    profile's provider, not onto the empty config's "no provider".

    The pre-fix session shape is built through the store directly, exactly
    as the old ``create_session`` did (no ``settings``).
    """
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )

    _set_profile(
        {
            "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
            "api_settings.anthropic": {"api_key": _ANTHROPIC_KEY},
        }
    )
    data_dir = tmp_path / "mobile"
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=data_dir, provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        engine = await service._ensure_started()
        legacy = engine.store.create_session(title="saved before the fix")
        engine.store.set_session_project_instruction_state(
            legacy.id, ProjectInstructionControlState.legacy_disabled()
        )
        assert engine.store.effective_session_settings(legacy.id) is None
        first = await _send_until_terminal(service, events, legacy.id, "one")
        assert first.type == "run_completed", first.payload
    finally:
        await _close(service, subscriber, gateway)

    adapter2 = _RecordingAdapter()
    gateway2 = _gateway(adapter2)
    service2 = MobileChatService(data_dir=data_dir, provider_gateway=gateway2)
    events2: list[Any] = []
    subscriber2 = asyncio.create_task(_subscribe(service2, events2))
    try:
        restored_id = service2.sessions[0]["id"]
        terminal = await _send_until_terminal(service2, events2, restored_id, "two")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter2.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
    finally:
        await _close(service2, subscriber2, gateway2)


@pytest.mark.parametrize(
    ("profile", "reason_words"),
    [
        pytest.param(
            # The profile's provider has no key, but an OpenAI key IS
            # configured: the send must not fall back to OpenAI.
            {
                "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
                "api_settings.openai": {"api_key": _OPENAI_KEY},
            },
            ("anthropic", "api key"),
            id="chosen-provider-has-no-key",
        ),
        pytest.param(
            # A local-only profile whose server is not running, with an
            # OpenAI key configured: refused, never sent to OpenAI.
            {
                "chat_defaults": {"provider": "llama_cpp", "model": ""},
                "api_settings.llama_cpp": {"api_url": "http://127.0.0.1:9"},
                "api_settings.openai": {"api_key": _OPENAI_KEY},
            },
            ("llama.cpp", "not reachable"),
            id="local-server-not-running",
        ),
        pytest.param(
            # No provider at all: the desktop's one selection builder
            # (TASK-33004.2) reads an empty provider as its default local
            # llama.cpp, so the phone does too -- refused here, since that
            # server is not running, and still never OpenAI.
            {
                "chat_defaults": {"provider": "", "model": ""},
                "api_settings.llama_cpp": {"api_url": "http://127.0.0.1:9"},
                "api_settings.openai": {"api_key": _OPENAI_KEY},
            },
            ("llama.cpp", "not reachable"),
            id="no-provider-selected",
        ),
    ],
)
async def test_phone_send_with_no_usable_provider_is_refused_with_a_reason(
    tmp_path: Path, profile: dict[str, dict[str, Any]], reason_words: tuple[str, ...]
) -> None:
    """AC#2 (and TASK-34100.5.3.2.4 AC#2): no usable provider means the
    phone is told why and nothing reaches any provider.

    RED on 2df861ec7d: the fixed openai selection finds the OpenAI key and
    sends there; and a refusal's ``run_failed`` carries no reason.
    """
    _set_profile(profile)
    adapter = _RecordingAdapter()
    transport = _RefusingTransport()
    gateway = _gateway(adapter, transport)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="no provider")
        terminal = await _send_until_terminal(service, events, session["id"], "hi")

        # Nothing was sent: no adapter call (hosted providers) and no POST
        # on the gateway's own client (llama.cpp); a readiness GET is all.
        assert adapter.calls == []
        assert [r for r in transport.requests if r[0] != "GET"] == []
        local = profile.get("api_settings.llama_cpp", {}).get("api_url")
        if local is not None and profile["chat_defaults"]["provider"] != "Anthropic":
            # The refusal came from probing the profile's own local server
            # through this client (so the no-POST check above is not vacuous).
            # Exact origins: "http://127.0.0.1:9099" starts with ":9" too.
            probed = {url.split("/v1/")[0] for _m, url in transport.requests}
            assert probed == {local}, transport.requests
        assert terminal.type == "run_failed"
        assert terminal.payload["status"] == "send_refused"
        reason = terminal.payload.get("reason")
        assert isinstance(reason, str) and reason.strip(), terminal.payload
        for word in reason_words:
            assert word in reason.lower(), reason
    finally:
        await _close(service, subscriber, gateway)


async def test_phone_send_resolves_the_local_endpoint_as_the_desktop_does(
    tmp_path: Path,
) -> None:
    """AC#1: the selection is built against the live config, as the desktop
    controller's is -- ``[console] llama_cpp_base_url_override`` (read by the
    shared selection builder, not by the gateway) picks the endpoint."""
    _set_profile(
        {
            "chat_defaults": {"provider": "llama_cpp", "model": ""},
            "api_settings.llama_cpp": {"api_url": "http://127.0.0.1:9"},
            "console": {"llama_cpp_base_url_override": "http://127.0.0.1:7"},
        }
    )
    adapter = _RecordingAdapter()
    transport = _RefusingTransport()
    gateway = _gateway(adapter, transport)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="override")
        terminal = await _send_until_terminal(service, events, session["id"], "hi")
        assert terminal.type == "run_failed"
        probed = {url.split("/v1/")[0] for _m, url in transport.requests}
        assert probed == {"http://127.0.0.1:7"}, transport.requests
    finally:
        await _close(service, subscriber, gateway)


# --------------------------------------------------------------------------- #
# TASK-34100.5.3.2.4: workspace ids the companion does not know               #
# --------------------------------------------------------------------------- #


async def test_create_session_rejects_a_workspace_the_companion_does_not_know(
    tmp_path: Path,
) -> None:
    """AC#1/AC#3: a desktop workspace id is refused before a session exists.

    RED on 2df861ec7d: the session is created (and every send to it is then
    refused at the durable commit).
    """
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    subscriber = asyncio.create_task(_subscribe(service, []))
    try:
        with pytest.raises(ValueError, match="workspace-local-1"):
            await service.create_session(
                title="desktop workspace", workspace_id="workspace-local-1"
            )
        assert service.sessions == []

        # The companion's own workspaces and the default still create.
        service.workspace_registry.create_workspace(
            workspace_id="ws-phone", name="Phone"
        )
        known = await service.create_session(title="known", workspace_id="ws-phone")
        assert known["workspace_id"] == "ws-phone"
        default = await service.create_session(title="default")
        assert default["workspace_id"] == "global"
        explicit_default = await service.create_session(
            title="explicit default", workspace_id="global"
        )
        assert explicit_default["workspace_id"] == "global"
    finally:
        await _close(service, subscriber, gateway)


class _Server:
    """The one server attribute the mobile route handlers read."""

    def __init__(self, service: MobileChatService) -> None:
        self._service = service

    def _get_mobile_service(self) -> MobileChatService:
        return self._service


@pytest.mark.loopback_network
async def test_new_conversation_route_answers_400_unknown_workspace(
    tmp_path: Path,
) -> None:
    """AC#1: the REST route names the reason (``400 unknown_workspace``).

    The route table is mounted bare (no auth middleware -- that is
    test_mobile_api.py's subject) over the real service.
    """
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    app = web.Application()
    app.add_routes(mobile_api.build_mobile_routes(_Server(service)))
    try:
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/api/v1/mobile/conversations",
                json={"title": "desktop", "workspace_id": "workspace-local-1"},
            )
            assert refused.status == 400
            assert await refused.json() == {"error": "unknown_workspace"}

            created = await client.post(
                "/api/v1/mobile/conversations", json={"title": "default"}
            )
            assert created.status == 201
            listing = await client.get("/api/v1/mobile/conversations")
            assert [s["title"] for s in (await listing.json())["items"]] == ["default"]
    finally:
        await asyncio.wait_for(service.shutdown(), timeout=15)
        await gateway.aclose()


def test_phone_page_shows_the_refusal_reason() -> None:
    """AC#2 (both tasks): app.js puts ``run_failed``'s reason on screen,
    not only the bare ``send_refused`` code."""
    source = (
        Path(mobile_api.__file__).parent / "static" / "mobile" / "app.js"
    ).read_text(encoding="utf-8")
    branch = re.search(
        r'payload\.status === "send_refused"(?P<body>.*?)syncOpenSession\(\)',
        source,
        re.S,
    )
    assert branch is not None
    assert "payload.reason" in branch.group("body")
