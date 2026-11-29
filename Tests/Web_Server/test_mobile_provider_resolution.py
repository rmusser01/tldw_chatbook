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
import json
import logging
import os
import re
import shutil
import subprocess
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
import toml

from tldw_chatbook.Chat.console_chat_controller import ConsoleSubmitResult
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Web_Server import mobile_api, mobile_service
from tldw_chatbook.Web_Server.mobile_service import MobileChatService

_SERVICE_LOGGER = mobile_service.__name__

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


def _write_profile_as_another_process(
    change: Callable[[dict[str, Any]], None], *, how: str
) -> None:
    """Rewrite config.toml straight on disk, as another process does.

    ``tldw-serve`` is not the only process with this profile open: the
    desktop app and the served browser TUI (a child process) save setup and
    Settings to the same file. Their writes never pass through this
    process's save path, so nothing here invalidates this process's config
    caches. ``how`` is ``"in_place"`` (same inode, an editor's plain save)
    or ``"atomic_replace"`` (a new inode renamed over the file, as the app's
    own writer and most editors do).
    """
    from tldw_chatbook.config import get_cli_config_path

    path = get_cli_config_path()
    data = toml.loads(path.read_text(encoding="utf-8"))
    change(data)
    text = toml.dumps(data)
    if how == "in_place":
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return
    staged = path.with_name(f".{path.name}.other-process")
    staged.write_text(text, encoding="utf-8")
    os.chmod(staged, 0o600)
    os.replace(staged, path)


def _busy_process_config_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model a busy serve process: another reader checked the file just now.

    config.py notices an external edit through a stat it makes at most once
    a second, and the serve process reads its config constantly (each send
    reads it dozens of times), so in a running serve that window is nearly
    always taken by some other read. Widening it makes that state
    deterministic instead of a race against the clock.
    """
    from tldw_chatbook import config

    monkeypatch.setattr(config, "_CONFIG_STAT_THROTTLE_SECONDS", 3600.0)


def _refusal_records(caplog: pytest.LogCaptureFixture, session_id: str) -> list[str]:
    """The serve log's refusal lines for one session."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _SERVICE_LOGGER
        and record.getMessage().startswith(
            f"mobile send refused session_id={session_id} "
        )
    ]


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


async def _wait_for(predicate, seconds: float, what: str) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"timed out after {seconds}s waiting for {what}")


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
    """AC#1: a phone session's persisted provider and model survive a served
    restart, so the restored session sends where it did before.

    The settings persisted with the session decide here; the live-config
    hydration for a conversation saved WITHOUT settings is pinned by
    ``test_restored_conversation_saved_without_settings_takes_the_profiles_provider``.
    """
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
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    profile: dict[str, dict[str, Any]],
    reason_words: tuple[str, ...],
) -> None:
    """AC#2 (and TASK-34100.5.3.2.4 AC#2): no usable provider means the
    phone is told why, the serve log names the same reason, and nothing
    reaches any provider.

    RED on 2df861ec7d: the fixed openai selection finds the OpenAI key and
    sends there; and a refusal's ``run_failed`` carries no reason.
    """
    caplog.set_level(logging.INFO, logger=_SERVICE_LOGGER)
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

        # The serve log names the same reason (TASK-34100.5.3.2.4 AC#2), and
        # no key from the profile reaches any log record.
        logged = _refusal_records(caplog, session["id"])
        assert len(logged) == 1, logged
        for word in reason_words:
            assert word in logged[0].lower(), logged
        for key in (_OPENAI_KEY, _ANTHROPIC_KEY):
            assert all(key not in r.getMessage() for r in caplog.records)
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


@pytest.mark.parametrize("how", ["in_place", "atomic_replace"])
async def test_a_model_chosen_in_another_process_applies_to_the_next_new_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """AC#1: setup or Settings run in the desktop app or the served browser
    TUI -- other processes -- reach the next phone chat without a restart.

    The engine is built (first send) on the running loop, then config.toml
    is rewritten on disk by "another process", with this process's other
    config readers keeping config.py's once-a-second edit check busy, as a
    live serve does. Review round r1 (g05v6-v1-F1): the companion kept
    sending to the provider configured when ``tldw-serve`` started; live, a
    profile switched to llama.cpp in the wizard still sent to OpenAI.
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
        first = await service.create_session(title="before the change")
        assert (
            await _send_until_terminal(service, events, first["id"], "one")
        ).type == "run_completed"
        assert {c["model"] for c in adapter.calls} == {_PROFILE_MODEL}

        _busy_process_config_readers(monkeypatch)
        _write_profile_as_another_process(
            lambda data: data["chat_defaults"].update(model="claude-opus-4-5"),
            how=how,
        )
        adapter.calls.clear()
        second = await service.create_session(title="after the change")
        terminal = await _send_until_terminal(service, events, second["id"], "two")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", "claude-opus-4-5")
        }
    finally:
        await _close(service, subscriber, gateway)


async def test_a_key_added_in_another_process_lets_the_next_phone_send_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC#1/AC#2: the provider gateway resolves keys through the same reader,
    so a key saved in the desktop's Settings while ``tldw-serve`` runs is
    seen by the next phone send instead of only after a restart."""
    _set_profile({"chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL}})
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        first = await service.create_session(title="no key yet")
        refused = await _send_until_terminal(service, events, first["id"], "one")
        assert refused.type == "run_failed", refused.payload
        assert "api key" in refused.payload["reason"].lower(), refused.payload
        assert adapter.calls == []

        _busy_process_config_readers(monkeypatch)
        _write_profile_as_another_process(
            lambda data: data.setdefault("api_settings", {})
            .setdefault("anthropic", {})
            .update(api_key=_ANTHROPIC_KEY),
            how="atomic_replace",
        )
        second = await service.create_session(title="key added")
        terminal = await _send_until_terminal(service, events, second["id"], "two")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
    finally:
        await _close(service, subscriber, gateway)


#: The template's own default (review round r2's live repro): OpenAI, which
#: an OpenAI key from the environment or the profile reads as Ready.
_TEMPLATE_DEFAULT = {"provider": "OpenAI", "model": "gpt-5.6-terra"}
_LOCAL_URL = "http://127.0.0.1:9"


def _make_anthropic(data: dict[str, Any]) -> None:
    data["chat_defaults"].update(provider="Anthropic", model=_PROFILE_MODEL)
    data.setdefault("api_settings", {}).setdefault("anthropic", {}).update(
        api_key=_ANTHROPIC_KEY
    )


def _make_local_only(data: dict[str, Any]) -> None:
    data["chat_defaults"].update(provider="llama_cpp", model="")
    data.setdefault("api_settings", {}).setdefault("llama_cpp", {}).update(
        api_url=_LOCAL_URL
    )


def _make_openai(data: dict[str, Any]) -> None:
    data["chat_defaults"].update(**_TEMPLATE_DEFAULT)
    data.setdefault("api_settings", {}).setdefault("openai", {}).update(
        api_key=_OPENAI_KEY
    )


def _session_provider(service: MobileChatService, session_id: str) -> str:
    from tldw_chatbook.Chat.provider_readiness import provider_config_key

    settings = service._require_engine().store.session_settings(session_id)
    assert settings is not None
    return provider_config_key(settings.provider)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_make_anthropic, id="to-anthropic"),
        pytest.param(_make_local_only, id="to-local-only"),
    ],
)
async def test_an_unused_phone_chat_follows_a_provider_chosen_in_another_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict[str, Any]], None],
) -> None:
    """Review round r2 (F-r2-1): a phone chat with no messages yet sends to
    the provider the profile has NOW, not the one it had when the chat was
    opened.

    The reviewer's live repro: a phone chat opened while the profile still
    had the template's OpenAI default (never chosen; an OpenAI key made it
    Ready), then setup in the desktop app made the profile local-only, and
    the first send in that untouched chat went to api.openai.com. The
    desktop moves an untouched Console chat to setup's choice (ADR-095 D1,
    ``test_saving_setup_exit_moves_an_untouched_console_chat_to_setup_
    choice``); the phone now does the same before the readiness gate.

    RED on 3cf01033c9: the send goes to OpenAI in both cases.
    """
    _set_profile(
        {
            "chat_defaults": dict(_TEMPLATE_DEFAULT),
            "api_settings.openai": {"api_key": _OPENAI_KEY},
        }
    )
    adapter = _RecordingAdapter()
    transport = _RefusingTransport()
    gateway = _gateway(adapter, transport)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="opened on the template")
        assert _session_provider(service, session["id"]) == "openai"

        _busy_process_config_readers(monkeypatch)
        _write_profile_as_another_process(change, how="atomic_replace")
        terminal = await _send_until_terminal(service, events, session["id"], "hi")

        assert all(c["api_endpoint"] != "openai" for c in adapter.calls), adapter.calls
        if change is _make_anthropic:
            assert terminal.type == "run_completed", terminal.payload
            assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
                ("anthropic", _PROFILE_MODEL)
            }
            assert _session_provider(service, session["id"]) == "anthropic"
            return
        # Local-only, server not running: refused after probing the
        # profile's own local server, and nothing went anywhere else.
        assert adapter.calls == []
        assert terminal.type == "run_failed", terminal.payload
        assert "llama.cpp" in terminal.payload["reason"].lower(), terminal.payload
        probed = {url.split("/v1/")[0] for _m, url in transport.requests}
        assert probed == {_LOCAL_URL}, transport.requests
        assert _session_provider(service, session["id"]) == "llama_cpp"
    finally:
        await _close(service, subscriber, gateway)


async def test_a_phone_chat_with_messages_keeps_its_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round r2 (F-r2-1), desktop parity: once a chat has messages it
    keeps its provider when the profile changes; only a new or still-unused
    chat follows the profile (ADR-095 D1)."""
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
        used = await service.create_session(title="used before the change")
        first = await _send_until_terminal(service, events, used["id"], "one")
        assert first.type == "run_completed", first.payload

        _busy_process_config_readers(monkeypatch)
        _write_profile_as_another_process(_make_openai, how="atomic_replace")
        adapter.calls.clear()
        again = await _send_until_terminal(service, events, used["id"], "two")
        assert again.type == "run_completed", again.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }

        # The change itself was seen: a new chat takes it.
        adapter.calls.clear()
        fresh = await service.create_session(title="after the change")
        third = await _send_until_terminal(service, events, fresh["id"], "three")
        assert third.type == "run_completed", third.payload
        assert {c["api_endpoint"] for c in adapter.calls} == {"openai"}
    finally:
        await _close(service, subscriber, gateway)


@pytest.mark.parametrize("why", ["settings-of-its-own", "user-work"])
async def test_a_phone_chat_without_default_provenance_keeps_its_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """Review round r2 (F-r2-1): the follow rule is the desktop's, so a chat
    with no messages still keeps its settings when they are not the
    defaults it was created with (a restored or source-owned session, built
    here through the store with no baseline) or the store has marked user
    work on it. The phone has no per-chat provider choice or rename today,
    so the user-work flag is set directly, as any of the store's seams
    (title, prompt mixins, endpoint adoption) would set it."""
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )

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
        engine = await service._ensure_started()
        if why == "settings-of-its-own":
            own = engine.store.create_session(
                title="settings of its own",
                settings=MobileChatService._new_session_settings(),
            )
            engine.store.set_session_project_instruction_state(
                own.id, ProjectInstructionControlState.legacy_disabled()
            )
            session_id = own.id
        else:
            session_id = (await service.create_session(title="user work"))["id"]
            next(
                s for s in engine.store.sessions() if s.id == session_id
            ).has_user_work = True

        _busy_process_config_readers(monkeypatch)
        _write_profile_as_another_process(_make_openai, how="atomic_replace")
        terminal = await _send_until_terminal(service, events, session_id, "hi")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
    finally:
        await _close(service, subscriber, gateway)


async def test_an_unreadable_profile_does_not_move_an_unused_phone_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round r2 (F-r2-1): a config read that fails (the snapshot's
    fence gives ``{}``) is not a new choice. An unused chat keeps its
    provider instead of taking an empty config's defaults (the local
    llama.cpp default endpoint, which the user never chose)."""
    _set_profile(
        {
            "chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL},
            "api_settings.anthropic": {"api_key": _ANTHROPIC_KEY},
        }
    )
    adapter = _RecordingAdapter()
    transport = _RefusingTransport()
    gateway = _gateway(adapter, transport)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        session = await service.create_session(title="config unreadable")
        monkeypatch.setattr(mobile_service, "profile_config_snapshot", lambda: {})
        terminal = await _send_until_terminal(service, events, session["id"], "hi")
        assert terminal.type == "run_completed", terminal.payload
        assert {(c["api_endpoint"], c["model"]) for c in adapter.calls} == {
            ("anthropic", _PROFILE_MODEL)
        }
        assert transport.requests == []
    finally:
        await _close(service, subscriber, gateway)


def test_profile_config_snapshot_is_fenced(monkeypatch: pytest.MonkeyPatch) -> None:
    """A config load that raises (e.g. the ADR-126 ``RecoveryRequired``
    fence) reads as an empty profile -- no provider, no key -- so a send is
    refused with a reason instead of crashing the send path."""
    from tldw_chatbook import config

    def refuse(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("config load refused")

    monkeypatch.setattr(config, "load_settings", refuse)
    assert mobile_service.profile_config_snapshot() == {}


@pytest.mark.parametrize("how", ["in_place", "atomic_replace"])
def test_profile_config_snapshot_reloads_only_when_the_file_changed(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Review round r2 (g05v6-r2-F1): an unchanged file is served from the
    warm cache, and only a changed one is rebuilt.

    The companion reads this snapshot from four gateway sites per send, on
    the event-loop thread, and a forced rebuild costs ~121 ms cold. So two
    reads of an unchanged file are the SAME mapping object (no rebuild),
    and a read after another process wrote the file is a NEW object with
    the new value. Object identity, not a call counter: wrapping
    ``config._load_settings_uncached`` breaks its ``_config_participants
    .guarded`` decorator. Before this test, forcing a rebuild on every
    read (``changed = True``) kept every test in this file green.
    """
    _set_profile({"chat_defaults": {"provider": "Anthropic", "model": _PROFILE_MODEL}})
    first = mobile_service.profile_config_snapshot()
    second = mobile_service.profile_config_snapshot()
    assert first["chat_defaults"]["model"] == _PROFILE_MODEL
    assert second is first, "an unchanged config file was rebuilt"

    _busy_process_config_readers(monkeypatch)
    _write_profile_as_another_process(
        lambda data: data["chat_defaults"].update(model="claude-opus-4-5"),
        how=how,
    )
    after = mobile_service.profile_config_snapshot()
    assert after is not first, "a changed config file was served from the cache"
    assert after["chat_defaults"]["model"] == "claude-opus-4-5"
    assert mobile_service.profile_config_snapshot() is after


async def test_the_production_gateway_reads_the_engines_config_reader() -> None:
    """serve.py's gateway and the engine resolve one config: the gateway's
    reader IS ``profile_config_snapshot``, not a private copy of it."""
    from tldw_chatbook.Web_Server.serve import _build_production_mobile_provider_gateway

    gateway = _build_production_mobile_provider_gateway()
    try:
        assert gateway._config_provider is mobile_service.profile_config_snapshot
    finally:
        await gateway.aclose()


_LONG_TAIL = " ".join(["because"] * 120)
_STANDALONE_KEY = "sk-proj-" + "R7" * 20
_ANTHROPIC_SHAPED_KEY = "sk-ant-api03-" + "Q9" * 20


@pytest.mark.parametrize(
    ("visible_copy", "logged_reason"),
    [
        pytest.param(
            "",
            mobile_service._GENERIC_REFUSAL_REASON,
            id="no-sentence-gets-the-generic-one",
        ),
        pytest.param(
            f"Provider refused: keys {_STANDALONE_KEY} and "
            f"{_ANTHROPIC_SHAPED_KEY} were rejected.",
            "Provider refused: keys ***REDACTED*** and ***REDACTED*** were rejected.",
            id="credential-shaped-is-redacted",
        ),
        pytest.param(
            f"Provider refused {_LONG_TAIL}",
            None,
            id="long-is-cut-to-the-bound",
        ),
    ],
)
async def test_the_refusal_log_line_is_redacted_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    visible_copy: str,
    logged_reason: str | None,
) -> None:
    """TASK-34100.5.3.2.4 AC#2: the serve log's refusal line goes through the
    log redactor and its 300-character bound; the phone's ``run_failed``
    reason is the engine's whole sentence, or the generic sentence when the
    engine gave none.

    The engine's submit is the stub here: no real refusal sentence carries a
    credential or runs this long, so this is the only way to put one in the
    reason. (Review round r1, F1 / g05-te-1: dropping the reason or the
    redaction from that line kept every test green.)
    """
    caplog.set_level(logging.INFO, logger=_SERVICE_LOGGER)
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    events: list[Any] = []
    subscriber = asyncio.create_task(_subscribe(service, events))
    try:
        engine = await service._ensure_started()

        async def refuse(*_args: Any, **_kwargs: Any) -> ConsoleSubmitResult:
            return ConsoleSubmitResult(
                accepted=False, should_clear_draft=False, visible_copy=visible_copy
            )

        monkeypatch.setattr(engine.controller, "submit_draft", refuse)
        session = await service.create_session(title="stub refusal")
        terminal = await _send_until_terminal(service, events, session["id"], "hi")

        assert terminal.type == "run_failed"
        assert terminal.payload["reason"] == (
            visible_copy or mobile_service._GENERIC_REFUSAL_REASON
        )
        assert adapter.calls == []
        [line] = _refusal_records(caplog, session["id"])
        reason_part = line.split(" reason=", 1)[1]
        if logged_reason is not None:
            assert reason_part == logged_reason
            return
        # Cut on a token boundary at the bound, then the cut's marker.
        head, marker = reason_part.split("… [truncated, ", 1)
        assert head.startswith("Provider refused because because")
        assert len(head) <= mobile_service._REFUSAL_LOG_CHARS
        assert marker == f"{len(visible_copy)} chars]"
    finally:
        await _close(service, subscriber, gateway)


# --------------------------------------------------------------------------- #
# TASK-34100.5.3.2.4: workspace ids the companion does not know               #
# --------------------------------------------------------------------------- #


async def test_create_session_rejects_a_workspace_the_companion_does_not_know(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """AC#1/AC#3: a desktop workspace id is refused before a session exists,
    and the serve log names the reason.

    RED on 2df861ec7d: the session is created (and every send to it is then
    refused at the durable commit).
    """
    caplog.set_level(logging.INFO, logger=_SERVICE_LOGGER)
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
        assert [
            r.getMessage()
            for r in caplog.records
            if r.name == _SERVICE_LOGGER and "session refused" in r.getMessage()
        ] == ["mobile session refused reason=unknown_workspace"]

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




@pytest.mark.loopback_network
async def test_a_workspace_registry_failure_answers_a_named_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review round r1 (F3): the workspace lookup can fail on storage. That
    is not the caller's mistake, but the route still answers a named error
    (``503 workspace_unavailable``) and creates nothing, instead of an
    unhandled 500; a default session, which needs no lookup, still creates."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from tldw_chatbook.Workspaces.registry_service import (
        WorkspaceRegistryServiceError,
    )

    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    await service._ensure_started()

    def broken(_workspace_id: str) -> None:
        raise WorkspaceRegistryServiceError("workspace storage failed")

    monkeypatch.setattr(service.workspace_registry, "get_workspace", broken)
    app = web.Application()
    app.add_routes(mobile_api.build_mobile_routes(_Server(service)))
    try:
        with pytest.raises(mobile_service.MobileWorkspaceUnavailable):
            await service.create_session(title="phone", workspace_id="ws-phone")
        async with TestClient(TestServer(app)) as client:
            refused = await client.post(
                "/api/v1/mobile/conversations",
                json={"title": "phone", "workspace_id": "ws-phone"},
            )
            assert refused.status == 503
            assert await refused.json() == {"error": "workspace_unavailable"}
            created = await client.post(
                "/api/v1/mobile/conversations", json={"title": "default"}
            )
            assert created.status == 201
            listing = await client.get("/api/v1/mobile/conversations")
            assert [s["title"] for s in (await listing.json())["items"]] == ["default"]
    finally:
        await asyncio.wait_for(service.shutdown(), timeout=15)
        await gateway.aclose()


@pytest.mark.loopback_network
async def test_a_send_refused_for_a_turn_in_flight_tells_the_phone_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """TASK-34100.5.3.2.4 AC#2 (review round r1, F2 / g05v6-v1-F2): the
    pre-validation refusal -- a second device or tab sending while this
    chat's turn still runs -- answers ``409`` with the reason, not only the
    ``send_refused`` code, and the serve log names it.

    The engine's submit is parked on an event so the first turn is
    deterministically still in flight when the second send arrives.
    """
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    caplog.set_level(logging.INFO, logger=_SERVICE_LOGGER)
    adapter = _RecordingAdapter()
    gateway = _gateway(adapter)
    service = MobileChatService(data_dir=tmp_path / "mobile", provider_gateway=gateway)
    engine = await service._ensure_started()
    release = asyncio.Event()

    async def parked(*_args: Any, **_kwargs: Any) -> ConsoleSubmitResult:
        await release.wait()
        return ConsoleSubmitResult(accepted=False, should_clear_draft=False)

    monkeypatch.setattr(engine.controller, "submit_draft", parked)
    app = web.Application()
    app.add_routes(mobile_api.build_mobile_routes(_Server(service)))
    try:
        async with TestClient(TestServer(app)) as client:
            created = await client.post(
                "/api/v1/mobile/conversations", json={"title": "two devices"}
            )
            sid = (await created.json())["session"]["id"]
            url = f"/api/v1/mobile/conversations/{sid}/messages"
            first = await client.post(url, json={"text": "one"})
            assert first.status == 202
            second = await client.post(url, json={"text": "two"})
            assert second.status == 409
            body = await second.json()
            assert body == {
                "error": "send_refused",
                "reason": mobile_service.TURN_IN_FLIGHT_REASON,
            }
            assert "still" in body["reason"] and "reply" in body["reason"]
            assert _refusal_records(caplog, sid) == [
                f"mobile send refused session_id={sid} reason=turn_in_flight"
            ]
    finally:
        release.set()
        await asyncio.wait_for(service.shutdown(), timeout=15)
        await gateway.aclose()


# --------------------------------------------------------------------------- #
# The phone page (static/mobile/app.js) shows the reason                      #
# --------------------------------------------------------------------------- #

_APP_JS = Path(mobile_api.__file__).parent / "static" / "mobile" / "app.js"


def _js_code(segment: str) -> str:
    """A JS segment with its comments removed and its whitespace collapsed.

    Only used on segments with no ``//`` inside a string literal.
    """
    segment = re.sub(r"/\*.*?\*/", " ", segment, flags=re.S)
    segment = re.sub(r"//[^\n]*", " ", segment)
    return " ".join(segment.split())


def _app_js_segment(start: str, end: str) -> str:
    source = _APP_JS.read_text(encoding="utf-8")
    match = re.search(re.escape(start) + r"(?P<body>.*?)" + re.escape(end), source, re.S)
    assert match is not None, f"app.js has no {start!r} ... {end!r} segment"
    return _js_code(match.group("body"))


def test_phone_page_shows_the_refusal_reason() -> None:
    """AC#2 (both tasks): app.js shows a refusal's reason, from both places a
    refusal reaches the page, not only the bare code.

    Structural, comments stripped: the ``run_failed`` send-refused branch
    and the REST helper's error throw both hand the payload to
    ``refusalText``, whose behaviour the next test runs. (Review round r1,
    F4 / g05-te-2: a token-presence check passed a page that showed only
    the code, e.g. with ``payload.reason`` left in a comment.)
    """
    branch = _app_js_segment('payload.status === "send_refused"', "syncOpenSession()")
    assert 'showError(refusalText(payload, "send_refused"));' in branch, branch
    api_body = _app_js_segment("async function api(", "return data;")
    assert (
        'throw refusalText(data, code || "http_" + response.status);' in api_body
    ), api_body


def test_phone_page_refusal_text_prefers_the_reason_sentence(tmp_path: Path) -> None:
    """The page's ``refusalText`` run in Node: a non-blank string ``reason``
    wins; anything else falls back to the code it was given."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to run app.js's refusalText")
    source = _APP_JS.read_text(encoding="utf-8")
    match = re.search(r"\n  function refusalText\(payload, code\) \{\n.*?\n  \}\n", source, re.S)
    assert match is not None, "app.js has no top-level refusalText(payload, code)"
    cases = [
        [{"reason": "llama.cpp server is not reachable"}, "send_refused"],
        [{"reason": "  spaced  "}, "send_refused"],
        [{"reason": "   "}, "send_refused"],
        [{"reason": 42}, "send_refused"],
        [{}, "send_refused"],
        [None, "http_500"],
    ]
    probe = tmp_path / "refusal_text.js"
    probe.write_text(
        match.group(0)
        + "\nconst cases = "
        + json.dumps(cases)
        + ";\nconsole.log(JSON.stringify(cases.map(([p, c]) => refusalText(p, c))));\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [node, str(probe)],
        cwd=tmp_path,
        env={"PATH": str(Path(node).parent)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert json.loads(completed.stdout) == [
        "llama.cpp server is not reachable",
        "spaced",
        "send_refused",
        "send_refused",
        "send_refused",
        "http_500",
    ]
