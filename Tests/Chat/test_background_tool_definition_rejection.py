"""A background run names the tool a provider refused, and keeps nothing else.

TASK-33621.26 (owner decision 2026-11-29). Wake and goal runs dispatch under
the sensitive error policy, which rewrites a provider failure to "<Type> from
<endpoint>." and drops its body. A normal send whose request a provider
refuses because of one of Chatbook's tool definitions names that tool
(TASK-33621.1); a background run's card said only "bad request", plus advice
to turn Streaming off, so nobody could tell which tool to switch off.

The fix matches the provider's text against the names of the tools that
request actually sent, before the rewrite discards it, and keeps only that
name. These tests run each background origin through the real controller,
the real goal coordinator / fleet-wake coordinator, ConsoleAgentBridge,
AgentService, ConsoleProviderGateway, ``chat_api_call`` and the real
Anthropic and OpenAI adapters. Only the provider's HTTP answer is local: a
loopback server that refuses one named tool.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from Tests.agent_runs_owner import owned_agent_runs_db
from Tests.Chat.test_automatic_provider_budget import resolution as _resolution
from Tests.Chat.test_automatic_wake_budget import close_rig, queue_result, result_for
from Tests.Chat.test_console_fleet_wake import _controller_rig, _settle
from Tests.Chat.test_console_goal_dispatch import build_goal_rig, stores  # noqa: F401
from tldw_chatbook.Chat.Chat_Functions import chat_api_call
from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.refused_stream import REFUSED_STREAM_ADVICE

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.loopback_network]

#: The sent tool every case refuses: a builtin both origins send (the goal
#: scopes it; a wake run offers it with the rest of the default set).
TOOL = "get_current_datetime"

#: Content a provider's error text can carry that must never outlive the
#: sensitive rewrite: an echoed prompt, an API-key-shaped string, a URL whose
#: query holds a token, and the provider's request id. Each is unique to the
#: provider's answer, so finding one anywhere means it leaked.
ECHO = "ECHOED-PROMPT-7Q2X-you-asked-about-the-quarterly-numbers"
KEY = "sk-proj-" + "Zx9Kq2Lm" * 5
QUERY = "QUERY-SENTINEL-5581"
URL = f"https://callback.example.test/hook?session={QUERY}&sig=abc123"
REQUEST_ID = "req_SENTINEL_8812"
SENTINELS = (ECHO, KEY, QUERY, "callback.example.test", REQUEST_ID)

#: Advice that blames the model; a refused tool definition fails every model.
MODEL_ADVICE = ("Confirm the model is still available", "model picker")


# ---------------------------------------------------------------------------
# The provider: a loopback server answering Anthropic's and OpenAI's shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Shape:
    """One provider wire shape the adapters really speak."""

    id: str
    provider: str
    display: str
    streaming: bool

    def refusal(self, names: list[str], blamed: str | None, *, leak: bool) -> bytes:
        """The provider's 400 body blaming ``blamed`` (a sent name or not).

        The text is each provider's real answer to a tool whose property says
        ``{"type": "nonsense"}``, captured with curl on 2026-11-29.
        """
        extra = f" Your prompt was: '{ECHO}'. Key {KEY}. See {URL}" if leak else ""
        if self.provider == "anthropic":
            # Anthropic names a tool by its position only.
            index = names.index(blamed) if blamed in names else len(names) + 90
            body = {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": (
                        f"tools.{index}.custom.input_schema: JSON schema is "
                        "invalid. It must match JSON Schema draft 2020-12 "
                        "(https://json-schema.org/draft/2020-12). Learn more "
                        "about tool use at https://platform.claude.com/docs/"
                        f"en/agents-and-tools/tool-use/overview.{extra}"
                    ),
                },
                "request_id": REQUEST_ID,
            }
        else:
            # OpenAI names it and points at it; an unsent name points nowhere.
            index = names.index(blamed) if blamed in names else len(names) + 90
            body = {
                "error": {
                    "message": (
                        f"Invalid schema for function '{blamed}': 'nonsense' "
                        f"is not valid under any of the given schemas.{extra}"
                    ),
                    "type": "invalid_request_error",
                    "param": f"tools[{index}].function.parameters",
                    "code": "invalid_function_parameters",
                }
            }
        return json.dumps(body).encode()


SHAPES = [
    _Shape("anthropic-stream", "anthropic", "Anthropic", True),
    _Shape("openai-stream", "openai", "OpenAI", True),
    _Shape("openai", "openai", "OpenAI", False),
]


class _ProviderServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, shape: _Shape) -> None:
        super().__init__(("127.0.0.1", 0), _ProviderHandler)
        self.shape = shape
        self.blame: Callable[[list[str]], str | None] = lambda _names: TOOL
        self.leak = False
        #: When set, answered verbatim instead of ``shape.refusal``.
        self.body: bytes | None = None
        self.sent_names: list[list[str]] = []

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/v1"


class _ProviderHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 - http.server contract
        server = self.server
        assert isinstance(server, _ProviderServer)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        names = [
            tool.get("name") or (tool.get("function") or {}).get("name")
            for tool in payload.get("tools") or []
        ]
        server.sent_names.append(names)
        body = server.body or server.shape.refusal(
            names, server.blame(names), leak=server.leak
        )
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, _format: str, *_args: object) -> None:
        return


@contextmanager
def _provider(shape: _Shape) -> Iterator[_ProviderServer]:
    server = _ProviderServer(shape)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _selected(shape: _Shape, server: _ProviderServer):
    return _resolution(
        provider=shape.provider,
        execution_key=shape.provider,
        readiness_key=shape.provider,
        base_url=server.base_url,
        model="claude-haiku-4-5" if shape.provider == "anthropic" else "gpt-4.1-mini",
        api_key="test-key-not-real-0042",
        streaming=shape.streaming,
    )


# ---------------------------------------------------------------------------
# The background origins, each through its real coordinator and controller
# ---------------------------------------------------------------------------


def _ensured(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class _Run:
    """What one background run left behind."""

    card: str
    run_state_copy: str
    rows: list[str]


def _failure_card(store, session_id: str) -> str | None:
    rows = [
        message.content
        for message in store.messages_for_session(session_id)
        if message.role is ConsoleMessageRole.SYSTEM
        and message.content.startswith("Provider error from")
    ]
    return rows[-1] if rows else None


async def _wake_run(tmp_path: Path, monkeypatch, selected) -> _Run:
    """A finished background sub-agent wakes its supervisor (attempt 'wake').

    The failed call leaves the chain ``review_required`` (``usage_unknown``),
    and the wake's deadline watcher polls every 0.25 s: when its poll lands
    before the turn settles, it stops the turn, which then ends "stopped"
    with no failure row at all (TASK-43340). These tests are about that
    row's copy, so the shipped watcher starts once the row is down.
    """
    from tldw_chatbook.Chat.console_fleet_wake import ConsoleFleetWakeCoordinator
    from tldw_chatbook.Chat.console_project_instructions import (
        ProjectInstructionControlState,
    )

    # The goal fixture already owns tmp_path / "runs.db".
    rig = _controller_rig(_ensured(tmp_path / "wake"))
    _chacha, _app, db, store, session, _gateway, _bridge, controller = rig
    shipped_watch = ConsoleFleetWakeCoordinator._watch_deadline

    async def watch_after_the_row(coordinator, authorization, delivery_task):
        await _settle(
            lambda: (
                _failure_card(store, session.id) is not None or delivery_task.done()
            ),
            seconds=60,
        )
        await shipped_watch(coordinator, authorization, delivery_task)

    monkeypatch.setattr(
        ConsoleFleetWakeCoordinator, "_watch_deadline", watch_after_the_row
    )
    gateway = ConsoleProviderGateway()  # the real chat_api_call

    async def resolve(_selection):
        return selected

    gateway.resolve_for_send = resolve
    controller.provider_gateway = gateway
    session.project_instruction_state = ProjectInstructionControlState.legacy_disabled()
    controller.update_agent_runtime(
        bridge=ConsoleAgentBridge(
            agent_runs_db=db, store=store, provider_gateway=gateway
        ),
        enabled=True,
    )
    chain = db.automatic_work.create_chain(session.id, root_submission_id="manual")
    try:
        queue_result(rig, result_for(rig, chain))
        assert await _settle(
            lambda: _failure_card(store, session.id) is not None, seconds=60
        ), [
            (m.role, m.status, m.content[:80])
            for m in store.messages_for_session(session.id)
        ]
        return _Run(
            card=_failure_card(store, session.id) or "",
            run_state_copy=controller.run_state_for(session.id).visible_copy,
            rows=[m.content for m in store.messages_for_session(session.id)],
        )
    finally:
        await close_rig(rig)
        await gateway.aclose()


async def _goal_run(goal_stores, monkeypatch, selected) -> _Run:
    """One goal iteration (attempt 'goal_iteration') scoped to TOOL."""
    from tldw_chatbook.Agents.goal_models import GoalToolScope

    runs, persistence, registry, request = goal_stores
    request = request.model_copy(
        update={"tool_scope": GoalToolScope(catalog_tools=(f"builtin:{TOOL}",))}
    )
    goal, store, session, controller, coordinator, gateway, _calls = build_goal_rig(
        (runs, persistence, registry, request),
        monkeypatch,
        chat_api_call,  # the real dispatcher, unwrapped
        resolved=selected,
    )
    try:
        result = await coordinator.dispatch_once(goal.id)
        assert result.outcome is not None and result.outcome.status == "error", result
        return _Run(
            card=_failure_card(store, session.id) or "",
            run_state_copy=controller.run_state_for(session.id).visible_copy,
            rows=[m.content for m in store.messages_for_session(session.id)],
        )
    finally:
        await gateway.aclose()


ORIGINS = ["wake", "goal"]


async def _background_run(
    origin, shape, tmp_path, goal_stores, monkeypatch, *, blame, leak=False
):
    with _provider(shape) as server:
        server.blame = blame
        server.leak = leak
        selected = _selected(shape, server)
        if origin == "wake":
            run = await _wake_run(tmp_path, monkeypatch, selected)
        else:
            run = await _goal_run(goal_stores, monkeypatch, selected)
        assert server.sent_names, "the provider was never called"
        assert all(TOOL in names for names in server.sent_names), server.sent_names
    return run


def _normal_send_card(tmp_path: Path, shape: _Shape) -> str:
    """The same refusal on an ordinary (non-background) Console reply."""
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

    tmp_path.mkdir(parents=True, exist_ok=True)
    with _provider(shape) as server:
        selected = _selected(shape, server)
        store = ConsoleChatStore()
        session = store.ensure_session()
        store.append_message(session.id, role=ConsoleMessageRole.USER, content="hello")
        assistant = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        runs = owned_agent_runs_db(tmp_path / "normal-runs.db", client_id="normal")
        try:
            _run_id, outcome = ConsoleAgentBridge(
                agent_runs_db=runs,
                store=store,
                provider_gateway=ConsoleProviderGateway(),
            ).run_reply(
                conversation_id="normal-send",
                session_id=session.id,
                resolution=selected,
                assistant_message_id=assistant.id,
                model=selected.model,
                session_system_prompt="",
                agent_messages=[{"role": "user", "content": "hello"}],
                should_cancel=lambda: False,
            )
        finally:
            runs.close()
        assert server.sent_names and TOOL in server.sent_names[0]
    return ConsoleChatController._agent_failure_visible_copy(outcome)


def _settled_copy(origin: str, run: _Run) -> str:
    """The run-state copy a finished run leaves: a wake turn keeps its
    failure; the goal coordinator settles the session once its iteration
    ends (``ConsoleGoalCoordinator._dispatch_owned``)."""
    return run.card if origin == "wake" else "Goal iteration settled."


def _head(shape: _Shape) -> str:
    return f"Provider error from {shape.display}: bad request. Status: 400."


def _tool_sentence(normal_card: str) -> str:
    start = normal_card.index("The provider rejected the tool definition for ")
    return normal_card[start:]


# ---------------------------------------------------------------------------
# 1. The background card names the refused tool, in the normal send's words
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", SHAPES, ids=[s.id for s in SHAPES])
@pytest.mark.parametrize("origin", ORIGINS)
async def test_a_background_run_names_the_refused_tool_like_a_normal_send(
    origin,
    shape,
    tmp_path,
    stores,  # noqa: F811 - the goal rig's real three-store fixture
    monkeypatch,
):
    normal = _normal_send_card(tmp_path, shape)
    sentence = _tool_sentence(normal)
    assert sentence.startswith(
        f"The provider rejected the tool definition for {TOOL} before the model "
        "ran, so choosing another model will not help."
    ), normal

    run = await _background_run(
        origin, shape, tmp_path, stores, monkeypatch, blame=lambda _names: TOOL
    )

    # Identical tool copy; only the head differs, because the sensitive
    # policy keeps the provider's own sentence off a background card.
    assert run.card == f"{_head(shape)} {sentence}", run.card
    assert run.run_state_copy == _settled_copy(origin, run)
    assert REFUSED_STREAM_ADVICE not in run.card
    for advice in MODEL_ADVICE:
        assert advice not in run.card


# ---------------------------------------------------------------------------
# 2. Only the tool name survives the rewrite: card, rows, durable bytes, logs
# ---------------------------------------------------------------------------


def _durable_bytes(roots: list[Path], since: float) -> dict[str, bytes]:
    """Every file a run could have written: databases (with -wal/-shm),
    run logs, diagnostics. Files under a shared root count only when the
    test touched them."""
    found: dict[str, bytes] = {}
    for index, root in enumerate(roots):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            try:
                if not path.is_file():
                    continue
                if index > 0 and path.stat().st_mtime < since:
                    continue
                found[str(path)] = path.read_bytes()
            except OSError:
                continue
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", SHAPES, ids=[s.id for s in SHAPES])
@pytest.mark.parametrize("origin", ORIGINS)
async def test_only_the_sent_tool_name_survives_the_sensitive_rewrite(
    origin,
    shape,
    tmp_path,
    stores,  # noqa: F811 - the goal rig's real three-store fixture
    monkeypatch,
    caplog,
):
    from tldw_chatbook.Tools.file_operation_tools import _tool_sandbox_root

    normal_sentence = _tool_sentence(_normal_send_card(tmp_path / "n", shape))
    started = time.time() - 1
    logged: list[str] = []

    def sink(message) -> None:
        record = message.record
        logged.append(
            f"{record['message']} {record['extra']!r} {record['exception']!r}"
        )

    # The rendered form too, as the app's sinks render it (traceback with
    # backtrace, no locals): a leak that only a formatted traceback carried
    # would not show in the record fields above.
    rendered: list[str] = []
    caplog.set_level(logging.DEBUG)
    sink_id = logger.add(sink, level=0)
    rendered_id = logger.add(
        lambda message: rendered.append(str(message)),
        level=0,
        format="{time} | {level} | {name}:{function}:{line} - {message} | {extra}",
        backtrace=True,
        diagnose=False,
    )
    try:
        run = await _background_run(
            origin,
            shape,
            tmp_path / "bg",
            stores,  # noqa: F811 - the goal rig's real three-store fixture
            monkeypatch,
            blame=lambda _names: TOOL,
            leak=True,
        )
    finally:
        logger.remove(sink_id)
        logger.remove(rendered_id)

    # The card is the fixed copy around the one kept name, and nothing else.
    assert run.card == f"{_head(shape)} {normal_sentence}", run.card
    assert run.run_state_copy == _settled_copy(origin, run)
    log_text = "\n".join([*logged, *rendered, caplog.text])
    # The sinks did see the failure (a negative control for "nothing logged").
    assert "status=400" in log_text
    assert any("status=400" in line for line in rendered)
    durable = _durable_bytes(
        [tmp_path, Path(_tool_sandbox_root()).parent], since=started
    )
    assert any(path.endswith((".db", ".sqlite")) for path in durable), sorted(durable)
    for sentinel in SENTINELS:
        assert sentinel not in run.card
        assert all(sentinel not in row for row in run.rows), sentinel
        assert sentinel not in log_text, sentinel
        leaked = [path for path, data in durable.items() if sentinel.encode() in data]
        assert leaked == [], (sentinel, leaked)


# ---------------------------------------------------------------------------
# 3. A name the request did not send keeps nothing
# ---------------------------------------------------------------------------


UNSENT = [
    pytest.param(lambda _names: "mcp__elsewhere__lookup", id="unsent-name"),
    pytest.param(lambda _names: TOOL[:11], id="substring-of-a-sent-name"),
    pytest.param(lambda _names: f"{TOOL}_v2", id="superstring-of-a-sent-name"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("blame", UNSENT)
@pytest.mark.parametrize("shape", SHAPES, ids=[s.id for s in SHAPES])
@pytest.mark.parametrize("origin", ORIGINS)
async def test_a_refusal_naming_an_unsent_tool_keeps_nothing(
    origin,
    shape,
    blame,
    tmp_path,
    stores,  # noqa: F811 - the goal rig's real three-store fixture
    monkeypatch,
):
    blamed = blame([])
    assert blamed != TOOL

    run = await _background_run(
        origin, shape, tmp_path, stores, monkeypatch, blame=blame
    )

    advice = f" {REFUSED_STREAM_ADVICE}" if shape.streaming else ""
    assert run.card == f"{_head(shape)}{advice}", run.card
    assert blamed not in run.card
    assert "tool definition" not in run.card


# ---------------------------------------------------------------------------
# The rewrite itself: its message and chain stay as they were
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "non-stream"])
def test_the_rewritten_error_carries_only_the_sent_name(streaming):
    """Anthropic's refusal is raised by its handler, so ``chat_api_call``
    rewrites it to "<Type> from <endpoint>." and severs its chain; that
    rewrite is unchanged. The kept name rides beside it as a separate field,
    and no attribute of the raised error holds any of the provider's text.
    (OpenAI's 400 keeps its chain instead; the end-to-end cases above cover
    that path.)"""
    from tldw_chatbook.Provider_Contract import ChatBadRequestError
    from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

    tools = [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in ("calculator", TOOL)
    ]
    with _provider(SHAPES[0]) as server:
        server.leak = True
        with sensitive_llm_request(), pytest.raises(ChatBadRequestError) as caught:
            chat_api_call(
                "anthropic",
                messages_payload=[{"role": "user", "content": "hi"}],
                api_key="test-key-not-real-0042",
                model="claude-haiku-4-5",
                streaming=streaming,
                tools=tools,
                api_base_url=server.base_url,
            )
        assert server.sent_names == [["calculator", TOOL]]
    error = caught.value
    assert str(error) == "ChatBadRequestError from anthropic."
    assert error.__cause__ is None and error.__suppress_context__
    assert error.rejected_tool == TOOL
    for name, value in vars(error).items():
        for sentinel in SENTINELS:
            assert sentinel not in repr(value), (name, sentinel)


# ---------------------------------------------------------------------------
# rejected_sent_tool's own guards
# ---------------------------------------------------------------------------


def _tools(*names: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in names
    ]


def _http_400(body: str):
    import requests

    response = requests.Response()
    response.status_code = 400
    response._content = body.encode()
    return requests.exceptions.HTTPError(response=response)


def _raised_from(error, cause, *, context: bool = False):
    try:
        try:
            raise cause
        except type(cause):
            if context:
                raise error  # noqa: B904 - an implicit __context__ is the case
            raise error from cause
    except type(error) as raised:
        return raised


def test_a_kept_name_counts_only_when_this_request_sent_it():
    from tldw_chatbook.Chat.provider_error_reason import rejected_sent_tool
    from tldw_chatbook.Provider_Contract import ChatBadRequestError

    kept = ChatBadRequestError(provider="anthropic")
    kept.rejected_tool = TOOL
    assert rejected_sent_tool(kept, _tools("calculator", TOOL)) == TOOL
    assert rejected_sent_tool(kept, _tools("calculator")) is None
    kept.rejected_tool = "Invalid schema for function 'x': see https://e.test/?t=1"
    assert rejected_sent_tool(kept, _tools("calculator", TOOL)) is None


@pytest.mark.parametrize("context", [False, True], ids=["cause", "context"])
def test_the_body_is_read_from_this_failures_own_http_error(context):
    from tldw_chatbook.Chat.provider_error_reason import rejected_sent_tool
    from tldw_chatbook.Provider_Contract import ChatBadRequestError, ChatProviderError

    body = json.dumps({"error": {"message": f"Invalid schema for function '{TOOL}'."}})
    error = _raised_from(
        ChatBadRequestError(provider="openai"), _http_400(body), context=context
    )
    assert rejected_sent_tool(error, _tools("calculator", TOOL)) == TOOL
    # Only a bad request is read, and only with the tools it sent.
    assert rejected_sent_tool(error, None) is None
    other = _raised_from(ChatProviderError(provider="openai"), _http_400(body))
    assert rejected_sent_tool(other, _tools(TOOL)) is None
    # A suppressed chain, or one that leaves the API errors before reaching
    # a response, is never read (an earlier request's answer is not this one's).
    severed = _raised_from(ChatBadRequestError(provider="openai"), _http_400(body))
    severed.__cause__ = None
    severed.__suppress_context__ = True
    assert rejected_sent_tool(severed, _tools(TOOL)) is None
    borrowed = _raised_from(
        ChatBadRequestError(provider="openai"),
        _raised_from(RuntimeError("unrelated"), _http_400(body)),
    )
    assert rejected_sent_tool(borrowed, _tools(TOOL)) is None


# ---------------------------------------------------------------------------
# The rewrite keeps its chain severed even when matching fails
# ---------------------------------------------------------------------------


def _sensitive_anthropic_refusal(tools, *, body: bytes):
    """Run one sensitive Anthropic request that the loopback refuses with
    ``body``; return the error ``chat_api_call`` raised."""
    from tldw_chatbook.Provider_Contract import ChatBadRequestError
    from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

    with _provider(SHAPES[0]) as server:
        server.body = body
        with sensitive_llm_request(), pytest.raises(ChatBadRequestError) as caught:
            chat_api_call(
                "anthropic",
                messages_payload=[{"role": "user", "content": "hi"}],
                api_key="test-key-not-real-0042",
                model="claude-haiku-4-5",
                streaming=False,
                tools=tools,
                api_base_url=server.base_url,
            )
        assert server.sent_names, "the provider was never called"
    return caught.value


def _assert_severed(error) -> None:
    assert str(error) == "ChatBadRequestError from anthropic."
    assert error.__cause__ is None and error.__suppress_context__
    for name, value in vars(error).items():
        for sentinel in SENTINELS:
            assert sentinel not in repr(value), (name, sentinel)


#: A refusal that names TOOL by name and carries every sentinel.
_NAMING_BODY = json.dumps(
    {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": (
                f"Invalid schema for function '{TOOL}'. Your prompt was: "
                f"'{ECHO}'. Key {KEY}. See {URL}"
            ),
        },
        "request_id": REQUEST_ID,
    }
).encode()


def test_a_tool_with_an_unhashable_name_still_gets_the_severed_rewrite():
    """Review M1: an unhashable ``function.name`` made the sent-name set
    raise ``TypeError`` inside the rewrite, which then escaped with its chain
    back to the HTTP error holding the provider's body. Only string names
    count now, so the name the provider blamed is still found."""
    unhashable = {
        "type": "function",
        "function": {"name": ["not", "a", "string"], "parameters": {"type": "object"}},
    }
    error = _sensitive_anthropic_refusal([unhashable, *_tools(TOOL)], body=_NAMING_BODY)
    _assert_severed(error)
    assert error.rejected_tool == TOOL


def test_a_matcher_failure_still_gets_the_severed_rewrite(monkeypatch):
    """Review M1: whatever goes wrong while matching, the rewrite still
    raises "<Type> from <endpoint>." with its chain severed, keeping no name."""
    from tldw_chatbook.Chat import provider_error_reason

    def broken(*_args, **_kwargs):
        raise TypeError("matcher failed")

    monkeypatch.setattr(provider_error_reason, "rejected_sent_tool", broken)
    error = _sensitive_anthropic_refusal(_tools(TOOL), body=_NAMING_BODY)
    _assert_severed(error)
    assert error.rejected_tool is None


# ---------------------------------------------------------------------------
# A name the message carries wins over the kept marker
# ---------------------------------------------------------------------------


def test_a_name_in_the_message_wins_over_the_kept_name():
    """Review M5: when the provider's text is still in the message (a normal
    send), the name it gives is the one shown; the kept name only stands in
    when that text is gone."""
    from tldw_chatbook.Chat.console_provider_gateway import (
        _provider_error_copy_with_model_recovery,
    )

    head = "Provider error from OpenAI: bad request. Status: 400."
    copy = _provider_error_copy_with_model_recovery(
        head,
        model="gpt-4.1-mini",
        status_code=400,
        provider_message="Invalid schema for function 'calculator': bad.",
        tools=_tools("calculator", TOOL),
        rejected_tool=TOOL,
    )
    assert "tool definition for calculator before" in copy, copy
    assert TOOL not in copy, copy
    # And with the text gone, the kept name is the one shown.
    stand_in = _provider_error_copy_with_model_recovery(
        head,
        model="gpt-4.1-mini",
        status_code=400,
        provider_message="ChatBadRequestError from openai.",
        tools=_tools("calculator", TOOL),
        rejected_tool=TOOL,
    )
    assert f"tool definition for {TOOL} before" in stand_in, stand_in
