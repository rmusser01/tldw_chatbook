"""A sub-agent on another local model gets the saved Reasoning history setting.

Drives the real Console bridge and the real request preparation, and reads the
messages that would go to the server.
"""

import asyncio
import json
import re

import httpx
import pytest

from Tests.Agents.test_agent_service import fence
from Tests.Chat.test_console_agent_bridge import (
    _SPAWN_TEST_APP_CONFIG,
    SUBAGENT_PROMPT_PREFIX,
    _bridge_with_gateway,
    _join_fleet_threads,
    _native_calls,
    _run,
    _test_resolution,
)
from tldw_chatbook.Agents import agent_service
from tldw_chatbook.Agents.agent_models import (
    SEND_TO_AGENT_TOOL_NAME,
    SPAWN_TOOL_NAME,
    WAIT_AGENTS_TOOL_NAME,
    AgentDefinition,
)
from tldw_chatbook.Chat.console_prepared_request import (
    PreparedProviderRequest,
    thaw_json,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ProviderThinkingDelta,
)
from tldw_chatbook.Chat.local_reasoning import (
    ReasoningReplayPolicy,
    reasoning_override_key,
)
from tldw_chatbook.Provider_Contract import ChatModelUnavailableError

# The agent loop reads config, which keeps the collection-time profile only.
pytestmark = pytest.mark.bootstrap_profile

ENDPOINT = "http://127.0.0.1:8080"
PARENT, CHILD, SPARE = "parent-model", "child-model", "spare-model"


def _thought(text, model):
    return ProviderThinkingDelta(
        text=text,
        provider="llama_cpp",
        model=model,
        protocol="chat_completions",
        source_format="reasoning_content",
    )


def _key(model):
    return reasoning_override_key("llama_cpp", ENDPOINT, model)


class _Gateway:
    """Real request preparation, with one scripted queue of turns per agent."""

    def __init__(self, parent, child):
        self._real = ConsoleProviderGateway(config_provider=dict, environ={})
        self.prepare_chat_request = self._real.prepare_chat_request
        self._parent, self._child = list(parent), list(child)
        self.child_requests = []
        self.child_tools = []

    async def stream_chat(self, resolution, messages, tools=None, **kwargs):
        if isinstance(messages, PreparedProviderRequest):
            tools = messages.tools or None
            messages = [thaw_json(row) for row in messages.messages]
        is_child = str(messages[0].get("content", "")).startswith(
            SUBAGENT_PROMPT_PREFIX
        )
        if is_child:
            self.child_requests.append((resolution, messages))
            self.child_tools.append(tools)
        turn = (self._child if is_child else self._parent).pop(0)
        if isinstance(turn, Exception):
            raise turn
        for chunk in turn(messages) if callable(turn) else turn:
            yield chunk

    def child_thoughts(self):
        """Earlier thinking carried by each of the child's requests, in order."""
        return [
            [row["reasoning_content"] for row in rows if "reasoning_content" in row]
            for _resolution, rows in self.child_requests
        ]

    def close(self):
        asyncio.run(self._real.aclose())


def _resume(messages):
    """Message the finished child, which goes on with its one exchange.

    That is why Current exchange keeps the same thinking as All here.
    """
    handle = re.search(r"started ([0-9a-f]{32})", json.dumps(messages)).group(1)
    return [
        _native_calls(
            SEND_TO_AGENT_TOOL_NAME, {"id": handle, "message": "check again"}, "p3"
        )
    ]


def _run_parent(
    tmp_path, gateway, console, definition, thinking_policy="auto", **parent
):
    bridge, db, store, session, aid = _bridge_with_gateway(tmp_path, gateway)
    bridge._app_config = {
        "api_settings": {
            **_SPAWN_TEST_APP_CONFIG["api_settings"],
            parent.get("provider", "llama_cpp"): {"api_base_url": ENDPOINT},
        },
        "console": console,
    }
    db.create_agent_definition(definition)
    try:
        outcome = _run(
            bridge,
            store,
            session,
            aid,
            model=PARENT,
            thinking_policy=thinking_policy,
            resolution=_test_resolution(
                **{
                    "base_url": ENDPOINT,
                    "model": PARENT,
                    "local_structured_thinking": True,
                    "thinking_stream_disposition": "displayable",
                    "thinking_round_trip_version": 1,
                    # Never the child's answer: every case saves another mode or
                    # leaves the child without the parent's template facts.
                    "reasoning_replay": ReasoningReplayPolicy(
                        "all", "parent", template_family="parent", native_tools=True
                    ),
                    **parent,
                }
            ),
        )
        _join_fleet_threads()
        assert outcome.final_text == "parent done"
    finally:
        db.close()
        gateway.close()


@pytest.fixture
def counted(monkeypatch):
    """Collect the replay modes the token count used, by model."""
    modes = {}
    real = agent_service.count_model_messages

    def count(messages, model, *args, **kwargs):
        policy = kwargs.get("reasoning_replay")
        modes.setdefault(model, set()).add(policy and policy.mode)
        return real(messages, model, *args, **kwargs)

    monkeypatch.setattr(agent_service, "count_model_messages", count)
    return modes


@pytest.mark.parametrize(
    ("saved", "override", "conversation", "tool_call", "resumed"),
    [
        ("off", None, "auto", [], []),
        ("current", None, "auto", ["first"], ["first", "second"]),
        ("all", None, "auto", ["first"], ["first", "second"]),
        ("all", "off", "auto", [], []),
        ("off", "all", "auto", ["first"], ["first", "second"]),
        ("off", None, "include", ["first"], ["first", "second"]),
        ("all", None, "exclude", [], []),
    ],
)
def test_child_request_follows_saved_reasoning_history(
    tmp_path, counted, saved, override, conversation, tool_call, resumed
):
    gateway = _Gateway(
        parent=[
            [
                _thought("parent thought", PARENT),
                _native_calls(SPAWN_TOOL_NAME, {"task": "add", "agent": "worker"}),
            ],
            [_native_calls(WAIT_AGENTS_TOOL_NAME, {}, "p2")],
            _resume,
            [_native_calls(WAIT_AGENTS_TOOL_NAME, {}, "p4")],
            ["parent done"],
        ],
        child=[
            [
                _thought("first", CHILD),
                _native_calls("calculator", {"expression": "1+1"}, "k1"),
            ],
            [_thought("second", CHILD), "child done"],
            ["child checked"],
        ],
    )
    console = {
        "reasoning_history": saved,
        "reasoning_native_tool_overrides": {_key(CHILD): True},
        "reasoning_history_overrides": {_key(CHILD): override} if override else {},
    }

    _run_parent(
        tmp_path,
        gateway,
        console,
        AgentDefinition(name="worker", instructions="Add.", model=CHILD),
        conversation,
    )

    assert {resolution.model for resolution, _ in gateway.child_requests} == {CHILD}
    assert gateway.child_thoughts() == [[], tool_call, resumed]
    chosen = {"include": "all", "exclude": "off"}.get(conversation, override or saved)
    assert {r.reasoning_replay.mode for r, _ in gateway.child_requests} == {chosen}
    assert counted[CHILD] == {chosen}


@pytest.mark.parametrize(
    ("console", "conversation", "mode", "replayed"),
    [
        ({"reasoning_history": "off"}, "auto", "off", []),
        ({"reasoning_history": "all"}, "auto", "all", ["spare"]),
        ({"reasoning_history": "off"}, "include", "all", ["spare"]),
        ({"reasoning_history": "all"}, "exclude", "off", []),
        (
            {
                "reasoning_history": "all",
                "reasoning_history_overrides": {_key(SPARE): "off"},
            },
            "auto",
            "off",
            [],
        ),
    ],
)
def test_child_fallback_model_follows_saved_reasoning_history(
    tmp_path, counted, console, conversation, mode, replayed
):
    gateway = _Gateway(
        parent=[
            [_native_calls(SPAWN_TOOL_NAME, {"task": "add", "agent": "worker"})],
            [_native_calls(WAIT_AGENTS_TOOL_NAME, {}, "p2")],
            ["parent done"],
        ],
        child=[
            ChatModelUnavailableError(provider="llama_cpp"),
            [_thought("spare", SPARE), fence("calculator", {"expression": "1+1"})],
            ["child done"],
        ],
    )

    _run_parent(
        tmp_path,
        gateway,
        {
            **console,
            # The switch projects history for text tool calls on local models.
            "reasoning_native_tool_overrides": {_key(SPARE): True},
        },
        AgentDefinition(
            name="worker",
            instructions="Add.",
            provider="llama_cpp",
            model=CHILD,
            fallback_models=(("llama_cpp", SPARE),),
        ),
        conversation,
    )

    assert [r.model for r, _ in gateway.child_requests] == [CHILD, SPARE, SPARE]
    assert gateway.child_thoughts() == [[], [], replayed]
    assert gateway.child_tools[1:] == [None, None]
    assert {r.reasoning_replay.mode for r, _ in gateway.child_requests[1:]} == {mode}
    assert counted[SPARE] == {mode}


# What a local parent gets with no reviewed template, effort or model hint.
DEFAULT_CAPTURE = {
    "thinking_stream_disposition": "ignored",
    "thinking_round_trip_version": None,
}


class _ServerGateway(ConsoleProviderGateway):
    """The real gateway in front of a scripted local server."""

    def __init__(self, turns):
        self.turns = turns
        self.sent = []
        self.records = {}
        super().__init__(
            config_provider=dict,
            environ={},
            chat_api_call_fn=lambda **kwargs: iter(
                self._answer(kwargs["model"], kwargs["messages_payload"])
            ),
        )

    def stream_chat(self, resolution, *args, **kwargs):
        self.records[resolution.model] = resolution.local_structured_thinking
        return super().stream_chat(resolution, *args, **kwargs)

    def _new_owned_http_client(self):
        def respond(request):
            if request.method == "GET":
                return httpx.Response(404)
            body = json.loads(request.content)
            lines = self._answer(body["model"], body["messages"])
            return httpx.Response(200, text="\n\n".join(lines) + "\n\n")

        return httpx.AsyncClient(transport=httpx.MockTransport(respond))

    def _answer(self, model, messages):
        self.sent.append((model, messages))
        deltas = self.turns[model].pop(0)
        return [
            *("data: " + json.dumps({"choices": [{"delta": d}]}) for d in deltas),
            "data: [DONE]",
        ]

    def close(self):
        asyncio.run(self.aclose())


def _tool_delta(name, args, call_id):
    call = _native_calls(name, args, call_id).tool_calls[0]
    return {"tool_calls": [{"index": 0, **call}]}


@pytest.mark.parametrize(
    ("provider", "field"),
    [
        ("llama_cpp", "reasoning_content"),
        ("local_vllm", "reasoning_content"),
        ("local_ollama", "reasoning"),
    ],
)
@pytest.mark.parametrize(
    ("saved", "child", "replayed"),
    [
        ("auto", CHILD, ["child thought"]),
        ("all", CHILD, ["child thought"]),
        ("current", CHILD, ["child thought"]),
        ("off", CHILD, []),
        # The gateway never records a local Kimi model's separate field.
        ("all", "kimi-child", []),
    ],
)
def test_child_thinking_is_recorded_under_a_default_parent(
    tmp_path, provider, field, saved, child, replayed
):
    gateway = _ServerGateway(
        {
            PARENT: [
                [
                    {field: "parent thought"},
                    _tool_delta(SPAWN_TOOL_NAME, {"task": "add", "agent": "w"}, "p1"),
                ],
                [_tool_delta(WAIT_AGENTS_TOOL_NAME, {}, "p2")],
                [{"content": "parent done"}],
            ],
            child: [
                [
                    {field: "child thought"},
                    _tool_delta("calculator", {"expression": "1+1"}, "k1"),
                ],
                [{"content": "child done"}],
            ],
        }
    )
    key = reasoning_override_key(provider, ENDPOINT, child)

    _run_parent(
        tmp_path,
        gateway,
        {
            "reasoning_history": saved,
            "reasoning_native_tool_overrides": {key: True},
        },
        AgentDefinition(name="w", instructions="Add.", model=child),
        provider=provider,
        execution_key=provider,
        readiness_key=provider,
        **DEFAULT_CAPTURE,
    )

    assert gateway.records == {PARENT: True, child: child == CHILD}
    thoughts = {PARENT: [], child: []}
    for model, rows in gateway.sent:
        thoughts[model].append([row[field] for row in rows if field in row])
    assert thoughts[child] == [[], replayed]
    assert thoughts[PARENT] == [[], ["parent thought"], ["parent thought"]]


def test_child_fallback_thinking_is_recorded_under_a_default_parent(tmp_path):
    gateway = _Gateway(
        parent=[
            [_native_calls(SPAWN_TOOL_NAME, {"task": "add", "agent": "worker"})],
            [_native_calls(WAIT_AGENTS_TOOL_NAME, {}, "p2")],
            ["parent done"],
        ],
        child=[
            ChatModelUnavailableError(provider="llama_cpp"),
            [_thought("spare", SPARE), fence("calculator", {"expression": "2+2"})],
            ["child done"],
        ],
    )

    _run_parent(
        tmp_path,
        gateway,
        {"reasoning_history": "all"},
        AgentDefinition(
            name="worker",
            instructions="Add.",
            provider="llama_cpp",
            model=CHILD,
            fallback_models=(("llama_cpp", SPARE),),
        ),
        **DEFAULT_CAPTURE,
    )

    assert [r.model for r, _ in gateway.child_requests] == [CHILD, SPARE, SPARE]
    assert gateway.child_thoughts() == [[], [], ["spare"]]
