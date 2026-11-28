"""TASK-34100.5.2 AC#2: a reply the app cannot read is not a retried 502.

OpenRouter answered HTTP 200 and the hosted parser refused the body (fields
its allowlist did not know). ``openrouter.py`` raised
``ChatProviderError(..., status_code=502)``, so ``Agents/model_retry`` retried
it three times as a transient provider failure and Console said "provider
unavailable", blaming OpenRouter for a reply chatbook could not read. Groq,
Mistral, Moonshot and Z.ai had the same raise. A streamed reply left the
wrapper as a raw ``HostedChatProtocolError`` and the Console gateway's queue
consumer made it a 502 too (lessons-console-wiring: "a provider failure leaves
Console by two exits; classify it at both").

Each wrapper now raises one shared ``ChatUnreadableReplyError``: no HTTP
status, terminal for the retry classifier, worded with the status-less copy.
A stream whose bytes stop arriving is a transport failure, not an unreadable
reply, and stays retried.

The OpenRouter bodies are the recorded real replies in
``Tests/fixtures/openrouter_live_replies.json``; the others are the minimal
OpenAI-shaped bodies each wrapper accepts. Every unreadable body is an
accepted body plus one top-level key no allowance knows -- the incident's own
shape -- and every case runs its accepted control first, so a refusal is the
mutation's, never the harness's.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import requests

from tldw_chatbook import Provider_Contract
from tldw_chatbook.Agents.agent_models import AgentConfig, ToolResult
from tldw_chatbook.Agents.agent_runtime import LoopDeps, run_agent_loop
from tldw_chatbook.Agents.model_retry import is_transient_model_error
from tldw_chatbook.Chat.Chat_Functions import chat_api_call
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    safe_provider_error_copy,
)
from tldw_chatbook.Chat.provider_error_reason import provider_error_category
from tldw_chatbook.Chat.provider_failures import describe_stream_failure
from tldw_chatbook.Provider_Contract import ChatProviderError
from tldw_chatbook.Utils.sensitive_llm_logging import sensitive_llm_request

# These fake the transport, not the config getters, so they keep the bootstrap
# profile as test_openrouter_response_extras.py does.
pytestmark = pytest.mark.bootstrap_profile

_STATUS_LESS_COPY = "the app could not build the request or read the reply"
_CATEGORY = "the app could not read the reply"
_UNKNOWN_KEY = "x_field_no_allowance_knows"

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parents[1] / "fixtures" / "openrouter_live_replies.json"
    ).read_text(encoding="utf-8")
)

#: provider -> (model, base_url used by the Console resolution).
_PROVIDERS = {
    "openrouter": ("openai/gpt-4o-mini", "https://openrouter.ai/api/v1"),
    "groq": ("llama-3.1-8b-instant", "https://api.groq.com/openai/v1"),
    "mistral": ("mistral-small-latest", "https://api.mistral.ai/v1"),
    "moonshot": ("moonshot-v1-32k", "https://api.moonshot.ai/v1"),
    "zai": ("glm-4.6", "https://api.z.ai/api/paas/v4"),
}
_WRAPPERS = sorted(_PROVIDERS)


def _plain_body(model: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "OK"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


def _plain_events(model: str) -> list[dict]:
    head = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model}
    return [
        {
            **head,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}
            ],
        },
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {
            **head,
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    ]


def _accepted_body(provider: str) -> dict:
    if provider == "openrouter":
        return copy.deepcopy(_RECORDED["body_tool_gpt_4o_mini"])
    return _plain_body(_PROVIDERS[provider][0])


def _accepted_events(provider: str) -> list[dict]:
    if provider == "openrouter":
        return copy.deepcopy(_RECORDED["stream_plain_gpt_4o_mini"])
    return _plain_events(_PROVIDERS[provider][0])


def _unreadable(value: dict) -> dict:
    return {**value, _UNKNOWN_KEY: {"shape": "new"}}


def _json_response(payload: dict) -> Mock:
    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.json.return_value = payload
    response.close = Mock()
    return response


def _sse_response(events: list[dict]) -> Mock:
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.iter_content = Mock(return_value=iter([body, b"data: [DONE]\n\n"]))
    response.close = Mock()
    return response


def _reply(provider: str, *, streaming: bool, unreadable: bool) -> Mock:
    if streaming:
        events = _accepted_events(provider)
        if unreadable:
            events[0] = _unreadable(events[0])
        return _sse_response(events)
    body = _accepted_body(provider)
    return _json_response(_unreadable(body) if unreadable else body)


def _send(provider: str, *, streaming: bool):
    result = chat_api_call(
        provider,
        messages_payload=[{"role": "user", "content": "Say OK"}],
        api_key="fixture-key",
        model=_PROVIDERS[provider][0],
        streaming=streaming,
    )
    return list(result) if streaming else result


def _unreadable_reply_class() -> type:
    cls = getattr(Provider_Contract, "ChatUnreadableReplyError", None)
    assert cls is not None, "Provider_Contract has no shared unreadable-reply error"
    return cls


def _assert_unreadable_reply(exc: BaseException, provider: str) -> None:
    """The four things AC#2 asks of one failure, in the order they read."""
    assert isinstance(exc, ChatProviderError)
    assert exc.provider == provider
    assert exc.status_code is None, f"an unreadable reply carried HTTP {exc.status_code}"
    assert not is_transient_model_error(exc), "an unreadable reply is retried"
    assert describe_stream_failure(exc).startswith(_STATUS_LESS_COPY)
    assert provider_error_category(exc) == _CATEGORY
    assert isinstance(exc, _unreadable_reply_class())


@pytest.mark.parametrize("streaming", [False, True], ids=["body", "stream"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_each_wrapper_reports_an_unreadable_reply_without_a_status(
    provider: str, streaming: bool
) -> None:
    with patch("requests.Session.post") as post:
        post.return_value = _reply(provider, streaming=streaming, unreadable=False)
        _send(provider, streaming=streaming)  # control: the accepted reply reads
        post.reset_mock()
        post.return_value = _reply(provider, streaming=streaming, unreadable=True)
        with pytest.raises(ChatProviderError) as caught:
            _send(provider, streaming=streaming)

    _assert_unreadable_reply(caught.value, provider)
    assert post.call_count == 1  # the engine did not resend it either
    assert _UNKNOWN_KEY not in str(caught.value)
    post.return_value.close.assert_called_once()


@pytest.mark.parametrize("streaming", [False, True], ids=["body", "stream"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_the_agent_loop_does_not_retry_an_unreadable_reply(
    provider: str, streaming: bool
) -> None:
    slept: list[float] = []

    def call_model(messages, _schemas):
        return _send_messages(provider, messages, streaming=streaming)

    deps = LoopDeps(
        call_model=call_model,
        invoke_tool=lambda *_args: pytest.fail("no tool call was proposed"),
        spawn=lambda _task: ToolResult(ok=False),
        find_tools=lambda _query: [],
        load_schemas=lambda *_args: None,
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        sleep=slept.append,
    )
    with (
        patch(
            "requests.Session.post",
            return_value=_reply(provider, streaming=streaming, unreadable=True),
        ) as post,
        pytest.raises(ChatProviderError) as caught,
    ):
        run_agent_loop(
            AgentConfig(provider=provider, model=_PROVIDERS[provider][0], system_prompt="Hi"),
            [{"role": "user", "content": "Say OK"}],
            [],
            deps,
        )

    assert post.call_count == 1, "the run sent the request again"
    assert not slept
    _assert_unreadable_reply(caught.value, provider)


def _send_messages(provider: str, messages, *, streaming: bool):
    result = chat_api_call(
        provider,
        messages_payload=messages,
        api_key="fixture-key",
        model=_PROVIDERS[provider][0],
        streaming=streaming,
    )
    return list(result) if streaming else result


@pytest.mark.parametrize("provider", ["openrouter", "zai"])
def test_the_sensitive_policy_keeps_the_unreadable_reply_class(provider: str) -> None:
    """chat_api_call rebuilds a handler's error under the sensitive policy."""
    with (
        patch(
            "requests.Session.post",
            return_value=_reply(provider, streaming=False, unreadable=True),
        ),
        sensitive_llm_request(),
        pytest.raises(ChatProviderError) as caught,
    ):
        _send(provider, streaming=False)

    _assert_unreadable_reply(caught.value, provider)


def _resolution(provider: str, *, streaming: bool) -> ConsoleProviderResolution:
    model, base_url = _PROVIDERS[provider]
    return ConsoleProviderResolution(
        provider=provider,
        execution_key=provider,
        base_url=base_url,
        model=model,
        api_key="fixture-key",
        ready=True,
        streaming=streaming,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["body", "stream"])
@pytest.mark.parametrize("provider", _WRAPPERS)
async def test_console_reports_the_unreadable_reply_at_both_exits(
    provider: str, streaming: bool
) -> None:
    gateway = ConsoleProviderGateway(environ={}, chat_api_call_fn=chat_api_call)
    response = _reply(provider, streaming=streaming, unreadable=True)
    with (
        patch("requests.Session.post", return_value=response) as post,
        pytest.raises(ChatProviderError) as caught,
    ):
        async for _ in gateway.stream_chat(
            _resolution(provider, streaming=streaming),
            [{"role": "user", "content": "Say OK"}],
        ):
            pytest.fail("an unreadable reply cannot emit content")

    assert post.call_count == 1
    _assert_unreadable_reply(caught.value, provider)
    shown = caught.value.console_copy
    assert _CATEGORY in shown
    assert "provider unavailable" not in shown
    assert "Status:" not in shown
    assert _UNKNOWN_KEY not in shown


def test_console_copy_names_the_unreadable_reply_not_an_outage() -> None:
    cls = _unreadable_reply_class()
    exc = cls(provider="openrouter", message="OpenRouter returned a malformed successful response.")

    copy_line = safe_provider_error_copy("openrouter", exc)

    assert copy_line == "Provider error from OpenRouter: the app could not read the reply."
    assert describe_stream_failure(exc) == (
        f"{_STATUS_LESS_COPY} (OpenRouter returned a malformed successful response)"
    )


def test_the_shared_error_cannot_carry_a_status() -> None:
    cls = _unreadable_reply_class()

    assert cls(provider="groq").status_code is None
    with pytest.raises(TypeError):
        cls(provider="groq", status_code=502)


def test_the_projection_across_the_console_worker_keeps_the_class() -> None:
    cls = _unreadable_reply_class()
    original = cls(provider="mistral", message="PRIVATE diagnostic")

    projected = Provider_Contract.project_provider_error(original, "mistral")

    assert type(projected) is cls
    assert projected is not original
    assert projected.status_code is None
    assert "PRIVATE" not in str(projected)


def _read_failure_stream(provider: str) -> Mock:
    """A 200 stream whose bytes stop arriving after the first event."""
    first = b"data: " + json.dumps(_accepted_events(provider)[0]).encode() + b"\n\n"

    def chunks():
        yield first
        raise requests.exceptions.ChunkedEncodingError("connection reset")

    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.iter_content = Mock(return_value=chunks())
    response.close = Mock()
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", _WRAPPERS)
async def test_a_stream_whose_bytes_stop_arriving_is_still_a_transient_failure(
    provider: str,
) -> None:
    """Not an unreadable reply: the transport failed mid-stream, so the
    Console's existing provider-failure path (a retried 502) is unchanged."""
    gateway = ConsoleProviderGateway(environ={}, chat_api_call_fn=chat_api_call)
    seen: list[object] = []
    with (
        patch("requests.Session.post", return_value=_read_failure_stream(provider)),
        pytest.raises(ChatProviderError) as caught,
    ):
        async for item in gateway.stream_chat(
            _resolution(provider, streaming=True),
            [{"role": "user", "content": "Say OK"}],
        ):
            seen.append(item)

    assert not isinstance(caught.value, _unreadable_reply_class())
    assert caught.value.status_code == 502
    assert is_transient_model_error(caught.value)
