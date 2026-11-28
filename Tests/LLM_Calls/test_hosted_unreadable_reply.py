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
    exc = cls(provider="openrouter", message="OpenRouter's reply could not be read.")

    copy_line = safe_provider_error_copy("openrouter", exc)

    assert copy_line == "Provider error from OpenRouter: the app could not read the reply."
    assert describe_stream_failure(exc) == (
        f"{_STATUS_LESS_COPY} (OpenRouter's reply could not be read)"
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


# --- Review round r1 ----------------------------------------------------------
#
# F1: a body that ends before the stream's terminal record was cut off, by the
# server or a proxy closing the connection early. That is not a reply the
# parser refused, so it keeps dev's retried 502 like a failed read does. Only
# what arrived and was refused is unreadable: an event the parser rejects, bytes
# the SSE decoder rejects, or a [DONE] before the finish metadata.


def _shared_class_or_none() -> tuple[type, ...]:
    """The shared class where it exists, so a dev-parity check also runs on dev."""
    cls = getattr(Provider_Contract, "ChatUnreadableReplyError", None)
    return (cls,) if cls is not None else ()


def _chunked_response(chunks: list[bytes], failure: Exception | None = None) -> Mock:
    """A 200 stream that sends ``chunks`` and then ends cleanly, or raises."""

    def body():
        yield from chunks
        if failure is not None:
            raise failure

    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.iter_content = Mock(return_value=body())
    response.close = Mock()
    return response


def _first_record(provider: str) -> bytes:
    return b"data: " + json.dumps(_accepted_events(provider)[0]).encode() + b"\n\n"


#: Streams a server or proxy closed cleanly before the terminal record.
_CUT_OFF_SHAPES = {
    "after-content": lambda provider: [_first_record(provider)],
    "mid-record": lambda provider: [_first_record(provider), b'data: {"choi'],
    "empty-body": lambda provider: [],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", sorted(_CUT_OFF_SHAPES))
@pytest.mark.parametrize("provider", _WRAPPERS)
async def test_a_stream_closed_before_its_end_is_still_a_transient_failure(
    provider: str, shape: str
) -> None:
    """Review r1 F1: a cut-off reply is not an unreadable one; dev retried it."""
    gateway = ConsoleProviderGateway(environ={}, chat_api_call_fn=chat_api_call)
    response = _chunked_response(_CUT_OFF_SHAPES[shape](provider))
    with (
        patch("requests.Session.post", return_value=response) as post,
        pytest.raises(ChatProviderError) as caught,
    ):
        async for _item in gateway.stream_chat(
            _resolution(provider, streaming=True),
            [{"role": "user", "content": "Say OK"}],
        ):
            pass

    assert post.call_count == 1
    assert not isinstance(caught.value, _shared_class_or_none())
    assert caught.value.status_code == 502
    assert is_transient_model_error(caught.value)


@pytest.mark.parametrize(
    "tail",
    [b"data: [DONE]\n\n", b"data: \xff\xfe\n\n"],
    ids=["done-before-finish", "bytes-the-decoder-refuses"],
)
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_stream_refused_after_its_first_event_is_an_unreadable_reply(
    provider: str, tail: bytes
) -> None:
    """Review r1 F1/F6: the boundary of the cut-off rule. A [DONE] the server
    sent before any finish reason, and bytes the SSE decoder refuses, arrived
    whole and were refused, so they stay unreadable (never a retried 502)."""
    response = _chunked_response([_first_record(provider), tail])
    with (
        patch("requests.Session.post", return_value=response) as post,
        pytest.raises(ChatProviderError) as caught,
    ):
        _send(provider, streaming=True)

    _assert_unreadable_reply(caught.value, provider)
    assert post.call_count == 1


def _records_then(records: list, failure: Exception | None):
    yield from records
    if failure is not None:
        raise failure


def _content_record():
    from tldw_chatbook.LLM_Calls.hosted_chat_streaming import SSERecord

    return SSERecord(event=None, data=json.dumps(_plain_events("m")[0]))


def _stream_failures():
    from tldw_chatbook.LLM_Calls import hosted_chat_streaming as sse

    done = sse.SSERecord(event=None, data="[DONE]")
    not_json = sse.SSERecord(event=None, data='{"choices": [')
    return [
        pytest.param([], sse.HostedSSETransportError("read failed"), False, id="read-failed"),
        pytest.param([], OSError("connection reset"), False, id="socket-error"),
        pytest.param(None, None, False, id="clean-close-after-content"),
        pytest.param(None, sse.HostedSSEIncompleteError("cut"), False, id="clean-close-mid-record"),
        pytest.param([], None, False, id="empty-body"),
        pytest.param(None, sse.HostedSSEReadError("refused"), True, id="decoder-refused"),
        pytest.param([not_json], None, True, id="record-not-json"),
        pytest.param([done], None, True, id="done-before-finish"),
    ]


@pytest.mark.parametrize(("extra", "failure", "unreadable"), _stream_failures())
def test_only_a_refused_stream_is_unreadable_never_a_cut_off_one(
    extra: list | None, failure: Exception | None, unreadable: bool
) -> None:
    """Review r1 F6 / g03-tev-2: the verdict the wrappers read, per failure.

    ``None`` for ``extra`` means one content record arrived first."""
    from tldw_chatbook.LLM_Calls.groq import _FINISH_POLICY
    from tldw_chatbook.LLM_Calls.hosted_chat import (
        HostedChatProtocolError,
        HostedChatStream,
        is_unreadable_stream_failure,
    )

    records = [_content_record()] if extra is None else [_content_record(), *extra]
    if extra == []:
        records = []
    stream = HostedChatStream(_records_then(records, failure), finish_policy=_FINISH_POLICY)

    with pytest.raises(HostedChatProtocolError) as raised:
        list(stream)

    assert is_unreadable_stream_failure(raised.value) is unreadable


# F3: a 200 body that is not a JSON object is a successful reply the app cannot
# read, whichever check refuses it. A body whose read fails stays the
# transport's retried 502.


def _refused_body_response(kind: str) -> Mock:
    response = _json_response({})
    if kind == "not-json":
        response.json.side_effect = ValueError("Expecting value")
    else:
        response.json.return_value = ["not", "an", "object"]
    return response


@pytest.mark.parametrize("kind", ["not-json", "not-an-object"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_successful_body_that_is_not_a_json_object_is_an_unreadable_reply(
    provider: str, kind: str
) -> None:
    with (
        patch("requests.Session.post", return_value=_refused_body_response(kind)) as post,
        pytest.raises(ChatProviderError) as caught,
    ):
        _send(provider, streaming=False)

    _assert_unreadable_reply(caught.value, provider)
    assert post.call_count == 1


@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_successful_body_whose_read_fails_is_still_a_transient_failure(
    provider: str,
) -> None:
    from unittest.mock import PropertyMock

    response = _json_response({})
    type(response).content = PropertyMock(
        side_effect=requests.exceptions.ChunkedEncodingError("connection reset")
    )
    response.json.side_effect = requests.exceptions.ChunkedEncodingError("connection reset")
    with (
        patch("requests.Session.post", return_value=response),
        pytest.raises(ChatProviderError) as caught,
    ):
        _send(provider, streaming=False)

    assert not isinstance(caught.value, _shared_class_or_none())
    assert caught.value.status_code == 502
    assert is_transient_model_error(caught.value)


# F4: the class is terminal for retry, but switching provider is the one
# recovery that can help, and dev's 502 reached the fallback chain.


@pytest.mark.parametrize("pre_tool_only", [True, False], ids=["preset", "provider-chain"])
def test_an_unreadable_reply_switches_to_a_configured_fallback_once(
    pre_tool_only: bool,
) -> None:
    from tldw_chatbook.Agents.agent_models import ModelTurn
    from tldw_chatbook.Agents.fallback_chain import FallbackCandidate, FallbackRuntime

    cls = _unreadable_reply_class()
    primary_calls: list[int] = []
    built: list[str] = []
    slept: list[float] = []

    def primary(*_args):
        primary_calls.append(1)
        raise cls(provider="openrouter")

    def build(selected):
        built.append(getattr(selected, "provider", selected))
        return lambda *_args: ModelTurn(text="rescued")

    runtime = FallbackRuntime(
        (FallbackCandidate("groq", True, True, model="llama-3.1-8b-instant", index=1),),
        build,
        pre_tool_only=pre_tool_only,
    )
    deps = LoopDeps(
        call_model=primary,
        invoke_tool=lambda *_args: pytest.fail("no tool call was proposed"),
        spawn=lambda _task: ToolResult(ok=False),
        find_tools=lambda _query: [],
        load_schemas=lambda *_args: None,
        should_cancel=lambda: False,
        clock=lambda: 0.0,
        fallback=runtime,
        sleep=slept.append,
    )
    outcome = run_agent_loop(
        AgentConfig(provider="openrouter", model="openai/gpt-4o-mini", system_prompt="Hi"),
        [{"role": "user", "content": "Say OK"}],
        [],
        deps,
    )

    assert outcome.final_text == "rescued"
    assert primary_calls == [1], "the unreadable reply was asked for again"
    assert built == ["groq"]
    assert not slept


def test_the_terminal_row_holds_even_if_a_status_is_attached() -> None:
    """g03-tev-4: the ``_TERMINAL_TYPES`` row is load-bearing, not only the
    missing status."""
    exc = _unreadable_reply_class()(provider="groq")
    exc.status_code = 502

    assert not is_transient_model_error(exc)


# F5: the kept diagnostic must not blame the provider for a reply the app
# could not read.


@pytest.mark.parametrize(
    ("provider", "label"),
    [
        ("openrouter", "OpenRouter"),
        ("groq", "Groq"),
        ("mistral", "Mistral"),
        ("moonshot", "Moonshot"),
        ("zai", "Z.ai"),
    ],
)
def test_the_diagnostic_names_the_reply_not_a_malformed_provider(
    provider: str, label: str
) -> None:
    from tldw_chatbook.LLM_Calls.hosted_chat import unreadable_reply_error

    exc = unreadable_reply_error(provider, label)

    assert describe_stream_failure(exc) == (
        f"{_STATUS_LESS_COPY} ({label}'s reply could not be read)"
    )
    assert "malformed" not in str(exc)
