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
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

_CATEGORY = "the app could not read the reply"
#: describe_stream_failure's summary; the same words as the category (code
#: review, 2026-11-28: it borrowed the configuration error's "could not build
#: the request or read the reply").
_UNREADABLE_COPY = "the app could not read the reply"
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
    assert describe_stream_failure(exc).startswith(_UNREADABLE_COPY)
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
    # Re-review (2026-11-29): the message only restated the summary.
    assert describe_stream_failure(exc) == _UNREADABLE_COPY
    assert describe_stream_failure(exc).startswith(provider_error_category(exc))


def test_a_status_less_configuration_error_keeps_its_own_copy() -> None:
    """Code review 2026-11-28: the unreadable reply has its own summary now;
    the configuration error it used to share one with keeps dev's."""
    exc = Provider_Contract.ChatConfigurationError(
        provider="openrouter", message="No key.", status_code=None
    )

    assert describe_stream_failure(exc).startswith(
        "the app could not build the request or read the reply"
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

    assert not isinstance(caught.value, _shared_class_or_none())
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


# F3 (r1) and g03-vr2-F1 (r2): a 200 body that arrived whole but is not a JSON
# object is a successful reply the app cannot read, whichever check refuses
# it. A body that was cut off stays the transport's retried 502, as on dev:
# one whose read fails, an empty one, and one cut short by a clean close when
# the response has no Content-Length and is not chunked -- requests reads that
# body as if it were whole, so only the JSON shows it stopped early.
#
# These run against a real HTTP server on 127.0.0.1 (an OS-chosen free port),
# so the framing is the socket's: a Mock's .content and headers cannot show it.


class _BodyServer(ThreadingHTTPServer):
    """Answers each POST with the next (body, framing[, headers]), then closes."""

    def __init__(self, replies: list[tuple]) -> None:
        super().__init__(("127.0.0.1", 0), _BodyHandler)
        self.replies = list(replies)
        self.requests = 0


class _BodyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _BodyServer

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.requests += 1
        raw, framing, *extra = self.server.replies.pop(0)
        headers = {"Content-Type": "application/json", **(extra[0] if extra else {})}
        self.send_response(200)
        for name, value in headers.items():
            self.send_header(name, value)
        if framing == "length":
            self.send_header("Content-Length", str(len(raw)))
        elif framing == "short-length":  # declares more than it sends
            self.send_header("Content-Length", str(len(raw) + 64))
        elif framing.startswith("chunked"):
            self.send_header("Transfer-Encoding", "chunked")
        # "close": no framing header at all; the close ends the body.
        self.end_headers()
        if framing == "chunked":
            raw = b"%x\r\n%s\r\n0\r\n\r\n" % (len(raw), raw)
        elif framing == "chunked-cut":  # a chunk that never finishes
            raw = b"%x\r\n%s" % (len(raw) + 64, raw)
        self.wfile.write(raw)
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, _format: str, *args: object) -> None:
        del args


@contextmanager
def _body_server(*replies: tuple):
    server = _BodyServer(list(replies))
    # A short poll, so shutdown does not add half a second to every test.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _send_to(provider: str, base_url: str):
    return chat_api_call(
        provider,
        messages_payload=[{"role": "user", "content": "Say OK"}],
        api_key="fixture-key",
        model=_PROVIDERS[provider][0],
        streaming=False,
        api_base_url=base_url,
    )


def _whole(provider: str) -> bytes:
    return json.dumps(_accepted_body(provider)).encode()


def _cut(provider: str, shape: str) -> bytes:
    raw = _whole(provider)
    if shape == "empty":
        return b""
    if shape == "mid-string":  # inside the model id, the usual place to stop
        return raw[: raw.index(_PROVIDERS[provider][0].encode()) + 3]
    return raw[: len(raw) // 2]


def _assert_cut_off(exc: BaseException) -> None:
    """Dev's verdict for a cut-off body: a transport 502 that is retried."""
    assert isinstance(exc, ChatProviderError)
    assert not isinstance(exc, _shared_class_or_none()), "a cut-off body was called unreadable"
    assert exc.status_code == 502
    assert is_transient_model_error(exc)


@pytest.mark.loopback_network
@pytest.mark.parametrize("shape", ["half", "mid-string", "empty"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_close_delimited_body_cut_short_is_still_a_transient_failure(
    provider: str, shape: str
) -> None:
    """g03-vr2-F1: requests reads the cut body without raising; only its JSON
    shows that it stopped early. Dev retried it, and so does this branch."""
    with _body_server((_cut(provider, shape), "close")) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_cut_off(caught.value)
    assert server.requests == 1


@pytest.mark.loopback_network
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_the_agent_loop_sends_a_cut_short_body_again_and_reads_the_resend(
    provider: str,
) -> None:
    from tldw_chatbook.Agents.agent_models import ModelTurn

    slept: list[float] = []
    plain = json.dumps(_plain_body(_PROVIDERS[provider][0])).encode()
    with _body_server((plain[:40], "close"), (plain, "close")) as (server, base_url):

        def call_model(messages, _schemas):
            reply = chat_api_call(
                provider,
                messages_payload=messages,
                api_key="fixture-key",
                model=_PROVIDERS[provider][0],
                streaming=False,
                api_base_url=base_url,
            )
            return ModelTurn(text=reply["choices"][0]["message"]["content"])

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
        outcome = run_agent_loop(
            AgentConfig(provider=provider, model=_PROVIDERS[provider][0], system_prompt="Hi"),
            [{"role": "user", "content": "Say OK"}],
            [],
            deps,
        )

    assert outcome.final_text == "OK"
    assert server.requests == 2, "the cut-off body was not sent again"
    assert slept, "the resend did not back off first"  # sliced, so not one call


def _arrived_whole(provider: str, kind: str) -> tuple[bytes, str]:
    if kind == "not-json":  # a whole page, delimited by the close
        return b"<html><body>Upstream says hello</body></html>", "close"
    if kind == "not-an-object":
        return b'["not", "an", "object"]', "close"
    # The server framed this short JSON itself, so it is all it sent.
    return _cut(provider, "half"), "length" if kind == "cut-by-length" else "chunked"


@pytest.mark.loopback_network
@pytest.mark.parametrize("kind", ["not-json", "not-an-object", "cut-by-length", "cut-by-chunks"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_successful_body_that_arrived_whole_but_is_not_a_json_object_is_unreadable(
    provider: str, kind: str
) -> None:
    with _body_server(_arrived_whole(provider, kind)) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_unreadable_reply(caught.value, provider)
    assert server.requests == 1


@pytest.mark.loopback_network
@pytest.mark.parametrize("framing", ["short-length", "chunked-cut"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_successful_body_whose_read_fails_is_still_a_transient_failure(
    provider: str, framing: str
) -> None:
    """A framed body that stops early fails its read in requests itself."""
    with _body_server((_cut(provider, "half"), framing)) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_cut_off(caught.value)
    assert server.requests == 1


def _every_cut(raw: bytes):
    return [raw[:end] for end in range(len(raw))]


def test_every_cut_of_a_reply_reads_as_cut_short_and_no_whole_body_does() -> None:
    """The rule behind the two tests above, at every byte a close can land on:
    mid-string, mid-escape, mid-number, mid-literal, mid-UTF-8 character."""
    from requests.structures import CaseInsensitiveDict

    from tldw_chatbook.LLM_Calls.hosted_chat import _body_was_cut_short

    def response(**headers: str) -> Mock:
        return Mock(headers=CaseInsensitiveDict(headers), raw=None)  # no wire count

    unframed = response(**{"Content-Type": "application/json"})
    chunked = response(**{"Transfer-Encoding": "chunked"})
    awkward = {
        "text": 'é😀 \\ "q" ሴ',
        "numbers": [-12.5e-3, 0, 17e+2],
        "flags": [True, False, None],
    }
    replies = [
        json.dumps(_RECORDED["body_tool_gpt_4o_mini"]).encode(),
        json.dumps(awkward, indent=2).encode(),
        json.dumps(awkward, ensure_ascii=False).encode(),
    ]

    for raw in replies:
        missed = [len(cut) for cut in _every_cut(raw) if not _body_was_cut_short(unframed, cut)]
        assert not missed, f"cuts at {missed[:5]} read as whole"
        half = raw[: len(raw) // 2]
        framed = response(**{"Content-Length": str(len(half))})
        assert not _body_was_cut_short(framed, half)  # all it declared arrived
        assert _body_was_cut_short(response(**{"Content-Length": str(len(raw))}), half)
        assert not _body_was_cut_short(chunked, half)
    for whole in [
        b"<html><body>Bad Gateway</body></html>",
        b"Bad Gateway",
        b'{"a": 1}}',
        b'{"a": 1} trailing',
        b'{"a": oops',
        b'{"a": 1,}',
        b'{"a": "\\x"}',
        b"nulll",
        b'{"a": 1}',  # code review 2026-11-28: a complete document is whole
        b'\xef\xbb\xbf{"a": 1}',  # and so is one behind a BOM
    ]:
        assert not _body_was_cut_short(unframed, whole), whole
    framed = response(**{"Content-Length": "9"})
    assert _body_was_cut_short(framed, b"")  # nothing arrived: cut off, framed or not
    assert _body_was_cut_short(framed, b" \r\n")


# --- Code review (2026-11-28) -------------------------------------------------
#
# Item 1: the cut-short judgement runs on the send path, holding the GIL, on
# every retry. A regex anchored at the end made it quadratic in a long bare
# run (80k characters took 15.5 s and froze Textual). It must stay linear.

_LONG_RUN = 200_000


def _long_run_bodies() -> list:
    return [
        pytest.param(
            json.dumps({"pad": "-" * _LONG_RUN, "n": 12345}).encode()[:-1],
            True,
            id="cut-after-a-long-run-in-a-string",
        ),
        pytest.param(
            b"<html>" + b"a" * _LONG_RUN + b"</html>", False, id="whole-page-with-a-long-run"
        ),
        # A float, not an int: Python refuses ints past 4,300 digits even whole.
        pytest.param(b'{"a": 1.' + b"7" * _LONG_RUN, True, id="cut-in-a-long-number"),
    ]


@pytest.mark.parametrize(("body", "cut_short"), _long_run_bodies())
def test_a_long_bare_run_is_judged_in_linear_time(body: bytes, cut_short: bool) -> None:
    import time

    from requests.structures import CaseInsensitiveDict

    from tldw_chatbook.LLM_Calls.hosted_chat import _body_was_cut_short

    unframed = Mock(headers=CaseInsensitiveDict({"Content-Type": "application/json"}), raw=None)
    started = time.perf_counter()
    verdict = _body_was_cut_short(unframed, body)
    elapsed = time.perf_counter() - started

    assert verdict is cut_short
    assert elapsed < 0.5, f"{len(body)} bytes took {elapsed:.2f} s"


@pytest.mark.loopback_network
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_cut_body_with_a_long_run_does_not_stall_the_send(provider: str) -> None:
    import time

    body = json.dumps({"pad": "-" * 60_000, "n": 1}).encode()[:-1]
    with _body_server((body, "close")) as (server, base_url):
        started = time.perf_counter()
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)
        elapsed = time.perf_counter() - started

    _assert_cut_off(caught.value)
    assert server.requests == 1
    assert elapsed < 2.0, f"the send took {elapsed:.2f} s"


# Item 2: a body nested deeper than the hosted parser accepts raised
# RecursionError out of the judgement; chat_api_call reported an internal 500.


@pytest.mark.loopback_network
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_body_nested_past_the_parser_limit_is_unreadable_not_an_internal_error(
    provider: str,
) -> None:
    """Item 2. Even whole, a reply nested deeper than the hosted parser's
    limit could not be read, so it is the unreadable reply, not a 500."""
    with _body_server((b"[" * 50_000, "close")) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_unreadable_reply(caught.value, provider)
    assert server.requests == 1


def test_the_judgement_stops_at_the_parser_depth_limit() -> None:
    from tldw_chatbook.LLM_Calls.hosted_chat import _MAX_JSON_DEPTH, _json_text_ends_early

    assert _json_text_ends_early("[" * _MAX_JSON_DEPTH)
    assert not _json_text_ends_early("[" * (_MAX_JSON_DEPTH + 1))
    assert not _json_text_ends_early("[" * 50_000)


def test_a_probe_that_still_recurses_too_deep_reads_as_not_cut_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 2, the second guard: within the depth limit a probe should never
    recurse too far, but if one does the judgement answers, it never raises
    out of owned_json_post."""
    from types import SimpleNamespace

    from tldw_chatbook.LLM_Calls import hosted_chat

    def too_deep(_text: str) -> object:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(hosted_chat, "json", SimpleNamespace(loads=too_deep))

    assert not hosted_chat._json_text_ends_early('{"a": [1, 2')


# Item 3: a complete document requests could not decode (behind a BOM, or
# under a wrong charset label) read as cut short, though it arrived whole.

_BOM = b"\xef\xbb\xbf"


def _undecodable(provider: str, kind: str) -> tuple:
    """Bodies requests cannot decode although their bytes are UTF-8 JSON."""
    raw = _cut(provider, "half") if kind.endswith("-cut") else _whole(provider)
    if kind.startswith("bom"):
        return _BOM + raw, "close"
    return raw, "close", {"Content-Type": "application/json; charset=utf-16"}


@pytest.mark.loopback_network
@pytest.mark.parametrize("kind", ["bom-whole", "utf16-label-whole"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_whole_body_requests_cannot_decode_is_unreadable(provider: str, kind: str) -> None:
    """Item 3. It arrived whole; asking again would get the same bytes."""
    with _body_server(_undecodable(provider, kind)) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_unreadable_reply(caught.value, provider)
    assert server.requests == 1


@pytest.mark.loopback_network
@pytest.mark.parametrize("kind", ["bom-cut", "utf16-label-cut"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_cut_body_requests_cannot_decode_is_still_a_transient_failure(
    provider: str, kind: str
) -> None:
    """Item 3's other half: the bytes are judged by their own encoding, so a
    BOM or a wrong label does not hide that the body stopped early."""
    with _body_server(_undecodable(provider, kind)) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_cut_off(caught.value)
    assert server.requests == 1


# Item 4: urllib3 1.26 returns a body shorter than its Content-Length without
# an error, so the framing is checked against the bytes that came over the
# wire, not trusted to the transport.


@pytest.fixture
def unenforced_content_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """urllib3 1.26's default: a body shorter than its Content-Length reads
    without an error. urllib3 2.x takes the same setting per request."""
    from urllib3.connectionpool import HTTPConnectionPool

    real_urlopen = HTTPConnectionPool.urlopen

    def urlopen(self, *args, **kwargs):
        kwargs.setdefault("enforce_content_length", False)
        return real_urlopen(self, *args, **kwargs)

    monkeypatch.setattr(HTTPConnectionPool, "urlopen", urlopen)


def _gzip(raw: bytes) -> bytes:
    import gzip

    return gzip.compress(raw)


#: Compresses far below its own length, so a length check on the decoded
#: bytes would wrongly call a short gzip body whole.
_PADDED_CUT = json.dumps({"pad": "a" * 20_000, "n": 1}).encode()[:-1]


@pytest.mark.loopback_network
@pytest.mark.usefixtures("unenforced_content_length")
@pytest.mark.parametrize("kind", ["short-length", "gzip-short-length"])
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_body_shorter_than_its_length_is_cut_off_even_if_the_transport_allows_it(
    provider: str, kind: str
) -> None:
    """Item 4: with enforcement off the transport returns the short body, so
    only the wire count against Content-Length shows that it was cut."""
    reply = (
        (_cut(provider, "half"), "short-length")
        if kind == "short-length"
        else (_gzip(_PADDED_CUT), "short-length", {"Content-Encoding": "gzip"})
    )
    with _body_server(reply) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_cut_off(caught.value)
    assert server.requests == 1


@pytest.mark.loopback_network
@pytest.mark.usefixtures("unenforced_content_length")
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_a_gzip_body_that_arrived_whole_is_judged_by_its_wire_length(provider: str) -> None:
    """Item 4: a gzip body as long as its Content-Length on the wire arrived
    whole, though it decodes to short JSON, so it is unreadable."""
    reply = (_gzip(_PADDED_CUT), "length", {"Content-Encoding": "gzip"})
    with _body_server(reply) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    _assert_unreadable_reply(caught.value, provider)
    assert server.requests == 1


def test_an_encoded_body_with_no_wire_count_is_judged_by_its_json() -> None:
    """Item 4: without urllib3's ``tell()``, an encoded body's decoded length
    says nothing about its Content-Length, so its JSON decides."""
    from requests.structures import CaseInsensitiveDict

    from tldw_chatbook.LLM_Calls.hosted_chat import _body_was_cut_short

    headers = CaseInsensitiveDict({"Content-Length": "100", "Content-Encoding": "gzip"})
    response = Mock(headers=headers, raw=None)

    assert len(_PADDED_CUT) > 100
    assert _body_was_cut_short(response, _PADDED_CUT)
    assert not _body_was_cut_short(response, b'{"a": 1}x')


@pytest.mark.loopback_network
@pytest.mark.usefixtures("unenforced_content_length")
def test_the_unenforced_transport_really_returns_a_short_body() -> None:
    """The precondition of the two tests above: without it they would pass
    on the transport's own IncompleteRead."""
    with _body_server((b'{"a": 1', "short-length")) as (_server, base_url):
        response = requests.post(f"{base_url}/chat/completions", json={}, timeout=10)

    assert response.content == b'{"a": 1'
    assert int(response.headers["Content-Length"]) > len(response.content)


# Re-review (2026-11-29), Minor 1: a Content-Length too long for int() (past
# 4,300 digits) raised ValueError out of the judgement, so the send ended as
# a configuration error. The transports ignore such a length and read to the
# close, so the judgement must too.

_ABSURD_LENGTH = {"Content-Length": "9" * 5_000}


@pytest.mark.loopback_network
@pytest.mark.parametrize(
    ("body", "unreadable"),
    [(b'{"a": oops', True), (b'{"a": [1, 2', False)],
    ids=["whole", "cut"],
)
@pytest.mark.parametrize("provider", _WRAPPERS)
def test_an_absurd_content_length_is_judged_by_the_json(
    provider: str, body: bytes, unreadable: bool
) -> None:
    with _body_server((body, "close", _ABSURD_LENGTH)) as (server, base_url):
        with pytest.raises(ChatProviderError) as caught:
            _send_to(provider, base_url)

    if unreadable:
        _assert_unreadable_reply(caught.value, provider)
    else:
        _assert_cut_off(caught.value)
    assert server.requests == 1


def test_a_length_past_nineteen_digits_declares_nothing() -> None:
    from requests.structures import CaseInsensitiveDict

    from tldw_chatbook.LLM_Calls.hosted_chat import _declared_content_length

    assert _declared_content_length(CaseInsensitiveDict({"Content-Length": "9" * 19})) == int("9" * 19)
    assert _declared_content_length(CaseInsensitiveDict({"Content-Length": "1" + "0" * 19})) is None
    assert _declared_content_length(CaseInsensitiveDict(_ABSURD_LENGTH)) is None
    assert _declared_content_length(CaseInsensitiveDict({"Content-Length": "12, 12"})) == 12
    assert _declared_content_length(CaseInsensitiveDict({"Content-Length": "12, 13"})) is None
    assert _declared_content_length(CaseInsensitiveDict({"Content-Length": "²"})) is None


def test_a_judgement_that_raises_keeps_devs_transient_failure() -> None:
    """Whatever else the framing check meets, the send keeps dev's answer: a
    retried 502, never a configuration or internal error."""
    from tldw_chatbook.LLM_Calls.hosted_chat import _cut_short_or_unknown

    class _BrokenHeaders:
        def get(self, *_args: object) -> object:
            raise RuntimeError("header store broke")

    response = Mock(headers=_BrokenHeaders(), raw=None)

    assert _cut_short_or_unknown(response, b'{"a": oops') is True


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

    assert str(exc) == f"{label}'s reply could not be read."
    assert describe_stream_failure(exc) == _UNREADABLE_COPY
    assert "malformed" not in str(exc)
