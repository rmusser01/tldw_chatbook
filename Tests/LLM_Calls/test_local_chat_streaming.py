"""Local SSE control frames must never become visible assistant deltas."""

import asyncio
from io import BytesIO
import json
import threading
from types import SimpleNamespace

import pytest
import requests

from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
    ProviderToolCalls,
)
from tldw_chatbook.LLM_Calls import LLM_API_Calls_Local as local


pytestmark = pytest.mark.bootstrap_profile


def _wire_response(monkeypatch, body: str):
    response = requests.Response()
    response.status_code = 200
    response.encoding = "utf-8"
    response.headers["Content-Type"] = "text/event-stream; charset=utf-8"
    response.raw = BytesIO(body.encode("utf-8"))
    posted = []

    def post(url, **kwargs):
        posted.append((url, kwargs["json"]))
        return response

    monkeypatch.setattr(
        local,
        "create_pooled_default_session",
        lambda **kwargs: SimpleNamespace(post=post),
    )
    return response, posted


def _local_stream():
    return local._chat_with_openai_compatible_local_server(
        api_base_url="http://127.0.0.1:8080/v1",
        model_name="qwen-test",
        input_data=[{"role": "user", "content": "hi"}],
        streaming=True,
    )


async def test_llamacpp_native_stream_excludes_sse_control_lines(monkeypatch):
    tool = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression":"1+1"}'},
    }
    tool_delta = {"choices": [{"delta": {"tool_calls": [{"index": 0, **tool}]}}]}
    _, posted = _wire_response(
        monkeypatch,
        ": heartbeat\r\n\r\nevent: heartbeat\r\ndata: {}\r\n\r\n"
        "id: private-id\nretry: 5000\nunknown: ignored\n\n"
        'data: {"choices":[{"delta":{"content":"A heartbeat"}}]}\n\n'
        ": another heartbeat\n\n"
        'data: {"choices":[{"delta":{"content":" is normal."}}]}\n\n'
        f"data: {json.dumps(tool_delta)}\n\n"
        "data: [DONE]\n\n",
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    resolution = ConsoleProviderResolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        readiness_key="llama_cpp",
        base_url="http://127.0.0.1:8080",
        model="qwen-test",
        ready=True,
    )
    gateway = ConsoleProviderGateway()
    try:
        chunks = [
            chunk
            async for chunk in gateway.stream_chat(
                resolution, [{"role": "user", "content": "hi"}], tools=tools
            )
        ]
    finally:
        await gateway.aclose()

    assert [chunk for chunk in chunks if isinstance(chunk, str)] == [
        "A heartbeat",
        " is normal.",
    ]
    assert isinstance(chunks[-1], ProviderToolCalls)
    assert chunks[-1].tool_calls == (tool,)
    assert len(posted) == 1
    assert posted[0][1]["tools"] == tools
    assert posted[0][1]["stream"] is True


def test_local_stream_keeps_error_data_after_control_frames(monkeypatch):
    response, _ = _wire_response(
        monkeypatch,
        ": heartbeat\n\nevent: error\n"
        'data: {"error":{"message":"provider failed","type":"stream_error"}}\n\n',
    )
    stream = _local_stream()
    try:
        normalized = ConsoleProviderGateway.normalize_provider_response(stream)
        with pytest.raises(RuntimeError, match="Provider stream error"):
            next(normalized)
    finally:
        stream.close()
    assert response.raw.closed


def test_local_stream_stop_after_heartbeat_closes_response(monkeypatch):
    response, _ = _wire_response(
        monkeypatch,
        ": heartbeat\n\n"
        'data: {"choices":[{"delta":{"content":"heartbeat..."}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"later"}}]}\n\n',
    )
    stream = _local_stream()
    try:
        normalized = ConsoleProviderGateway.normalize_provider_response(stream)
        assert next(normalized) == "heartbeat..."
    finally:
        stream.close()
    assert response.raw.closed


@pytest.mark.parametrize(
    ("provider", "with_tools"),
    [("llama_cpp", True), ("strata", False), ("polystrata", False)],
)
async def test_local_stop_during_control_only_stream_closes_active_transport(
    monkeypatch, provider, with_tools
):
    reading = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    read_exited = threading.Event()
    close_calls = []

    class HeartbeatBody:
        def stream(self, _size, decode_content=True):
            try:
                yield b": keep-alive\n\n"
                reading.set()
                while not release.wait(0.005):
                    yield b": keep-alive\n\n"
            finally:
                read_exited.set()

        def close(self):
            close_calls.append(True)
            closed.set()
            release.set()

    response, posted = _wire_response(monkeypatch, "")
    response.raw = HeartbeatBody()
    workers = []

    def retain_worker(task, _close):
        workers.append(task)
        return True

    signals = ConsoleProviderStreamSignals(provider_work_callback=retain_worker)
    gateway = ConsoleProviderGateway()
    resolution = ConsoleProviderResolution(
        provider=provider,
        execution_key=provider,
        readiness_key=provider,
        base_url="http://127.0.0.1:8080",
        model="qwen-test",
        ready=True,
    )
    tools = [
        {
            "type": "function",
            "function": {"name": "calculator", "parameters": {"type": "object"}},
        }
    ]
    stream = gateway.stream_chat(
        resolution,
        [{"role": "user", "content": "hi"}],
        tools=tools if with_tools else None,
        signals=signals,
    )
    pending = asyncio.create_task(anext(stream))
    try:
        assert await asyncio.to_thread(reading.wait, 3)
        assert not pending.done(), "control frames must not produce an assistant chunk"
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.to_thread(
            closed.wait, 1
        ), "Stop must close active HTTP reads"
        assert await asyncio.to_thread(read_exited.wait, 1)
        await asyncio.wait_for(asyncio.gather(*workers), 2)
        assert close_calls == [True]
        assert len(posted) == 1
        assert posted[0][1]["stream"] is True
        if with_tools:
            assert posted[0][1]["tools"] == tools
        else:
            assert "tools" not in posted[0][1]
    finally:
        release.set()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await stream.aclose()
        await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True), 3)
        await gateway.aclose()


@pytest.mark.parametrize("malformed", [False, True])
def test_json_response_closes_on_consumer_stop_or_decode_error(monkeypatch, malformed):
    body = (
        "{broken"
        if malformed
        else json.dumps({"choices": [{"message": {"content": "first"}}]})
    )
    response, posted = _wire_response(monkeypatch, body)
    response.headers["Content-Type"] = "application/json; charset=utf-8"
    releases = []
    response.raw.release_conn = lambda: releases.append(True)
    stream = _local_stream()
    try:
        normalized = ConsoleProviderGateway.normalize_provider_response(stream)
        if malformed:
            with pytest.raises(RuntimeError, match="Provider stream error"):
                next(normalized)
        else:
            assert next(normalized) == "first"
    finally:
        stream.close()
    # Requests releases a fully consumed JSON response back to its pool.
    assert response._content_consumed
    assert releases == [True]
    assert len(posted) == 1


@pytest.mark.parametrize("endpoint,expected", [
    ("localhost:9031", "http://localhost:9031/v1/chat/completions"),
    ("http://localhost:9032/mounted/v1/models", "http://localhost:9032/mounted/v1/chat/completions"),
    ("http://localhost:9033/mounted/v1/chat/completions", "http://localhost:9033/mounted/v1/chat/completions"),
])
def test_local_dispatch_posts_to_contract_and_can_close_unread(monkeypatch, endpoint, expected):
    from unittest.mock import Mock
    from tldw_chatbook.Chat.Chat_Functions import chat_api_call
    from tldw_chatbook.LLM_Calls.provider_sessions import close_all_for_current_thread
    close_all_for_current_thread()
    response, posted = _wire_response(monkeypatch, "")
    response.close = Mock(wraps=response.close)
    try:
        stream = chat_api_call(api_endpoint="vllm", model="fixture", streaming=True,
                               messages_payload=[{"role": "user", "content": "test"}], api_base_url=endpoint)
        assert [url for url, _ in posted] == [expected]
        stream.close()
        stream.close()
        response.close.assert_called_once_with()
        assert list(stream) == []
    finally:
        close_all_for_current_thread()


@pytest.mark.asyncio
async def test_gateway_stop_while_post_returns_closes_local_response_before_first_read(monkeypatch):
    from unittest.mock import Mock
    from tldw_chatbook.Chat.Chat_Functions import chat_api_call
    from tldw_chatbook.LLM_Calls.provider_sessions import close_all_for_current_thread

    response, _ = _wire_response(monkeypatch, "")
    response.iter_lines = Mock(side_effect=AssertionError("cancelled stream read"))
    ready, release, closed = threading.Event(), threading.Event(), threading.Event()
    response.close = Mock(side_effect=closed.set)
    def pause_at_return(**kwargs):
        close_all_for_current_thread()
        value = chat_api_call(**kwargs)
        ready.set()
        release.wait(3)
        return value

    gateway = ConsoleProviderGateway(chat_api_call_fn=pause_at_return)
    resolution = ConsoleProviderResolution(provider="vllm", execution_key="vllm", readiness_key="vllm",
        model="fixture", base_url="http://localhost:9034/v1", ready=True)
    stream = gateway.stream_chat(resolution, [{"role": "user", "content": "test"}])
    pending = asyncio.create_task(anext(stream))
    try:
        assert await asyncio.to_thread(ready.wait, 3)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        release.set()
        assert await asyncio.to_thread(closed.wait, 2)
        response.iter_lines.assert_not_called()
        response.close.assert_called_once_with()
    finally:
        release.set()
        await stream.aclose()


def test_local_response_lines_releases_pooled_response_on_early_break_without_close(
    monkeypatch,
):
    import gc
    from unittest.mock import Mock

    response, _ = _wire_response(
        monkeypatch,
        'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n',
    )
    response.close = Mock(wraps=response.close)
    stream = _local_stream()
    for line in stream:
        if "hello" in line:
            break
    del stream
    gc.collect()
    response.close.assert_called_once_with()


# --- TASK-47844: a reply budget spent thinking ---------------------------------
#
# A reasoning model on a local OpenAI-compatible server (live: llama.cpp, Qwen
# 27B, Max tokens 4096) spent every token in reasoning_content and stopped with
# finish_reason "length" and no content. The agent runtime counted that as an
# empty turn, generated it a second time, and then stopped as "stuck". The
# shared local transport now reports it as the hosted presets do (TASK-33504).

from tldw_chatbook.Agents.model_retry import is_transient_model_error
from tldw_chatbook.Provider_Contract import ChatProviderError

_THOUGHT = {"choices": [{"delta": {"reasoning_content": "thinking until the limit"}}]}
_CALL = {
    "id": "call-1",
    "type": "function",
    "function": {"name": "calculator", "arguments": "{}"},
}


def _sse(*payloads):
    return "".join(f"data: {json.dumps(p)}\n\n" for p in payloads) + "data: [DONE]\n\n"


def _completion(finish_reason, **message):
    return {
        "choices": [
            {
                "message": {"role": "assistant", **message},
                "finish_reason": finish_reason,
            }
        ]
    }


def _local_completion():
    return local._chat_with_openai_compatible_local_server(
        api_base_url="http://127.0.0.1:8080/v1",
        model_name="qwen-test",
        input_data=[{"role": "user", "content": "hi"}],
        streaming=False,
    )


def _assert_max_tokens_copy(exc):
    message = str(exc)
    assert isinstance(exc, ChatProviderError)
    assert exc.status_code == 400
    assert not is_transient_model_error(exc)
    # Every caller reads the cause and both fixes; only the Console's copy
    # names where the settings are (a summarizer has no Chat settings).
    for text in (message, exc.console_copy):
        assert "max-tokens limit before writing a reply" in text
        assert "thinking" in text and "Max tokens" in text
        assert "reasoning effort" in text.lower()
    assert "Ctrl+O" in exc.console_copy and "Ctrl+O" not in message


@pytest.mark.parametrize("body", ["sse", "json-body"])
def test_local_stream_spent_thinking_reports_max_tokens(monkeypatch, body):
    if body == "sse":
        _wire_response(
            monkeypatch,
            _sse(_THOUGHT, {"choices": [{"delta": {}, "finish_reason": "length"}]}),
        )
    else:  # a server that ignores stream=true and answers whole
        response, _ = _wire_response(
            monkeypatch,
            json.dumps(_completion("length", content="", reasoning_content="x")),
        )
        response.headers["Content-Type"] = "application/json"
    stream = _local_stream()
    with pytest.raises(ChatProviderError) as caught:
        list(stream)
    _assert_max_tokens_copy(caught.value)


def test_local_completion_spent_thinking_reports_max_tokens(monkeypatch):
    _wire_response(
        monkeypatch,
        json.dumps(_completion("length", content="", reasoning_content="x")),
    )
    with pytest.raises(ChatProviderError) as caught:
        _local_completion()
    _assert_max_tokens_copy(caught.value)


@pytest.mark.parametrize(
    ("finish_reason", "reply"),
    [
        ("length", {"content": "A truncated rep"}),
        ("length", {"tool_calls": [_CALL]}),
        ("stop", {}),
    ],
    ids=["truncated-reply", "tool-call", "ordinary-empty"],
)
@pytest.mark.parametrize("streaming", [True, False])
def test_local_reply_with_content_or_ordinary_stop_is_unchanged(
    monkeypatch, finish_reason, reply, streaming
):
    if streaming:
        delta = dict(reply)
        if "tool_calls" in delta:
            delta["tool_calls"] = [{"index": 0, **_CALL}]
        _wire_response(
            monkeypatch,
            _sse(
                _THOUGHT,
                {"choices": [{"delta": delta, "finish_reason": finish_reason}]},
            ),
        )
        lines = list(_local_stream())
        assert lines[-1] == "data: [DONE]\n\n"
    else:
        payload = _completion(finish_reason, reasoning_content="x", **reply)
        _wire_response(monkeypatch, json.dumps(payload))
        assert _local_completion() == payload


@pytest.mark.parametrize(
    "choice",
    [
        {"text": "A truncated rep", "finish_reason": "length"},
        {
            "message": {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "calculator", "arguments": "{}"},
            },
            "finish_reason": "length",
        },
    ],
    ids=["legacy-text", "legacy-function-call"],
)
@pytest.mark.parametrize("streaming", [True, False])
def test_local_legacy_reply_shapes_keep_a_cut_off_answer(
    monkeypatch, choice, streaming
):
    """TASK-47844 review: only ``content`` and ``tool_calls`` counted as a
    reply, so a cut-off reply in the legacy completions shape
    (``choices[0].text``) or a legacy ``function_call`` read as a budget spent
    thinking and lost its partial answer."""
    if streaming:
        chunk = dict(choice)
        if "message" in chunk:
            chunk["delta"] = chunk.pop("message")
        _wire_response(monkeypatch, _sse(_THOUGHT, {"choices": [chunk]}))
        assert list(_local_stream())[-1] == "data: [DONE]\n\n"
    else:
        payload = {"choices": [choice]}
        _wire_response(monkeypatch, json.dumps(payload))
        assert _local_completion() == payload
