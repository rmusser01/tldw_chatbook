"""Local structured reasoning reaches canonical events and native tool transport."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderCallPurpose,
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ConsoleProviderStreamSignals,
    ProviderThinkingDelta,
    ProviderToolCalls,
)
from tldw_chatbook.Chat.local_reasoning import resolve_reasoning_policy


@pytest.mark.asyncio
@pytest.mark.parametrize("oversized", [False, True])
async def test_provisional_structured_reasoning_is_bounded_and_never_spoken(oversized):
    from tldw_chatbook.Chat.Chat_Deps import ChatProviderError

    thought = "x" * 262145 if oversized else "Private calculation"
    answer = "visible " * 800
    gateway = ConsoleProviderGateway(
        chat_api_call_fn=lambda **kwargs: {
            "choices": [{"message": {"reasoning_content": thought, "content": answer}}]
        }
    )
    resolution = ConsoleProviderResolution(
        provider="local_vllm",
        execution_key="local_vllm",
        model="fixture",
        ready=True,
        base_url="http://localhost:9099",
        streaming=False,
        thinking_stream_disposition="displayable",
        thinking_round_trip_version=1,
    )
    output = []

    async def consume():
        async for item in gateway.stream_chat(
            resolution,
            [{"role": "user", "content": "test"}],
            signals=ConsoleProviderStreamSignals(exchange_capture_enabled=False),
            dispatch_purpose=ConsoleProviderCallPurpose.VOICE_PROVISIONAL,
        ):
            output.append(item)

    if oversized:
        with pytest.raises(ChatProviderError):
            await consume()
        assert not output
    else:
        await consume()
        visible = [item for item in output if isinstance(item, str)]
        assert "".join(visible) == answer
        assert len(visible) > 1
        assert max(len(item.encode("utf-8")) for item in visible) <= 4096
        assert [
            item.text for item in output if isinstance(item, ProviderThinkingDelta)
        ] == [thought]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_llama_separate_reasoning_is_typed_and_not_answer(streaming):
    def respond(request):
        message = {"content": "221", "reasoning_content": "Compute the product"}
        body = {"choices": [{"message": message}]}
        if streaming:
            return httpx.Response(
                200,
                text="data: "
                + json.dumps({"choices": [{"delta": message}]})
                + "\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        result = [
            item
            async for item in gateway.stream_chat(
                ConsoleProviderResolution(
                    provider="llama_cpp",
                    execution_key="llama_cpp",
                    model="alias",
                    base_url="http://localhost:9099",
                    ready=True,
                    streaming=streaming,
                    thinking_stream_disposition="displayable",
                    thinking_round_trip_version=1,
                ),
                [{"role": "user", "content": "13*17"}],
            )
        ]
    assert "".join(x for x in result if isinstance(x, str)) == "221"
    events = [x for x in result if isinstance(x, ProviderThinkingDelta)]
    assert [(x.text, x.source_format) for x in events] == [
        ("Compute the product", "reasoning_content")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,key", [("local_vllm", "reasoning_content"), ("local_ollama", "reasoning")]
)
@pytest.mark.parametrize("streaming", [True, False])
async def test_generic_local_reasoning_is_a_typed_event(provider, key, streaming):
    message = {"content": "done", key: "Retained thought"}

    def chat_call(**kwargs):
        if not streaming:
            return {"choices": [{"message": message}]}
        return iter(
            [
                "data: "
                + json.dumps({"choices": [{"delta": {key: "Retained thought"}}]}),
                "data: " + json.dumps({"choices": [{"delta": {"content": "done"}}]}),
                "data: [DONE]",
            ]
        )

    gateway = ConsoleProviderGateway(chat_api_call_fn=chat_call)
    result = [
        item
        async for item in gateway.stream_chat(
            ConsoleProviderResolution(
                provider=provider,
                execution_key=provider,
                model="alias",
                base_url="http://localhost:9099",
                ready=True,
                streaming=streaming,
                thinking_stream_disposition="displayable",
                thinking_round_trip_version=1,
            ),
            [{"role": "user", "content": "test"}],
        )
    ]
    assert "".join(x for x in result if isinstance(x, str)) == "done"
    assert [
        (x.text, x.source_format)
        for x in result
        if isinstance(x, ProviderThinkingDelta)
    ] == [("Retained thought", key)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,key",
    [
        ("llama_cpp", "reasoning_content"),
        ("local_vllm", "reasoning_content"),
        ("local_ollama", "reasoning"),
    ],
)
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("capture_on", [True, False])
@pytest.mark.bootstrap_profile
async def test_real_local_dispatcher_preserves_native_schema_and_reasoning(
    monkeypatch, provider, key, streaming, capture_on
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "tldw_chatbook.LLM_Calls.LLM_API_Calls_Local.get_runtime_config_snapshot",
        lambda: SimpleNamespace(
            values={
                "api_settings": {
                    name: {"api_key": "STALE-KEY-CANARY", "credential_source": "none"}
                    for name in (
                        "llama_cpp",
                        "local_llamacpp",
                        "vllm",
                        "vllm_api",
                        "local_vllm",
                        "ollama",
                        "local_ollama",
                    )
                }
            }
        ),
    )
    sent = []
    call = {
        "id": "calc-1",
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression":"13*17"}'},
    }
    message = {"content": "", key: "Use calculator", "tool_calls": [call]}

    def respond(session, url, **kwargs):
        assert "Authorization" not in kwargs.get("headers", {})
        sent.append((url, kwargs["json"]))
        response = Mock(status_code=200)
        response.headers = {"Content-Type": "text/event-stream"}
        response.json.return_value = {
            "choices": [{"message": message, "finish_reason": "tool_calls"}]
        }
        delta = {**message, "tool_calls": [{"index": 0, **call}]}
        response.iter_lines.return_value = iter(
            [
                "data: "
                + json.dumps(
                    {"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}
                ),
                "data: [DONE]",
            ]
        )
        return response

    monkeypatch.setattr("requests.Session.post", respond)
    template = Path("Tests/fixtures/reasoning_templates/gemma4.jinja").read_text()
    resolution = ConsoleProviderResolution(
        provider=provider,
        execution_key=provider,
        model="alias",
        base_url="http://localhost:12345",
        ready=True,
        streaming=streaming,
        thinking_stream_disposition="displayable",
        thinking_round_trip_version=1,
        reasoning_replay=resolve_reasoning_policy(
            "auto", template=template, native_tools=True
        ),
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Calculate",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                },
            },
        }
    ]
    gateway = ConsoleProviderGateway()
    if capture_on:
        from Tests.Chat.test_console_provider_gateway import (
            _capture_on_prepared_request,
        )
        from tldw_chatbook.Chat.console_trace_provenance import (
            ConsoleRequestRoute,
            ConsoleTraceCaptureMode,
        )

        prepared = _capture_on_prepared_request(gateway, resolution, tools=tools)
        result = [
            item
            async for item in gateway.stream_chat(
                resolution,
                prepared,
                route=ConsoleRequestRoute.FRESH,
                capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON,
            )
        ]
    else:
        result = [
            item
            async for item in gateway.stream_chat(
                resolution, [{"role": "user", "content": "13*17"}], tools=tools
            )
        ]
    assert sent[0][0] == "http://localhost:12345/v1/chat/completions"
    assert sent[0][1]["tools"] == tools
    assert [x.text for x in result if isinstance(x, ProviderThinkingDelta)] == [
        "Use calculator"
    ]
    assert [
        dict(x.tool_calls[0]) for x in result if isinstance(x, ProviderToolCalls)
    ] == [call]


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "/v1", "/v1/chat/completions"])
async def test_optional_template_probe_uses_server_root_and_exact_fingerprint(suffix):
    requests = []
    template = Path("Tests/fixtures/reasoning_templates/qwen38.jinja").read_text(
        encoding="utf-8"
    )

    def respond(request):
        requests.append(str(request.url))
        return httpx.Response(200, json={"chat_template": template})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        target = ConsoleProviderResolution(
            provider="local_vllm",
            model="unrelated-alias",
            base_url="http://localhost:8000" + suffix,
            ready=True,
        )
        await gateway._resolve_reasoning_history(target, {})
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        resolution = await gateway._resolve_reasoning_history(target, {})
    assert requests == ["http://localhost:8000/tokenizer_info"]
    assert resolution.reasoning_replay.mode == "all"
    assert resolution.reasoning_replay.template_family == "Qwen3.8"
    assert resolution.local_structured_thinking


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404),
        httpx.Response(200, text="bad json"),
        httpx.Response(200, text="x" * 262145),
    ],
)
async def test_optional_template_metadata_failure_preserves_server_default(response):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: response)
    ) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolved = await gateway._resolve_reasoning_history(
            ConsoleProviderResolution(
                provider="llama_cpp",
                model="alias",
                base_url="http://localhost:9099",
                ready=True,
            ),
            {},
        )
    assert resolved.ready
    assert resolved.reasoning_replay.mode == "server_default"
    assert not resolved.reasoning_replay.native_tools


def test_final_trace_verifier_uses_paired_template_projection():
    from Tests.Chat.test_reasoning_history_policy import prepare
    from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

    prepared, _, _ = prepare(family="Gemma 4")
    resolution = ConsoleProviderResolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="alias",
        base_url="http://localhost:9099",
        ready=True,
        reasoning_replay=prepared.semantic.reasoning_replay,
    )
    gateway = ConsoleProviderGateway()
    kwargs = gateway._chat_api_kwargs_from_prepared(resolution, prepared)
    shadow = gateway._verify_trace_shadow(
        resolution, prepared, kwargs, capture_mode=ConsoleTraceCaptureMode.CAPTURE_ON
    )
    assert shadow.available
    assert kwargs["messages_payload"][-1]["role"] == "tool"
    assert "keep going" in kwargs["messages_payload"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["local_vllm", "local_ollama"])
@pytest.mark.parametrize("streaming", [True, False])
async def test_generic_reasoning_only_does_not_invent_answer_without_signals(
    provider, streaming
):
    key = "reasoning" if provider == "local_ollama" else "reasoning_content"
    thought = {key: "only thought", "content": ""}
    response = (
        {"choices": [{"message": thought}]}
        if not streaming
        else iter(
            ["data: " + json.dumps({"choices": [{"delta": thought}]}), "data: [DONE]"]
        )
    )
    gateway = ConsoleProviderGateway(chat_api_call_fn=lambda **_: response)
    resolution = ConsoleProviderResolution(
        provider=provider,
        execution_key=provider,
        model="alias",
        base_url="http://localhost:9099",
        ready=True,
        streaming=streaming,
        local_structured_thinking=True,
    )
    result = [
        x
        async for x in gateway.stream_chat(
            resolution, [{"role": "user", "content": "test"}]
        )
    ]
    assert [x.text for x in result if isinstance(x, ProviderThinkingDelta)] == [
        "only thought"
    ]
    assert not [x for x in result if isinstance(x, str)]


@pytest.mark.parametrize(
    "provider,key",
    [
        ("llama_cpp", "reasoning"),
        ("local_vllm", "reasoning"),
        ("local_ollama", "reasoning_content"),
    ],
)
def test_structured_capture_accepts_only_declared_transport_encoding(provider, key):
    from tldw_chatbook.Chat.console_provider_gateway import _structured_local_thinking

    assert (
        _structured_local_thinking(
            {"choices": [{"message": {key: "undeclared"}}]},
            provider=provider,
            model="alias",
            protocol="chat_completions",
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_local_llm_template_control_reaches_actual_http_payload(monkeypatch):
    from types import SimpleNamespace

    from tldw_chatbook.Chat.local_reasoning import ReasoningReplayPolicy

    sent = []

    def post(_session, url, **kwargs):
        sent.append((url, kwargs["json"]))
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {"content": "done"}}]}
        return response

    monkeypatch.setattr("requests.Session.post", post)
    monkeypatch.setattr(
        "tldw_chatbook.LLM_Calls.LLM_API_Calls_Local.get_runtime_config_snapshot",
        lambda: SimpleNamespace(values={"api_settings": {}}),
    )
    gateway = ConsoleProviderGateway()
    resolution = ConsoleProviderResolution(
        provider="local-llm",
        execution_key="local-llm",
        model="alias",
        base_url="http://localhost:12345",
        ready=True,
        streaming=False,
        reasoning_replay=ReasoningReplayPolicy(
            "all", "override", supports_preserve=True
        ),
    )
    assert [
        x
        async for x in gateway.stream_chat(
            resolution, [{"role": "user", "content": "test"}]
        )
    ] == ["done"]
    assert sent == [
        (
            "http://localhost:12345/v1/chat/completions",
            {**sent[0][1], "chat_template_kwargs": {"preserve_thinking": True}},
        )
    ]


@pytest.mark.asyncio
async def test_template_metadata_cache_reuses_facts_but_reapplies_preferences(
    monkeypatch,
):
    from dataclasses import replace

    now = [100.0]
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_provider_gateway.monotonic",
        lambda: now[0],
        raising=False,
    )
    seen = []
    template = Path("Tests/fixtures/reasoning_templates/gemma4.jinja").read_text(
        encoding="utf-8"
    )

    def respond(request):
        seen.append(str(request.url))
        if len(seen) == 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "chat_template": template,
                "chat_template_caps": {
                    "supports_tools": True,
                    "supports_tool_calls": True,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = ConsoleProviderResolution(
            provider="llama_cpp",
            model="alias",
            base_url="http://localhost:9099",
            ready=True,
        )
        await gateway._resolve_reasoning_history(resolution, {})
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        first = await gateway._resolve_reasoning_history(resolution, {})
        again = await gateway._resolve_reasoning_history(
            replace(resolution, base_url="http://localhost:9099/v1"),
            {"console": {"reasoning_history": "off"}},
        )
        assert len(seen) == 1
        assert first.reasoning_replay.mode == "current"
        assert again.reasoning_replay.mode == "off"
        now[0] += 61
        stale = await gateway._resolve_reasoning_history(resolution, {})
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        assert stale.reasoning_replay.template_family == "Gemma 4"
        assert stale.reasoning_replay.native_tools
        assert len(seen) == 2
        await gateway._resolve_reasoning_history(resolution, {})
        assert len(seen) == 2
        await gateway._resolve_reasoning_history(
            replace(resolution, model="different"), {}
        )
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        assert len(seen) == 3


@pytest.mark.asyncio
async def test_failed_metadata_probe_has_bounded_negative_cache(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(
        "tldw_chatbook.Chat.console_provider_gateway.monotonic",
        lambda: now[0],
        raising=False,
    )
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = ConsoleProviderResolution(
            provider="local_vllm",
            model="alias",
            base_url="http://localhost:8000",
            ready=True,
        )
        for _ in range(2):
            result = await gateway._resolve_reasoning_history(resolution, {})
            await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
            assert result.reasoning_replay.mode == "server_default"
        assert len(seen) == 1
        now[0] += 16
        await gateway._resolve_reasoning_history(resolution, {})
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        assert len(seen) == 2


@pytest.mark.asyncio
async def test_metadata_cache_evicts_old_targets_instead_of_growing():
    from dataclasses import replace

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        resolution = ConsoleProviderResolution(
            provider="local_vllm",
            model="0",
            base_url="http://localhost:8000",
            ready=True,
        )
        for number in range(33):
            await gateway._resolve_reasoning_history(
                replace(resolution, model=str(number)), {}
            )
            await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        assert len(gateway._reasoning_metadata_cache) == 32
        await gateway._resolve_reasoning_history(resolution, {})
        await asyncio.gather(*gateway._reasoning_metadata_refreshes.values())
        assert len(requests) == 34
        assert len(gateway._reasoning_metadata_cache) == 32


# --- TASK-47844: a reply budget spent thinking ---------------------------------
#
# Live (2026-12-19): llama.cpp serving a Qwen 27B reasoning model with Max
# tokens 4096 spent every token in reasoning_content and stopped with
# finish_reason "length" and no content. The Console run counted it as an empty
# turn, generated it again, and ended "Agent run stuck: 2 consecutive empty
# responses". Both Console routes to a local server now stop at once with the
# hosted presets' max-tokens copy (TASK-33504) and send the request once.


def _assert_max_tokens_console_copy(exc):
    from tldw_chatbook.Agents.model_retry import is_transient_model_error
    from tldw_chatbook.Chat.provider_failures import console_failure_copy
    from tldw_chatbook.Provider_Contract import ChatProviderError

    assert isinstance(exc, ChatProviderError)
    assert exc.status_code == 400
    assert not is_transient_model_error(exc)
    copy = console_failure_copy(exc, "Agent run failed")
    assert "max-tokens limit before writing a reply" in copy
    assert "thinking" in copy
    assert "Max tokens" in copy and "Ctrl+O" in copy
    assert "Reasoning effort" in copy
    assert "Agent run failed" not in copy and "Status:" not in copy


def _length_stop_wire(request, content):
    """One llama.cpp reply: thinking, then ``content``, then the length stop."""
    message = {"reasoning_content": "thinking until the limit", "content": content}
    if json.loads(request.content).get("stream"):
        return httpx.Response(
            200,
            text="".join(
                f"data: {json.dumps(item)}\n\n"
                for item in (
                    {"choices": [{"delta": {"reasoning_content": message["reasoning_content"]}}]},
                    {"choices": [{"delta": {"content": content}, "finish_reason": "length"}]},
                )
            )
            + "data: [DONE]\n\n",
        )
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": "length"}]}
    )


def _llama_resolution(streaming, disposition):
    return ConsoleProviderResolution(
        provider="llama_cpp",
        execution_key="llama_cpp",
        model="alias",
        base_url="http://localhost:9099",
        ready=True,
        streaming=streaming,
        thinking_stream_disposition=disposition,
        thinking_round_trip_version=None if disposition == "ignored" else 1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", ["displayable", "ignored"])
@pytest.mark.parametrize("streaming", [True, False])
async def test_llama_reply_spent_thinking_stops_with_max_tokens_copy(
    streaming, disposition
):
    from tldw_chatbook.Provider_Contract import ChatProviderError

    sent = []

    def respond(request):
        sent.append(request)
        return _length_stop_wire(request, "")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        with pytest.raises(ChatProviderError) as caught:
            async for _item in gateway.stream_chat(
                _llama_resolution(streaming, disposition),
                [{"role": "user", "content": "13*17"}],
            ):
                pass
    _assert_max_tokens_console_copy(caught.value)
    assert len(sent) == 1, "the same request would stop the same way"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_llama_truncated_reply_with_content_is_kept(streaming):
    sent = []

    def respond(request):
        sent.append(request)
        return _length_stop_wire(request, "A truncated rep")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        result = [
            item
            async for item in gateway.stream_chat(
                _llama_resolution(streaming, "displayable"),
                [{"role": "user", "content": "13*17"}],
            )
        ]
    assert "".join(x for x in result if isinstance(x, str)) == "A truncated rep"
    assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["llama_cpp", "local_vllm"])
@pytest.mark.parametrize("disposition", ["displayable", "ignored"])
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.bootstrap_profile
async def test_real_local_dispatcher_reply_spent_thinking_stops_with_max_tokens_copy(
    monkeypatch, provider, disposition, streaming
):
    from types import SimpleNamespace

    from tldw_chatbook.Provider_Contract import ChatProviderError

    monkeypatch.setattr(
        "tldw_chatbook.LLM_Calls.LLM_API_Calls_Local.get_runtime_config_snapshot",
        lambda: SimpleNamespace(values={"api_settings": {}}),
    )
    sent = []
    thought = {"reasoning_content": "thinking until the limit"}

    def respond(session, url, **kwargs):
        sent.append((url, kwargs["json"]))
        response = Mock(status_code=200)
        response.headers = {"Content-Type": "text/event-stream"}
        response.json.return_value = {
            "choices": [
                {"message": {"content": "", **thought}, "finish_reason": "length"}
            ]
        }
        response.iter_lines.return_value = iter(
            [
                "data: " + json.dumps({"choices": [{"delta": thought}]}),
                "data: "
                + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}),
                "data: [DONE]",
            ]
        )
        return response

    monkeypatch.setattr("requests.Session.post", respond)
    template = Path("Tests/fixtures/reasoning_templates/gemma4.jinja").read_text()
    resolution = ConsoleProviderResolution(
        provider=provider,
        execution_key=provider,
        model="alias",
        base_url="http://localhost:12345",
        ready=True,
        streaming=streaming,
        thinking_stream_disposition=disposition,
        thinking_round_trip_version=None if disposition == "ignored" else 1,
        reasoning_replay=resolve_reasoning_policy(
            "auto", template=template, native_tools=True
        ),
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Calculate",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    gateway = ConsoleProviderGateway()
    with pytest.raises(ChatProviderError) as caught:
        async for _item in gateway.stream_chat(
            resolution, [{"role": "user", "content": "13*17"}], tools=tools
        ):
            pass
    _assert_max_tokens_console_copy(caught.value)
    assert len(sent) == 1, "the same request would stop the same way"
    assert sent[0][1]["tools"] == tools
