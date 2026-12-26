"""Regression tests for Batch 1 audit fixes (LLM reasoning & provider contracts)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

import tldw_chatbook.LLM_Calls.LLM_API_Calls as llm_calls
from tldw_chatbook.Chat.Chat_Functions import (
    ENGINE_PROVIDER_PARAM_MAP,
    PROVIDER_PARAM_MAP,
    chat_api_call,
)
from tldw_chatbook.Chat.console_gateway_payloads import chat_api_kwargs_from_prepared
from tldw_chatbook.Chat.console_prepared_request import (
    build_console_request,
    prepare_provider_request,
    resolve_request_capacity,
)
from tldw_chatbook.Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    ConsoleProviderResolution,
    ProviderToolCalls,
    _content_from_provider_mapping,
    _structured_local_thinking,
)
from tldw_chatbook.Chat.console_provider_support import (
    _TEMPLATE_KWARGS_THINKING_KEYS,
    build_local_thinking_payload_fields,
)
from tldw_chatbook.Chat.document_generator import DocumentGenerator
from tldw_chatbook.Chat.usage_recorder import usage_scope
from tldw_chatbook.LLM_Calls.groq import GroqFinishPolicy
from tldw_chatbook.LLM_Calls.hosted_provider_engine import (
    _resolve_section_sampling,
    _validate_sampler,
)
from tldw_chatbook.LLM_Calls.mistral import MistralFinishPolicy
from tldw_chatbook.LLM_Calls.moonshot import MoonshotFinishPolicy
from tldw_chatbook.LLM_Calls.openrouter import OpenRouterFinishPolicy
from tldw_chatbook.LLM_Calls.qwencloud import normalize_qwencloud_response
from tldw_chatbook.LLM_Calls.qwencloud_streaming import QwenResponsesStreamTranslator
from tldw_chatbook.LLM_Calls.zai import ZAIFinishPolicy, ZAIResolution, build_zai_chat_payload
from tldw_chatbook.Provider_Contract import ChatBadRequestError, ChatProviderError
from tldw_chatbook.Provider_Contract.provider_continuation import (
    ContinuationOwnerGroup,
    parse_provider_continuation_json,
)
from tldw_chatbook.Provider_Contract.sampling_params import (
    REASONING_EFFORT_VALUES,
    validate_sampling_params,
)
from tldw_chatbook.Utils.token_counter import resolve_context_window
from tldw_chatbook.model_capabilities import deepseek_model_supports_reasoning_effort
from tldw_chatbook.provider_registry import DATABRICKS


# ---------------------------------------------------------------------------
# P0-1: gpt-5.6 omitted reasoning_effort must not silently force "none"
# ---------------------------------------------------------------------------


def test_p0_1_gpt_5_6_omitted_reasoning_effort_does_not_force_none(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr(llm_calls, "load_settings", dict)

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "id": "chatcmpl_1",
                "model": "gpt-5.6-terra",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
            }

        def close(self):
            return None

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **_kwargs):
            captured.append({"url": url, "payload": json})
            return _FakeResp()

        def close(self):
            return None

    monkeypatch.setattr(
        llm_calls, "create_owned_default_session", lambda *a, **k: _FakeSession()
    )

    llm_calls.chat_with_openai(
        input_data=[{"role": "user", "content": "hi"}],
        api_key="test-key",
        model="gpt-5.6-terra",
        streaming=False,
    )
    assert "reasoning_effort" not in captured[-1]["payload"]


# ---------------------------------------------------------------------------
# P0-2: Google Gemini thought parts separated & thinkingConfig emitted
# ---------------------------------------------------------------------------


@patch("requests.Session.post")
def test_p0_2_google_streaming_separates_thought_parts(mock_post):
    sse_lines = [
        b'data: {"candidates": [{"content": {"parts": [{"text": "secret thought", "thought": true}, {"text": "visible answer"}]}, "finishReason": "STOP"}]}',
    ]
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = Mock()
    mock_resp.iter_lines.return_value = iter(sse_lines)
    mock_resp.close = Mock()
    mock_post.return_value = mock_resp

    stream = chat_api_call(
        "google",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-google-key",
        model="gemini-2.5-flash",
        streaming=True,
    )
    chunks = [
        json.loads(line[len("data: ") :])
        for line in stream
        if line.startswith("data: ") and "[DONE]" not in line
    ]
    assert len(chunks) == 1
    delta = chunks[0]["choices"][0]["delta"]
    assert delta["content"] == "visible answer"
    assert delta["reasoning_content"] == "secret thought"


@patch("requests.Session.post")
def test_p0_2_google_non_streaming_separates_thought_parts(mock_post):
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = Mock()
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "hidden chain", "thought": True},
                        {"text": "final answer"},
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 3,
            "totalTokenCount": 8,
        },
    }
    mock_resp.close = Mock()
    mock_post.return_value = mock_resp

    result = chat_api_call(
        "google",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-google-key",
        model="gemini-2.5-pro",
        streaming=False,
    )
    msg = result["choices"][0]["message"]
    assert msg["content"] == "final answer"
    assert msg["reasoning_content"] == "hidden chain"


@patch("requests.Session.post")
def test_p0_2_google_thinking_config_mapped_and_emitted(mock_post):
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = Mock()
    mock_resp.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        ]
    }
    mock_resp.close = Mock()
    mock_post.return_value = mock_resp

    chat_api_call(
        "google",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-google-key",
        model="gemini-2.5-flash",
        streaming=False,
        thinking_budget_tokens=2048,
    )
    payload_budget = mock_post.call_args[1]["json"]
    assert payload_budget["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 2048
    }

    chat_api_call(
        "google",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-google-key",
        model="gemini-2.5-flash",
        streaming=False,
        reasoning_effort="none",
    )
    payload_off = mock_post.call_args[1]["json"]
    assert payload_off["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}

    chat_api_call(
        "google",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-google-key",
        model="gemini-3-flash-preview",
        streaming=False,
        thinking_effort="high",
    )
    payload_level = mock_post.call_args[1]["json"]
    assert payload_level["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "high"
    }


def test_p0_2_gateway_candidate_mapping_ignores_thought_parts():
    text = _content_from_provider_mapping(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "hidden", "thought": True},
                            {"text": "shown"},
                        ]
                    }
                }
            ]
        }
    )
    assert text == "shown"


# ---------------------------------------------------------------------------
# P0-3: QwenCloud streamed reasoning events & non-retryable 400 max-tokens
# ---------------------------------------------------------------------------


def test_p0_3_qwencloud_stream_handles_reasoning_delta_and_part_events():
    translator = QwenResponsesStreamTranslator()
    events = [
        {
            "type": "response.output_item.added",
            "sequence_number": 0,
            "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "status": "in_progress", "summary": []},
        },
        {
            "type": "response.reasoning_summary_part.added",
            "sequence_number": 1,
            "output_index": 0,
            "item_id": "rs_1",
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 2,
            "output_index": 0,
            "item_id": "rs_1",
            "summary_index": 0,
            "delta": "thinking summary",
        },
        {
            "type": "response.reasoning_summary_text.done",
            "sequence_number": 3,
            "output_index": 0,
            "item_id": "rs_1",
            "summary_index": 0,
            "text": "thinking summary",
        },
        {
            "type": "response.reasoning_summary_part.done",
            "sequence_number": 4,
            "output_index": 0,
            "item_id": "rs_1",
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "thinking summary"},
        },
        {
            "type": "response.reasoning_text.delta",
            "sequence_number": 5,
            "output_index": 0,
            "item_id": "rs_1",
            "content_index": 0,
            "delta": "raw reasoning",
        },
        {
            "type": "response.reasoning_text.done",
            "sequence_number": 6,
            "output_index": 0,
            "item_id": "rs_1",
            "content_index": 0,
            "text": "raw reasoning",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 7,
            "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "status": "completed", "summary": []},
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 8,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        },
        {
            "type": "response.content_part.added",
            "sequence_number": 9,
            "output_index": 1,
            "item_id": "msg_1",
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 10,
            "output_index": 1,
            "item_id": "msg_1",
            "content_index": 0,
            "delta": "hello",
        },
        {
            "type": "response.output_text.done",
            "sequence_number": 11,
            "output_index": 1,
            "item_id": "msg_1",
            "content_index": 0,
            "text": "hello",
        },
        {
            "type": "response.content_part.done",
            "sequence_number": 12,
            "output_index": 1,
            "item_id": "msg_1",
            "content_index": 0,
            "part": {"type": "output_text", "text": "hello", "annotations": []},
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 13,
            "output_index": 1,
            "item": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}],
            },
        },
        {
            "type": "response.completed",
            "sequence_number": 14,
            "response": {
                "status": "completed",
                "output": [
                    {"id": "rs_1", "type": "reasoning", "status": "completed", "summary": []},
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "hello", "annotations": []}
                        ],
                    },
                ],
                "usage": {},
            },
        },
    ]
    out: list[dict] = []
    for ev in events:
        out.extend(translator.feed(ev))
    text = "".join(
        c["choices"][0]["delta"].get("content", "") for c in out if c.get("choices")
    )
    assert text == "hello"


def test_p0_3_qwencloud_incomplete_max_output_tokens_empty_raises_400():
    translator = QwenResponsesStreamTranslator()
    translator.feed(
        {
            "type": "response.output_item.added",
            "sequence_number": 0,
            "output_index": 0,
            "item": {"id": "rs_1", "type": "reasoning", "status": "in_progress", "summary": []},
        }
    )
    with pytest.raises(ChatProviderError) as stream_exc:
        translator.feed(
            {
                "type": "response.incomplete",
                "sequence_number": 1,
                "response": {
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [
                        {
                            "id": "rs_1",
                            "type": "reasoning",
                            "status": "incomplete",
                            "summary": [],
                        }
                    ],
                    "usage": {},
                },
            }
        )
    assert stream_exc.value.status_code == 400
    assert "max-tokens" in str(stream_exc.value).lower()

    with pytest.raises(ChatProviderError) as resp_exc:
        normalize_qwencloud_response(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [{"type": "reasoning", "summary": []}],
            },
            api_mode="responses",
        )
    assert resp_exc.value.status_code == 400
    assert "max-tokens" in str(resp_exc.value).lower()

    with pytest.raises(ChatProviderError) as chat_exc:
        normalize_qwencloud_response(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": None},
                        "finish_reason": "length",
                    }
                ]
            },
            api_mode="chat_completions",
        )
    assert chat_exc.value.status_code == 400
    assert "max-tokens" in str(chat_exc.value).lower()


# ---------------------------------------------------------------------------
# P1-4: complete_llamacpp_chat preserves capture_failed when rebuilding with tools
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_4_complete_llamacpp_chat_preserves_capture_failed_with_tool_calls():
    body = {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>unclosed reasoning without end tag",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }

    async def handler(_request):
        return httpx.Response(200, json=body)

    def inject_tools(_url, payload):
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        from tldw_chatbook.Chat.console_provider_gateway import _ProviderAdapterAdmission
        from tldw_chatbook.Chat.console_trace_provenance import ConsoleTraceCaptureMode

        result = await gateway.complete_llamacpp_chat(
            base_url="http://127.0.0.1:8080",
            model="qwen3",
            messages=[{"role": "user", "content": "hi"}],
            thinking_stream_disposition="displayable",
            include_thinking_events=True,
            before_dispatch=inject_tools,
            adapter_admission=_ProviderAdapterAdmission(
                gateway._adapter_admission_issuer,
                ConsoleTraceCaptureMode.CAPTURE_OFF,
                None,
            ),
        )
    assert result.capture_failed is True
    assert any(isinstance(item, ProviderToolCalls) for item in result.items)


# ---------------------------------------------------------------------------
# P1-5: console_gateway_payloads preserves frozen api_mode
# ---------------------------------------------------------------------------


def test_p1_5_console_gateway_payloads_preserves_frozen_api_mode():
    checkpoint = parse_provider_continuation_json(
        {
            "schema_version": 1,
            "checkpoint_revision": 1,
            "provider": "deepseek",
            "protocol": "chat_completions",
            "model": "deepseek-v4-flash",
            "api_base_url": "https://api.deepseek.com",
            "state": "complete",
            "rounds": [
                {
                    "assistant_content": "Working.",
                    "reasoning_blocks": ["thought"],
                    "calls": [
                        {
                            "call_id": "call_1",
                            "name": "ping",
                            "arguments": "{}",
                            "state": "completed",
                            "result": "pong",
                        }
                    ],
                }
            ],
        }
    )
    resolution = ConsoleProviderResolution(
        provider="deepseek",
        execution_key="deepseek",
        base_url="https://api.deepseek.com",
        model="deepseek-v4-flash",
        ready=True,
        api_key="test-key",
        api_mode=None,
    )
    from tldw_chatbook.Chat.console_prepared_request import CONTINUATION_OWNER_KEY

    group = ContinuationOwnerGroup(
        owner_message_id="msg-1", checkpoint=checkpoint, rounds=checkpoint.rounds
    )
    semantic = build_console_request(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "Working.",
                CONTINUATION_OWNER_KEY: "msg-1",
            },
            {"role": "user", "content": "continue"},
        ],
        continuation_groups=(group,),
    )
    prepared = prepare_provider_request(
        semantic,
        wire_style="distinct_roles",
        model="deepseek-v4-flash",
        provider="deepseek",
        capacity=resolve_request_capacity(context_window_tokens=None),
        count_fn=lambda rows, _m: len(rows),
    )
    kwargs = chat_api_kwargs_from_prepared(resolution, prepared)
    assert kwargs["api_mode"] == "chat_completions"


# ---------------------------------------------------------------------------
# P1-9: DeepSeek support, effort reconciliation, Anthropic adaptive max_tokens
# ---------------------------------------------------------------------------


def test_p1_9_deepseek_supports_v4_flash_and_normalized():
    assert deepseek_model_supports_reasoning_effort("deepseek-v4-flash") is True
    assert deepseek_model_supports_reasoning_effort("deepseek-v4-pro") is True
    assert deepseek_model_supports_reasoning_effort("DeepSeek/DeepSeek-V4-Flash") is True
    assert deepseek_model_supports_reasoning_effort("deepseek-flash") is True
    assert deepseek_model_supports_reasoning_effort("deepseek-chat") is False


def test_p1_9_sampling_params_accepts_max_reasoning_effort():
    assert "max" in REASONING_EFFORT_VALUES
    assert validate_sampling_params({"reasoning_effort": "max"}) == []


@patch("requests.Session.post")
def test_p1_9_anthropic_adaptive_thinking_raises_default_max_tokens_when_unspecified(
    mock_post,
):
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = Mock()
    mock_resp.json.return_value = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    mock_post.return_value = mock_resp

    chat_api_call(
        "anthropic",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-key",
        model="claude-opus-5",
        streaming=False,
        thinking_effort="high",
    )
    sent_default = mock_post.call_args[1]["json"]
    assert sent_default["max_tokens"] > 4096

    chat_api_call(
        "anthropic",
        messages_payload=[{"role": "user", "content": "hi"}],
        api_key="test-key",
        model="claude-opus-5",
        streaming=False,
        thinking_effort="high",
        max_tokens=4096,
    )
    sent_explicit = mock_post.call_args[1]["json"]
    assert sent_explicit["max_tokens"] == 4096


# ---------------------------------------------------------------------------
# P1-10: Empty length finish -> 400 + Z.ai reasoning_effort="none" disables thinking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy_cls",
    [
        MoonshotFinishPolicy,
        ZAIFinishPolicy,
        OpenRouterFinishPolicy,
        GroqFinishPolicy,
        MistralFinishPolicy,
    ],
)
def test_p1_10_empty_length_finish_raises_non_retryable_400(policy_cls):
    with pytest.raises(ChatProviderError) as exc_info:
        policy_cls().validate_finish(
            finish_reason="length",
            has_text=False,
            has_calls=False,
        )
    assert exc_info.value.status_code == 400
    assert "max-tokens" in str(exc_info.value).lower()


def test_p1_10_zai_reasoning_effort_none_disables_thinking():
    resolution = ZAIResolution(
        provider="zai",
        model="glm-5.2",
        api_key="secret",
        base_url="https://api.z.ai/api/paas/v4",
        timeout=90.0,
        retries=1,
        retry_delay=1.0,
        streaming=False,
    )
    payload = build_zai_chat_payload(
        resolution=resolution,
        messages_payload=[{"role": "user", "content": "hello"}],
        reasoning_effort="none",
    )
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["reasoning_effort"] == "none"


# ---------------------------------------------------------------------------
# P1-11: Shipped frontier default models have verified context_window > 32,000
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("openai", "gpt-5.6-terra"),
        ("openai", "gpt-5"),
        ("openai", "gpt-5-mini-2025-08-07"),
        ("openai", "gpt-5.4-mini-2026-03-17"),
        ("openai", "gpt-5.5-2026-04-23"),
        ("openai", "gpt-6-luna"),
        ("deepseek", "deepseek-v4-flash"),
        ("deepseek", "deepseek-v4-pro"),
        ("deepseek", "deepseek-chat"),
        ("deepseek", "deepseek-reasoner"),
        ("moonshot", "kimi-k3"),
        ("moonshot", "kimi-k2.5"),
        ("moonshot", "kimi-k2.6"),
        ("zai", "glm-5.2"),
        ("zai", "glm-4.5"),
        ("zai", "glm-4.5-flash"),
        ("qwencloud", "qwen3.8-max"),
    ],
)
def test_p1_11_shipped_frontier_models_have_verified_context_windows(provider, model):
    window = resolve_context_window(provider, model)
    assert window.verified is True, (provider, model, window)
    assert window.tokens > 32000, (provider, model, window)


# ---------------------------------------------------------------------------
# P1-12 + LLM P2s
# ---------------------------------------------------------------------------


def test_p1_12_param_maps_and_template_keys():
    assert ENGINE_PROVIDER_PARAM_MAP["seed"] == "seed"
    assert ENGINE_PROVIDER_PARAM_MAP["n"] == "n"

    assert PROVIDER_PARAM_MAP["mlx_lm"]["reasoning_effort"] == "reasoning_effort"
    assert (
        PROVIDER_PARAM_MAP["mlx_lm"]["thinking_budget_tokens"]
        == "thinking_budget_tokens"
    )
    assert "mlx_lm" in _TEMPLATE_KWARGS_THINKING_KEYS
    assert "local_mlx_lm" in _TEMPLATE_KWARGS_THINKING_KEYS

    for key in ("seed", "stop", "n", "logprobs", "top_logprobs"):
        assert PROVIDER_PARAM_MAP["groq"][key] == key

    assert PROVIDER_PARAM_MAP["custom-openai-api-2"]["topp"] == "topp"
    assert PROVIDER_PARAM_MAP["custom-openai-api-2"]["minp"] == "minp"
    assert PROVIDER_PARAM_MAP["custom-openai-api-2"]["topk"] == "topk"


def test_p1_12_chat_api_call_records_usage_on_tool_call_only_dict(monkeypatch):
    from tldw_chatbook.Chat import Chat_Functions

    def fake_handler(**_kwargs):
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        }

    monkeypatch.setitem(Chat_Functions.API_CALL_HANDLERS, "openai", fake_handler)
    with usage_scope() as recorder:
        chat_api_call(
            "openai",
            messages_payload=[{"role": "user", "content": "hi"}],
            api_key="k",
        )
    assert recorder.prompt_tokens() == 11
    assert recorder.completion_tokens() == 7


def test_p2_document_generator_does_not_duplicate_system_prompt(monkeypatch):
    captured: dict = {}

    def fake_chat_api_call(**kwargs):
        captured.update(kwargs)
        return "generated"

    monkeypatch.setattr(
        "tldw_chatbook.Chat.document_generator.chat_api_call", fake_chat_api_call
    )
    gen = object.__new__(DocumentGenerator)
    gen._call_llm(
        provider="openai",
        model="gpt-4o",
        api_key="k",
        system_prompt="SYS",
        user_prompt="USER",
        temperature=0.5,
        max_tokens=100,
        stream=False,
    )
    assert captured["system_message"] == "SYS"
    assert all(m.get("role") != "system" for m in captured["messages_payload"])
    assert captured["messages_payload"] == [{"role": "user", "content": "USER"}]


def test_p2_library_media_controller_passes_both_topp_and_maxp(monkeypatch):
    from tldw_chatbook.UI.Library_Modules.library_media_controller import (
        LibraryMediaController,
    )

    captured: dict = {}

    def fake_chat_api_call(**kwargs):
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "summary"}}]}

    monkeypatch.setattr(
        "tldw_chatbook.UI.Library_Modules.library_media_controller.chat_api_call",
        fake_chat_api_call,
    )
    resolution = SimpleNamespace(
        dispatch_name="openai",
        api_key="k",
        temperature=0.3,
        system_prompt="sys",
        min_p=0.05,
        top_p=0.85,
        model="gpt-4o",
        max_tokens=512,
    )
    controller = object.__new__(LibraryMediaController)
    assert controller._dispatch_library_media_analysis("hello", resolution) == "summary"
    assert captured["topp"] == 0.85
    assert captured["maxp"] == 0.85


def test_p2_vllm_none_effort_pairs_enable_thinking_false():
    fields = build_local_thinking_payload_fields("vllm", "none", None)
    assert fields["reasoning_effort"] == "none"
    assert fields["chat_template_kwargs"] == {
        "reasoning_effort": "none",
        "enable_thinking": False,
    }


@pytest.mark.parametrize(
    "provider",
    [
        "mlx_lm",
        "local_mlx_lm",
        "custom-openai-api",
        "custom-openai-api-2",
        "custom-hosted",
    ],
)
def test_p2_structured_local_thinking_captures_reasoning_for_mlx_and_custom(provider):
    event = _structured_local_thinking(
        {"choices": [{"delta": {"reasoning_content": "step 1"}}]},
        provider=provider,
        model="qwen3",
        protocol="chat_completions",
    )
    assert event is not None
    assert event.text == "step 1"


@pytest.mark.asyncio
async def test_p2_is_reachable_and_models_probe_require_2xx():
    async def handler_500(request):
        if request.url.path.endswith("/health"):
            return httpx.Response(500, text="internal error")
        return httpx.Response(500, json={"data": [{"id": "phantom-model"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_500)) as client:
        gateway = ConsoleProviderGateway(http_client=client)
        assert await gateway._is_reachable("http://127.0.0.1:8080") is False

    async def handler_models_500(request):
        if request.url.path.endswith("/health"):
            return httpx.Response(200, text="ok")
        return httpx.Response(500, json={"data": [{"id": "phantom-model"}]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler_models_500)
    ) as client:
        gateway = ConsoleProviderGateway(
            http_client=client,
            config_provider=lambda: {
                "api_settings": {
                    "llama_cpp": {"api_url": "http://127.0.0.1:8080"}
                }
            },
        )
        from tldw_chatbook.Chat.console_chat_models import ConsoleProviderSelection

        res = await gateway.resolve_for_send(
            ConsoleProviderSelection(provider="llama_cpp")
        )
        assert res.ready is False
        assert res.model is None


def test_p2_hosted_provider_engine_allows_temperature_up_to_2_0():
    resolved = _resolve_section_sampling(DATABRICKS, {"temperature": 1.5})
    assert resolved["temperature"] == 1.5
    _validate_sampler(DATABRICKS, "temperature", 2.0)
    with pytest.raises(ChatBadRequestError):
        _validate_sampler(DATABRICKS, "temperature", 2.1)
    with pytest.raises(ChatBadRequestError):
        _validate_sampler(DATABRICKS, "top_p", 1.5)


@patch("requests.Session.post")
def test_p2_huggingface_router_uses_stop_not_stop_sequences(mock_post):
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = Mock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}]
    }
    mock_post.return_value = mock_resp

    llm_calls.chat_with_huggingface(
        input_data=[{"role": "user", "content": "hi"}],
        api_key="hf-test-key",
        model="meta-llama/Llama-3.3-70B-Instruct",
        streaming=False,
        stop=["END"],
    )
    sent = mock_post.call_args[1]["json"]
    assert sent["stop"] == ["END"]
    assert "stop_sequences" not in sent
