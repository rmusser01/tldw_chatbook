"""Tests for OpenAI Responses API native tool calling (TASK-48301, ADR-425)."""

from __future__ import annotations

import copy
import json
from unittest.mock import Mock

import pytest
import requests

from tldw_chatbook.LLM_Calls import LLM_API_Calls as api
from tldw_chatbook.LLM_Calls import openai_protocol as proto


_CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fs_read",
            "description": "Read a file from the workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fs_list",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _streaming_ok_response(lines: list[str]) -> Mock:
    response = Mock()
    response.status_code = 200
    response.raise_for_status = Mock()
    response.iter_lines = Mock(return_value=iter(line.encode("utf-8") for line in lines))
    response.close = Mock()
    return response


def _parse_sse_chunks(chunks: list[str]) -> list[dict]:
    parsed: list[dict] = []
    for chunk in chunks:
        line = chunk.strip()
        if not line or line == "data: [DONE]":
            continue
        if line.startswith("data:"):
            parsed.append(json.loads(line.removeprefix("data:").strip()))
    return parsed


# ---------------------------------------------------------------------------
# Task 1: Pure request translation (tools, tool_choice, input history)
# ---------------------------------------------------------------------------


def test_chat_tools_to_responses_tools_flattens_nested_without_mutating():
    original = copy.deepcopy([*_CHAT_TOOLS, {"type": "web_search"}])
    tools_input = copy.deepcopy(original)

    flat = proto._chat_tools_to_responses_tools(tools_input)

    assert tools_input == original
    assert flat == [
        {
            "type": "function",
            "name": "fs_read",
            "description": "Read a file from the workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "fs_list",
            "parameters": {"type": "object", "properties": {}},
        },
        {"type": "web_search"},
    ]


def test_chat_tools_to_responses_tools_preserves_already_flat_function():
    flat_tool = {"type": "function", "name": "already_flat", "parameters": {"type": "object"}}
    result = proto._chat_tools_to_responses_tools([flat_tool])
    assert result == [flat_tool]
    assert result[0] is not flat_tool


def test_chat_tool_choice_to_responses_tool_choice():
    assert proto._chat_tool_choice_to_responses_tool_choice("auto") == "auto"
    assert proto._chat_tool_choice_to_responses_tool_choice("required") == "required"
    assert proto._chat_tool_choice_to_responses_tool_choice("none") == "none"

    nested = {"type": "function", "function": {"name": "fs_read"}}
    nested_copy = copy.deepcopy(nested)
    assert proto._chat_tool_choice_to_responses_tool_choice(nested) == {
        "type": "function",
        "name": "fs_read",
    }
    assert nested == nested_copy

    already_flat = {"type": "function", "name": "fs_read"}
    assert proto._chat_tool_choice_to_responses_tool_choice(already_flat) == already_flat


def test_chat_messages_to_responses_input_preserves_plain_and_translates_tool_turns():
    history = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Check README.md"},
        {
            "role": "assistant",
            "content": "Reading the file now.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "fs_read",
                        "arguments": '{"path": "README.md"}',
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "fs_list",
                        "arguments": {"path": "."},
                    },
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "# Hello"},
        {"role": "tool", "tool_call_id": "call_2", "content": ["a.py", "b.py"]},
    ]
    snapshot = copy.deepcopy(history)

    translated = proto._chat_messages_to_responses_input(history)

    assert history == snapshot
    assert translated == [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Check README.md"},
        {"role": "assistant", "content": "Reading the file now."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "fs_read",
            "arguments": '{"path": "README.md"}',
        },
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "fs_list",
            "arguments": '{"path": "."}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "# Hello"},
        {
            "type": "function_call_output",
            "call_id": "call_2",
            "output": '["a.py", "b.py"]',
        },
    ]


def test_chat_messages_to_responses_input_skips_empty_assistant_prose_before_calls():
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_only",
                    "type": "function",
                    "function": {"name": "fs_list", "arguments": "{}"},
                }
            ],
        }
    ]
    assert proto._chat_messages_to_responses_input(history) == [
        {
            "type": "function_call",
            "call_id": "call_only",
            "name": "fs_list",
            "arguments": "{}",
        }
    ]


# ---------------------------------------------------------------------------
# Task 2: Non-streaming normalization & streaming SSE translation
# ---------------------------------------------------------------------------


def test_normalize_openai_responses_payload_extracts_parallel_tool_calls_and_reasoning():
    response_data = {
        "id": "resp_123",
        "model": "gpt-5.6-sol",
        "status": "completed",
        "created_at": 1734780000,
        "output": [
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    {"type": "summary_text", "text": "Need to inspect two files."},
                ],
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Checking both files."}],
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_abc",
                "name": "fs_read",
                "arguments": '{"path": "a.py"}',
            },
            {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "call_def",
                "name": "fs_read",
                "arguments": '{"path": "b.py"}',
            },
        ],
        "usage": {
            "input_tokens": 500,
            "output_tokens": 80,
            "input_tokens_details": {"cached_tokens": 256},
        },
    }

    normalized = proto._normalize_openai_responses_payload(
        response_data, model="gpt-5.6-sol"
    )

    choice = normalized["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Checking both files."
    assert choice["message"]["reasoning_content"] == "Need to inspect two files."
    assert choice["message"]["tool_calls"] == [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "fs_read", "arguments": '{"path": "a.py"}'},
        },
        {
            "id": "call_def",
            "type": "function",
            "function": {"name": "fs_read", "arguments": '{"path": "b.py"}'},
        },
    ]
    assert normalized["usage"]["input_tokens_details"]["cached_tokens"] == 256


def test_normalize_openai_responses_payload_text_only_omits_tool_calls_and_reasoning():
    response_data = {
        "id": "resp_text",
        "model": "o3",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Done."}]}
        ],
    }

    normalized = proto._normalize_openai_responses_payload(response_data, model="o3")

    choice = normalized["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "Done."}


def test_responses_stream_translates_parallel_tool_calls_reasoning_and_no_dup_args(
    monkeypatch,
):
    ledger = Mock()
    monkeypatch.setattr(api, "_session_ledger", lambda: ledger)

    lines = [
        'data: {"type":"response.reasoning_summary_text.delta","delta":"Plan: "}',
        'data: {"type":"response.reasoning_summary_text.delta","delta":"read file."}',
        'data: {"type":"response.output_text.delta","delta":"Checking."}',
        (
            'data: {"type":"response.output_item.added","output_index":1,'
            '"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"fs_read","arguments":""}}'
        ),
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":1,"delta":"{\\"path\\": "}',
        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":1,"delta":"\\"a.py\\"}"}',
        'data: {"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":1,"arguments":"{\\"path\\": \\"a.py\\"}"}',
        (
            'data: {"type":"response.output_item.done","output_index":1,'
            '"item":{"id":"fc_1","type":"function_call","call_id":"call_1","name":"fs_read","arguments":"{\\"path\\": \\"a.py\\"}"}}'
        ),
        (
            'data: {"type":"response.output_item.added","output_index":2,'
            '"item":{"id":"fc_2","type":"function_call","call_id":"call_2","name":"fs_list","arguments":""}}'
        ),
        'data: {"type":"response.function_call_arguments.done","item_id":"fc_2","output_index":2,"arguments":"{}"}',
        (
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"usage":{"input_tokens":300,"output_tokens":40}}}'
        ),
    ]

    response = _streaming_ok_response(lines)
    raw_chunks = list(proto._responses_stream_to_chat_sse(response, model="o3"))
    assert raw_chunks[-1] == "data: [DONE]\n\n"
    response.close.assert_called_once()

    events = _parse_sse_chunks(raw_chunks)
    reasoning = "".join(
        e["choices"][0]["delta"].get("reasoning_content", "") for e in events
    )
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert reasoning == "Plan: read file."
    assert content == "Checking."

    # Reconstruct tool calls exactly the way ConsoleProviderGateway merges them.
    merged: dict[int, dict] = {}
    finish_reason = None
    for event in events:
        choice = event["choices"][0]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        for frag in choice.get("delta", {}).get("tool_calls") or []:
            idx = frag["index"]
            slot = merged.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if frag.get("id"):
                slot["id"] = frag["id"]
            fn = frag.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] = fn["name"]
            if isinstance(fn.get("arguments"), str):
                slot["function"]["arguments"] += fn["arguments"]

    assert finish_reason == "tool_calls"
    assert [merged[i] for i in sorted(merged)] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "fs_read", "arguments": '{"path": "a.py"}'},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "fs_list", "arguments": "{}"},
        },
    ]
    ledger.record_provider_payload.assert_called_once_with(
        {"input_tokens": 300, "output_tokens": 40}, provider="openai", model="o3"
    )


def test_responses_stream_completed_only_fallback_emits_tool_calls(monkeypatch):
    monkeypatch.setattr(api, "_session_ledger", lambda: Mock())
    lines = [
        (
            'data: {"type":"response.completed","response":{"status":"completed",'
            '"output":[{"type":"function_call","id":"fc_9","call_id":"call_9",'
            '"name":"fs_list","arguments":"{}"}]}}'
        )
    ]
    events = _parse_sse_chunks(
        list(proto._responses_stream_to_chat_sse(_streaming_ok_response(lines), model="o3"))
    )
    tool_deltas = [
        frag
        for e in events
        for frag in (e["choices"][0]["delta"].get("tool_calls") or [])
    ]
    assert tool_deltas == [
        {
            "index": 0,
            "id": "call_9",
            "type": "function",
            "function": {"name": "fs_list", "arguments": "{}"},
        }
    ]
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_responses_stream_incomplete_sets_length_finish_reason(monkeypatch):
    monkeypatch.setattr(api, "_session_ledger", lambda: Mock())
    lines = [
        'data: {"type":"response.output_text.delta","delta":"partial"}',
        'data: {"type":"response.incomplete","response":{"status":"incomplete","usage":{"input_tokens":10,"output_tokens":5}}}',
    ]
    events = _parse_sse_chunks(
        list(proto._responses_stream_to_chat_sse(_streaming_ok_response(lines), model="o3"))
    )
    assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_responses_stream_generator_exit_closes_without_yielding_done(monkeypatch):
    monkeypatch.setattr(api, "_session_ledger", lambda: Mock())
    response = _streaming_ok_response(
        [
            'data: {"type":"response.output_text.delta","delta":"first"}',
            'data: {"type":"response.output_text.delta","delta":"second"}',
        ]
    )
    gen = proto._responses_stream_to_chat_sse(response, model="o3")
    first = next(gen)
    assert "first" in first
    gen.close()
    response.close.assert_called_once()


# ---------------------------------------------------------------------------
# Task 3: End-to-end chat_with_openai wiring on /responses
# ---------------------------------------------------------------------------


@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("streaming", [False, True])
def test_chat_with_openai_responses_end_to_end_native_tool_loop(
    monkeypatch, streaming
):
    captured: list[dict] = []

    def fake_post(self, url, *, headers=None, json=None, stream=False, timeout=None):
        captured.append({"url": url, "json": copy.deepcopy(json), "stream": stream})
        if len(captured) == 1:
            if stream:
                return _streaming_ok_response(
                    [
                        (
                            'data: {"type":"response.output_item.added","output_index":0,'
                            '"item":{"id":"fc_1","type":"function_call","call_id":"call_r1",'
                            '"name":"fs_read","arguments":""}}'
                        ),
                        'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\\"path\\":\\"README.md\\"}"}',
                        'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":100,"output_tokens":20}}}',
                    ]
                )
            resp = Mock()
            resp.status_code = 200
            resp.raise_for_status = Mock()
            resp.json.return_value = {
                "id": "resp_round1",
                "model": "gpt-5.6-sol",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_r1",
                        "name": "fs_read",
                        "arguments": '{"path":"README.md"}',
                    }
                ],
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }
            return resp

        if stream:
            return _streaming_ok_response(
                [
                    'data: {"type":"response.output_text.delta","delta":"README says hi."}',
                    'data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":140,"output_tokens":12}}}',
                ]
            )
        resp = Mock()
        resp.status_code = 200
        resp.raise_for_status = Mock()
        resp.json.return_value = {
            "id": "resp_round2",
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "README says hi."}],
                }
            ],
            "usage": {"input_tokens": 140, "output_tokens": 12},
        }
        return resp

    monkeypatch.setattr(requests.Session, "post", fake_post)
    monkeypatch.setattr(
        api,
        "load_settings",
        lambda: {"openai_api": {"api_base_url": "https://api.openai.test/v1"}},
    )
    monkeypatch.setattr(api, "_session_ledger", Mock())

    round1 = api.chat_with_openai(
        input_data=[{"role": "user", "content": "Read README.md"}],
        api_key="sk-test",
        model="gpt-5.6-sol",
        streaming=streaming,
        reasoning_effort="medium",
        tools=_CHAT_TOOLS,
        tool_choice={"type": "function", "function": {"name": "fs_read"}},
    )
    if streaming:
        r1_events = _parse_sse_chunks(list(round1))
        assert r1_events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    else:
        assert round1["choices"][0]["finish_reason"] == "tool_calls"
        assert round1["choices"][0]["message"]["tool_calls"][0]["id"] == "call_r1"

    assert captured[0]["url"] == "https://api.openai.test/v1/responses"
    assert captured[0]["json"]["tools"][0]["name"] == "fs_read"
    assert "function" not in captured[0]["json"]["tools"][0]
    assert captured[0]["json"]["tool_choice"] == {"type": "function", "name": "fs_read"}

    # Round 2: feed canonical assistant tool_calls + tool result back in
    round2_history = [
        {"role": "user", "content": "Read README.md"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_r1",
                    "type": "function",
                    "function": {
                        "name": "fs_read",
                        "arguments": '{"path":"README.md"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_r1", "content": "Hi from README"},
    ]
    round2 = api.chat_with_openai(
        input_data=round2_history,
        api_key="sk-test",
        model="gpt-5.6-sol",
        streaming=streaming,
        reasoning_effort="medium",
        tools=_CHAT_TOOLS,
    )
    if streaming:
        r2_events = _parse_sse_chunks(list(round2))
        assert "".join(
            e["choices"][0]["delta"].get("content", "") for e in r2_events
        ) == "README says hi."
        assert r2_events[-1]["choices"][0]["finish_reason"] == "stop"
    else:
        assert round2["choices"][0]["message"]["content"] == "README says hi."
        assert round2["choices"][0]["finish_reason"] == "stop"

    assert captured[1]["json"]["input"] == [
        {"role": "user", "content": "Read README.md"},
        {
            "type": "function_call",
            "call_id": "call_r1",
            "name": "fs_read",
            "arguments": '{"path":"README.md"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_r1",
            "output": "Hi from README",
        },
    ]


def test_responses_stream_normalizes_failed_cancelled_and_error_events(monkeypatch):
    ledger = Mock()
    monkeypatch.setattr(api, "_session_ledger", lambda: ledger)

    lines = [
        "data: {not-valid-json",
        'data: {"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"upstream boom"}}}',
        'data: {"type":"response.cancelled","response":{"status":"cancelled"}}',
    ]
    response = _streaming_ok_response(lines)
    raw_chunks = list(proto._responses_stream_to_chat_sse(response, model="o3"))
    assert raw_chunks[-1] == "data: [DONE]\n\n"
    events = _parse_sse_chunks(raw_chunks)
    assert events[0]["error"]["code"] == "server_error"
    assert "upstream boom" in events[0]["error"]["message"]
    assert events[1]["error"]["type"] == "response.cancelled"


def test_responses_input_strips_anthropic_thinking_and_reasoning_on_plain_turns():
    history = [
        {"role": "user", "content": "Compare approaches"},
        {
            "role": "assistant",
            "content": "Here is my answer.",
            "reasoning_content": "private thoughts",
            "anthropic_thinking_blocks": [
                {"type": "thinking", "thinking": "private thoughts", "signature": "sig_abc"}
            ],
        },
        {"role": "user", "content": "Follow up"},
    ]
    items = proto._chat_messages_to_responses_input(history)
    assert items[1] == {"role": "assistant", "content": "Here is my answer."}
    assert "anthropic_thinking_blocks" not in items[1]
    assert "reasoning_content" not in items[1]
