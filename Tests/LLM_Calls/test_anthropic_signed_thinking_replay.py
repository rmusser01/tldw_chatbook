"""Tests for Anthropic signed thinking block replay across tool loops (TASK-48302, ADR-425)."""

from __future__ import annotations

import copy
import json
from unittest.mock import Mock, patch

from tldw_chatbook.Chat.console_provider_gateway import _ToolCallAccumulator
from tldw_chatbook.LLM_Calls import LLM_API_Calls as api
from tldw_chatbook.LLM_Calls import anthropic_thinking as ath
from tldw_chatbook.LLM_Calls import openai_protocol as openai_proto


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "fs_read",
            "description": "Read a workspace file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _anthropic_sse_response(events: list[dict]) -> Mock:
    lines: list[bytes] = []
    for ev in events:
        lines.append(f"event: {ev['type']}".encode("utf-8"))
        lines.append(f"data: {json.dumps(ev)}".encode("utf-8"))
        lines.append(b"")
    resp = Mock()
    resp.status_code = 200
    resp.raise_for_status = Mock()
    resp.iter_lines = Mock(return_value=iter(lines))
    resp.close = Mock()
    return resp


def _parse_sse(chunks: list[str]) -> list[dict]:
    out: list[dict] = []
    for chunk in chunks:
        line = chunk.strip()
        if not line or line == "data: [DONE]":
            continue
        if line.startswith("data:"):
            out.append(json.loads(line.removeprefix("data:").strip()))
    return out


def test_extract_anthropic_thinking_blocks_preserves_order_and_redacted():
    raw_content = [
        {"type": "thinking", "thinking": "Step 1: inspect file", "signature": "sig_aaa"},
        {"type": "redacted_thinking", "data": "opaque_ciphertext_xyz"},
        {"type": "thinking", "thinking": "unsigned junk", "signature": ""},
        {"type": "text", "text": "Reading now."},
        {"type": "tool_use", "id": "tu_1", "name": "fs_read", "input": {"path": "a.py"}},
    ]

    blocks = ath.extract_anthropic_thinking_blocks(raw_content)

    assert blocks == [
        {"type": "thinking", "thinking": "Step 1: inspect file", "signature": "sig_aaa"},
        {"type": "redacted_thinking", "data": "opaque_ciphertext_xyz"},
    ]
    assert ath.extract_anthropic_thinking_text(blocks) == "Step 1: inspect file"
    assert "opaque_ciphertext_xyz" not in ath.extract_anthropic_thinking_text(blocks)


def test_stream_tracker_accumulates_thinking_signature_and_redacted_blocks():
    tracker = ath.AnthropicStreamThinkingTracker()

    assert tracker.on_block_start(0, {"type": "thinking", "thinking": "", "signature": ""}) == ""
    assert tracker.on_block_delta(0, {"type": "thinking_delta", "thinking": "Check "}) == "Check "
    assert tracker.on_block_delta(0, {"type": "thinking_delta", "thinking": "a.py"}) == "a.py"
    assert tracker.on_block_delta(0, {"type": "signature_delta", "signature": "sig_part1_"}) == ""
    assert tracker.on_block_delta(0, {"type": "signature_delta", "signature": "part2"}) == ""
    assert (
        tracker.on_block_start(
            1, {"type": "redacted_thinking", "data": "secret_redacted_blob"}
        )
        == ""
    )

    fragment = {
        "index": 0,
        "id": "tu_1",
        "type": "function",
        "function": {"name": "fs_read", "arguments": ""},
    }
    tracker.attach_to_first_tool_fragment(fragment)

    assert fragment[ath.ANTHROPIC_THINKING_BLOCKS_KEY] == [
        {"type": "thinking", "thinking": "Check a.py", "signature": "sig_part1_part2"},
        {"type": "redacted_thinking", "data": "secret_redacted_blob"},
    ]


def test_streaming_anthropic_thinking_survives_gateway_accumulator_and_replays(
    monkeypatch,
):
    captured_payloads: list[dict] = []

    stream_events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 50}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Need to read README."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig_valid_123"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "redacted_thinking",
                "data": "redacted_payload_999",
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "text_delta", "text": "Reading README."},
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "content_block_start",
            "index": 3,
            "content_block": {"type": "tool_use", "id": "tu_r1", "name": "fs_read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 3,
            "delta": {"type": "input_json_delta", "partial_json": '{"path":"README.md"}'},
        },
        {"type": "content_block_stop", "index": 3},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 35},
        },
        {"type": "message_stop"},
    ]

    round2_events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 90}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "All set."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 8},
        },
        {"type": "message_stop"},
    ]

    def fake_post(self, url, *, headers=None, json=None, stream=False, timeout=None, allow_redirects=False):
        captured_payloads.append(copy.deepcopy(json))
        if len(captured_payloads) == 1:
            return _anthropic_sse_response(stream_events)
        return _anthropic_sse_response(round2_events)

    monkeypatch.setattr(api, "_session_ledger", Mock())
    with patch("requests.Session.post", fake_post):
        gen1 = api.chat_with_anthropic(
            input_data=[{"role": "user", "content": "Inspect README.md"}],
            api_key="sk-ant-test",
            model="claude-sonnet-4-6",
            streaming=True,
            tools=_TOOLS,
            thinking_effort="medium",
        )
        chunks1 = list(gen1)

    events1 = _parse_sse(chunks1)
    # Visible prose must NEVER include signature or redacted_thinking ciphertext
    visible_text = "".join(
        e["choices"][0].get("delta", {}).get("content", "")
        for e in events1
        if e.get("choices")
    )
    reasoning_text = "".join(
        e["choices"][0].get("delta", {}).get("reasoning_content", "")
        for e in events1
        if e.get("choices")
    )
    assert visible_text == "Reading README."
    assert reasoning_text == "Need to read README."
    assert "sig_valid_123" not in visible_text
    assert "redacted_payload_999" not in visible_text
    assert "redacted_payload_999" not in reasoning_text

    # Reassemble through real ConsoleProviderGateway _ToolCallAccumulator
    acc = _ToolCallAccumulator()
    for ev in events1:
        acc.feed_payload(ev)
    calls = acc.calls()
    assert len(calls) == 1
    assert calls[0][ath.ANTHROPIC_THINKING_BLOCKS_KEY] == [
        {"type": "thinking", "thinking": "Need to read README.", "signature": "sig_valid_123"},
        {"type": "redacted_thinking", "data": "redacted_payload_999"},
    ]

    # Round 2: feed accumulated assistant turn + tool result back to chat_with_anthropic
    round2_history = [
        {"role": "user", "content": "Inspect README.md"},
        {
            "role": "assistant",
            "content": visible_text,
            "tool_calls": list(calls),
        },
        {"role": "tool", "tool_call_id": "tu_r1", "content": "# Project README"},
    ]
    with patch("requests.Session.post", fake_post):
        gen2 = api.chat_with_anthropic(
            input_data=round2_history,
            api_key="sk-ant-test",
            model="claude-sonnet-4-6",
            streaming=True,
            tools=_TOOLS,
            thinking_effort="medium",
        )
        list(gen2)

    replayed_assistant = captured_payloads[1]["messages"][1]
    assert replayed_assistant["role"] == "assistant"
    assert replayed_assistant["content"] == [
        {"type": "thinking", "thinking": "Need to read README.", "signature": "sig_valid_123"},
        {"type": "redacted_thinking", "data": "redacted_payload_999"},
        {"type": "text", "text": "Reading README."},
        {"type": "tool_use", "id": "tu_r1", "name": "fs_read", "input": {"path": "README.md"}},
    ]


def test_non_streaming_anthropic_preserves_and_replays_signed_thinking(monkeypatch):
    captured_payloads: list[dict] = []

    def fake_post(self, url, *, headers=None, json=None, stream=False, timeout=None, allow_redirects=False):
        captured_payloads.append(copy.deepcopy(json))
        resp = Mock()
        resp.status_code = 200
        resp.raise_for_status = Mock()
        if len(captured_payloads) == 1:
            resp.json.return_value = {
                "id": "msg_1",
                "model": "claude-sonnet-4-6",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "thinking", "thinking": "Plan step", "signature": "sig_ns_1"},
                    {"type": "tool_use", "id": "tu_ns_1", "name": "fs_read", "input": {"path": "x.py"}},
                ],
                "usage": {"input_tokens": 20, "output_tokens": 15},
            }
        else:
            resp.json.return_value = {
                "id": "msg_2",
                "model": "claude-sonnet-4-6",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Done."}],
                "usage": {"input_tokens": 40, "output_tokens": 5},
            }
        return resp

    monkeypatch.setattr(api, "_session_ledger", Mock())
    with patch("requests.Session.post", fake_post):
        r1 = api.chat_with_anthropic(
            input_data=[{"role": "user", "content": "Read x.py"}],
            api_key="sk-ant-test",
            model="claude-sonnet-4-6",
            streaming=False,
            tools=_TOOLS,
            thinking_effort="medium",
        )
        msg1 = r1["choices"][0]["message"]
        assert msg1["reasoning_content"] == "Plan step"
        assert msg1[ath.ANTHROPIC_THINKING_BLOCKS_KEY] == [
            {"type": "thinking", "thinking": "Plan step", "signature": "sig_ns_1"}
        ]
        assert msg1["tool_calls"][0][ath.ANTHROPIC_THINKING_BLOCKS_KEY] == [
            {"type": "thinking", "thinking": "Plan step", "signature": "sig_ns_1"}
        ]

        api.chat_with_anthropic(
            input_data=[
                {"role": "user", "content": "Read x.py"},
                msg1,
                {"role": "tool", "tool_call_id": "tu_ns_1", "content": "print(1)"},
            ],
            api_key="sk-ant-test",
            model="claude-sonnet-4-6",
            streaming=False,
            tools=_TOOLS,
            thinking_effort="medium",
        )

    assert captured_payloads[1]["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "Plan step", "signature": "sig_ns_1"},
        {"type": "tool_use", "id": "tu_ns_1", "name": "fs_read", "input": {"path": "x.py"}},
    ]


def test_cross_provider_switch_strips_anthropic_thinking_extras_from_openai_and_deepseek():
    history = [
        {"role": "user", "content": "Read a.py"},
        {
            "role": "assistant",
            "content": "Checking.",
            ath.ANTHROPIC_THINKING_BLOCKS_KEY: [
                {"type": "thinking", "thinking": "Secret", "signature": "sig_x"}
            ],
            "tool_calls": [
                {
                    "id": "tu_1",
                    "type": "function",
                    "function": {"name": "fs_read", "arguments": '{"path":"a.py"}'},
                    ath.ANTHROPIC_THINKING_BLOCKS_KEY: [
                        {"type": "thinking", "thinking": "Secret", "signature": "sig_x"}
                    ],
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tu_1", "content": "ok"},
    ]
    snapshot = copy.deepcopy(history)

    # OpenAI Responses input strips all private keys
    resp_input = openai_proto._chat_messages_to_responses_input(history)
    assert ath.ANTHROPIC_THINKING_BLOCKS_KEY not in json.dumps(resp_input)

    # Shared cross-provider sanitizer strips message & tool_call extras cleanly
    cleaned = ath.strip_anthropic_thinking_extras(history)
    assert history == snapshot
    assert ath.ANTHROPIC_THINKING_BLOCKS_KEY not in json.dumps(cleaned)
    assert cleaned[1]["tool_calls"][0]["id"] == "tu_1"


def test_anthropic_streaming_interleaved_thinking_after_first_tool_use_survives_round_2(
    monkeypatch,
):
    from tldw_chatbook.Chat.console_provider_gateway import (
        _ToolCallAccumulator,
        _structured_local_thinking,
    )

    stream_events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 50}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "First thought."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig_1"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "tu_1", "name": "fs_read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path":"a.py"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "thinking_delta", "thinking": "Second interleaved thought."},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "signature_delta", "signature": "sig_2"},
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "content_block_start",
            "index": 3,
            "content_block": {"type": "tool_use", "id": "tu_2", "name": "fs_read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 3,
            "delta": {"type": "input_json_delta", "partial_json": '{"path":"b.py"}'},
        },
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    ]

    monkeypatch.setattr(api, "_session_ledger", Mock())
    with patch("requests.Session.post", return_value=_anthropic_sse_response(stream_events)):
        chunks = list(
            api.chat_with_anthropic(
                input_data=[{"role": "user", "content": "Read both"}],
                api_key="sk-ant-test",
                model="claude-sonnet-4-6",
                streaming=True,
                tools=_TOOLS,
                thinking_effort="medium",
            )
        )

    events = _parse_sse(chunks)
    acc = _ToolCallAccumulator()
    for ev in events:
        acc.feed_payload(ev)
    calls = acc.calls()
    assert len(calls) == 2
    assert calls[0][ath.ANTHROPIC_THINKING_BLOCKS_KEY] == [
        {"type": "thinking", "thinking": "First thought.", "signature": "sig_1"},
        {"type": "thinking", "thinking": "Second interleaved thought.", "signature": "sig_2"},
    ]

    # Verify cloud reasoning_content deltas are accepted by _structured_local_thinking
    for prov, mdl in (
        ("anthropic", "claude-sonnet-4-6"),
        ("openai", "o3"),
        ("tldw_server", "anthropic/claude-sonnet-4-6"),
    ):
        delta = _structured_local_thinking(
            {"choices": [{"delta": {"reasoning_content": "step 1"}}]},
            provider=prov,
            model=mdl,
            protocol="openai_chat",
        )
        assert delta is not None
        assert delta.text == "step 1"
