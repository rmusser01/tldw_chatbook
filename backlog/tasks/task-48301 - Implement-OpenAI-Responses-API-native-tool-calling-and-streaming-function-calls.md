---
id: TASK-48301
title: 'Implement OpenAI Responses API native tool calling and streaming function calls'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 12:20'
labels:
  - harness-200dev
  - gate-1
  - providers
  - openai
dependencies: []
references:
  - backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
  - tldw_chatbook/LLM_Calls/openai_protocol.py
  - tldw_chatbook/LLM_Calls/LLM_API_Calls.py
  - tldw_chatbook/Chat/console_provider_gateway.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete native function-tool calling on OpenAI's `/responses` wire path so reasoning-capable OpenAI/ChatGPT models (GPT-5.x, o3, o4-mini, GPT-6-luna with reasoning effort enabled) execute multi-turn Console agent tool loops instead of dropping tool calls in text-only normalization.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Nested Chat Completions function tool schemas translate cleanly to flat Responses API tool definitions (`type`, `name`, `description`, `parameters`, `strict`) and `tool_choice` values without mutating caller dicts.
- [x] #2 Assistant `tool_calls` and `role="tool"` history messages translate into Responses `function_call` and `function_call_output` input items preserving exact `call_id` pairing across multi-turn agent loops.
- [x] #3 Non-streaming `_normalize_openai_responses_payload` extracts `function_call` output items alongside text, sets `finish_reason="tool_calls"` when calls are present, and preserves disjoint token/cache usage.
- [x] #4 Streaming `_responses_stream_to_chat_sse` translates `response.output_item.added`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.output_item.done`, and `response.reasoning_summary_text.delta` into canonical Chat SSE tool-call/reasoning deltas and final `finish_reason="tool_calls"` with usage recording.
- [x] #5 Unit and loopback-HTTP integration tests verify multi-round native tool loops (text + single call, parallel calls, malformed/error events, consumer cancel cleanup) on `/responses` without regressing Chat Completions or GPT-5.6/Luna `effort=none` routing.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
Reason: Completes the OpenAI Responses provider-wire contract for native tool loops and reasoning continuations.

Spec: `Docs/superpowers/specs/2026-12-21-openai-responses-native-tools-design.md`
Plan: `Docs/superpowers/plans/2026-12-21-openai-responses-native-tools.md`
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented full OpenAI Responses API native tool calling in `tldw_chatbook/LLM_Calls/openai_protocol.py` and wired it into `chat_with_openai` (`tldw_chatbook/LLM_Calls/LLM_API_Calls.py`):
- Pure non-mutating translators `_chat_tools_to_responses_tools`, `_chat_tool_choice_to_responses_tool_choice`, and `_chat_messages_to_responses_input`.
- Non-streaming `_normalize_openai_responses_payload` extracts `function_call` items (`finish_reason="tool_calls"`) and `reasoning` summaries (`reasoning_content`) while keeping text-only shapes identical.
- Streaming `_responses_stream_to_chat_sse` translates `response.output_item.added`, `response.function_call_arguments.{delta,done}`, `response.output_item.done`, `response.reasoning_summary_text.delta`, and `response.{completed,incomplete}` with delta deduplication, minimal-stream fallback, and `GeneratorExit` close safety.
- Updated `Docs/Architecture/llm-providers.md`.
<!-- SECTION:NOTES:END -->
