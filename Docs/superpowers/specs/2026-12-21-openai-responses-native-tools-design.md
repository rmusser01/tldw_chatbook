# OpenAI Responses API Native Tool Calling Design (`TASK-48301`)

**Date:** 2026-12-21  
**Task:** [TASK-48301](../../../backlog/tasks/task-48301%20-%20Implement-OpenAI-Responses-API-native-tool-calling-and-streaming-function-calls.md)  
**ADR:** [ADR-425](../../../backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md)  
**Authoritative modules:** `tldw_chatbook/LLM_Calls/openai_protocol.py`, `tldw_chatbook/LLM_Calls/LLM_API_Calls.py`

## Problem

`chat_with_openai` routes reasoning requests (GPT-5.x with reasoning effort, o3/o4-mini, GPT-6-luna with reasoning effort != `none`, or any request setting `reasoning_summary` or `verbosity`) to OpenAI's `/responses` endpoint. Currently:

1. `payload["tools"]` sends nested Chat Completions function definitions (`{"type": "function", "function": {...}}`) instead of flat Responses function definitions (`{"type": "function", "name": ..., "parameters": ...}`).
2. `payload["tool_choice"]` sends nested `{"type": "function", "function": {"name": ...}}` instead of flat `{"type": "function", "name": ...}`.
3. `payload["input"]` sends Chat Completions `assistant` messages with `tool_calls` and `role="tool"` messages instead of Responses `function_call` and `function_call_output` items.
4. `_normalize_openai_responses_payload` only calls `_extract_openai_responses_text` and hardcodes `finish_reason="stop"` on completed responses—dropping every `function_call` item and reasoning summary.
5. `_responses_stream_to_chat_sse` only handles `response.output_text.delta`, `response.completed`, and `error`—silently discarding `response.output_item.added`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.output_item.done`, and `response.reasoning_summary_text.delta`.

As a result, OpenAI reasoning models cannot execute native Console agent tool loops.

## Architecture & Wire Contract

All Responses protocol translation lives in `tldw_chatbook/LLM_Calls/openai_protocol.py` as pure, side-effect-free helpers (never mutating caller containers), called by `chat_with_openai` in `LLM_API_Calls.py` only when `use_responses_api` is `True`.

### 1. Request Translation

- **`_chat_tools_to_responses_tools(tools: list[Any]) -> list[Any]`**
  - Canonical nested `{"type": "function", "function": {"name": ..., "description": ..., "parameters": ..., "strict": ...}}` converts to flat `{"type": "function", "name": ..., ...}` preserving only present optional fields (`description`, `parameters`, `strict`).
  - Already-flat function tools or non-function Responses tools (e.g., `{"type": "web_search"}`) are shallow-copied unchanged.
- **`_chat_tool_choice_to_responses_tool_choice(tool_choice: Any) -> Any`**
  - Strings (`"auto"`, `"none"`, `"required"`) pass through verbatim.
  - Nested `{"type": "function", "function": {"name": name}}` converts to flat `{"type": "function", "name": name}`.
  - Other mappings are shallow-copied unchanged.
- **`_chat_messages_to_responses_input(api_messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]`**
  - Plain messages (`role` in `system`/`developer`/`user`/`assistant` without `tool_calls`) preserve their exact dict shape so existing text-only Responses callers and tests remain byte-identical.
  - `assistant` messages with non-empty `tool_calls`:
    1. If `content` has non-empty text, emit `{"role": "assistant", "content": content}` first.
    2. For each valid call (`function.name` non-empty), emit `{"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments_str}` (serializing dict arguments via `json.dumps`, defaulting absent arguments to `"{}"`).
  - `role == "tool"` messages emit `{"type": "function_call_output", "call_id": tool_call_id, "output": output_str}` (serializing non-string output cleanly).

### 2. Non-Streaming Normalization

`_normalize_openai_responses_payload(response_data, *, model)`:
- Extracts text via `_extract_openai_responses_text`.
- Extracts `function_call` items from `response_data.get("output", [])` into canonical OpenAI Chat `tool_calls`:
  `{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments_str}}`
  where `call_id = item.get("call_id") or item.get("id") or f"call_{idx}"`.
- Extracts reasoning summary text from `type == "reasoning"` output items (`summary[].text` where `type == "summary_text"`) into `message["reasoning_content"]` when non-empty.
- Omits `tool_calls` from `message` when empty; includes `tool_calls` and sets `finish_reason = "tool_calls"` when calls are present and `status in {None, "completed"}`.

### 3. Streaming Translation

`_responses_stream_to_chat_sse(response, *, model)`:
- Preserves explicit UTF-8 byte decoding (TASK-38589), `response.close()` in `finally`, and `data: [DONE]\n\n` outside `finally` (`GeneratorExit` safety).
- Maps Responses SSE events to canonical Chat Completions SSE chunks consumed by `ConsoleProviderGateway`:
  - `response.output_text.delta` → `choices[0].delta = {"content": delta}`
  - `response.reasoning_summary_text.delta` → `choices[0].delta = {"reasoning_content": delta}`
  - `response.output_item.added` (`item.type == "function_call"`) → allocates compact 0-based `tool_idx` keyed by `item.id` and `output_index`, marks `has_tool_calls = True`, emits `choices[0].delta = {"tool_calls": [{"index": tool_idx, "id": call_id, "type": "function", "function": {"name": name, "arguments": initial_args}}]}`
  - `response.function_call_arguments.delta` → looks up `tool_idx` by `item_id` (falling back to `output_index`), marks `args_streamed[tool_idx] = True`, emits `choices[0].delta = {"tool_calls": [{"index": tool_idx, "function": {"arguments": delta}}]}`
  - `response.function_call_arguments.done` / `response.output_item.done` → if arguments were not already streamed via deltas (or the item was never announced by `output_item.added`), emits the complete call/arguments chunk without duplicating streamed deltas.
  - `response.completed` / `response.incomplete` → emits any unannounced `function_call` items from `event["response"]["output"]` (minimal-stream fallback), records usage via `_owner._session_ledger().record_provider_payload(completed_usage, provider="openai", model=model)`, and emits terminal chunk with `finish_reason = "tool_calls"` (when `has_tool_calls` and completed), `"length"` (when incomplete), or `"stop"`.
  - `response.failed` / `error` → yields error SSE payload.

## Global Constraints

- Python >= 3.12; Ruff ratchet (`Tests/lint/ruff_gate.py`) and Mypy ratchet (`Tests/lint/mypy_gate.py`) must remain green.
- Chat Completions path (including GPT-5.6 and `gpt-6-luna` `effort=none`) must remain byte-identical.
- Never mutate caller-supplied `tools`, `tool_choice`, or `input_data` containers.
- Keep `data: [DONE]\n\n` outside `finally` so Console Stop (`GeneratorExit`) closes the transport cleanly without yielding.
- Update `Docs/Architecture/llm-providers.md` in the same change.
