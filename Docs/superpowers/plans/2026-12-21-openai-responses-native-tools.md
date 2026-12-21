# OpenAI Responses API Native Tool Calling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable end-to-end native function tool calling (request translation, non-streaming normalization, streaming SSE deltas, and reasoning summary forwarding) on OpenAI's `/responses` wire path (`TASK-48301`).

**Architecture:** Implement pure Responses request/response/stream translators in `tldw_chatbook/LLM_Calls/openai_protocol.py` and wire them into the `use_responses_api` branches of `chat_with_openai` in `tldw_chatbook/LLM_Calls/LLM_API_Calls.py`, leaving Chat Completions byte-identical.

**Tech Stack:** Python 3.12, `requests`, `pytest`, `ConsoleProviderGateway` OpenAI SSE accumulator.

**Spec:** [2026-12-21-openai-responses-native-tools-design.md](../specs/2026-12-21-openai-responses-native-tools-design.md)

## Global Constraints

- ADR required: yes — [ADR-425](../../../backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md)
- Never mutate caller-owned `tools`, `tool_choice`, or `input_data` dicts/lists.
- Preserve exact existing Chat Completions and text-only Responses payload/response shapes.
- Keep `data: [DONE]\n\n` outside `finally` so `GeneratorExit` closes the HTTP response without yielding.
- Keep `Tests/lint/ruff_gate.py`, `Tests/lint/mypy_gate.py`, and existing OpenAI tests green.

---

### Task 1: Pure Request Translators in `openai_protocol.py`

**Files:**
- Modify: `tldw_chatbook/LLM_Calls/openai_protocol.py`
- Test: `Tests/LLM_Calls/test_openai_responses_native_tools.py`

**Interfaces:**
- Produces:
  - `_chat_tools_to_responses_tools(tools: list[Any]) -> list[Any]`
  - `_chat_tool_choice_to_responses_tool_choice(tool_choice: Any) -> Any`
  - `_chat_messages_to_responses_input(api_messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]`

- [ ] **Step 1: Write failing unit tests for request translation**
  Cover: nested Chat function tools -> flat Responses tools (preserving `strict` and non-function tools, zero input mutation); `tool_choice` string + nested function -> flat function; plain text history unchanged; assistant `tool_calls` (+ optional text) -> `function_call` items; `role="tool"` -> `function_call_output` items preserving exact `call_id`.
- [ ] **Step 2: Run targeted pytest to confirm red**
  Run: `.venv/bin/pytest --noconftest Tests/LLM_Calls/test_openai_responses_native_tools.py -v`
- [ ] **Step 3: Implement the three pure request translators in `openai_protocol.py`**
- [ ] **Step 4: Re-run pytest to confirm green**

### Task 2: Non-Streaming Normalization & Streaming SSE Tool/Reasoning Translation

**Files:**
- Modify: `tldw_chatbook/LLM_Calls/openai_protocol.py`
- Test: `Tests/LLM_Calls/test_openai_responses_native_tools.py`

**Interfaces:**
- Consumes: `_extract_openai_responses_text`
- Produces:
  - `_extract_openai_responses_tool_calls(response_data: Mapping[str, Any]) -> list[dict[str, Any]]`
  - `_extract_openai_responses_reasoning_summary(response_data: Mapping[str, Any]) -> str`
  - Updated `_normalize_openai_responses_payload(response_data, *, model)`
  - Updated `_responses_stream_to_chat_sse(response, *, model)`

- [ ] **Step 1: Write failing tests for non-streaming and streaming tool calls + reasoning summaries**
  Cover: single call, parallel calls, text + calls, reasoning summary extraction, streaming `output_item.added` + chunked `function_call_arguments.delta` + `output_item.done` (no duplicate args), streaming `done`-only fallback without deltas, `completed`-only fallback, `response.incomplete` -> `finish_reason="length"`, `response.reasoning_summary_text.delta` -> `reasoning_content`, `GeneratorExit` close safety, and verification through `ConsoleProviderGateway`'s OpenAI tool-call accumulator.
- [ ] **Step 2: Run targeted pytest to confirm red**
- [ ] **Step 3: Implement non-streaming & streaming support in `openai_protocol.py`**
- [ ] **Step 4: Re-run pytest to confirm green**

### Task 3: Wire `chat_with_openai`, Regression Verification & Architecture Doc Update

**Files:**
- Modify: `tldw_chatbook/LLM_Calls/LLM_API_Calls.py` (`chat_with_openai` `use_responses_api` payload assembly)
- Modify: `Docs/Architecture/llm-providers.md` (replace the old "OpenAI Responses limitation" text-only paragraph with the implemented native-tool contract)
- Modify: `backlog/tasks/task-48301 - Implement-OpenAI-Responses-API-native-tool-calling-and-streaming-function-calls.md` (check off ACs & add implementation notes)
- Test: `Tests/LLM_Calls/test_openai_responses_native_tools.py`, `Tests/Chat/test_openai_reasoning_sampling_params.py`, `Tests/Chat/test_openai_streaming_usage.py`

- [ ] **Step 1: Write failing end-to-end `chat_with_openai` multi-round `/responses` tool-loop tests (both `streaming=False` and `streaming=True`)**
- [ ] **Step 2: Wire `_chat_messages_to_responses_input`, `_chat_tools_to_responses_tools`, and `_chat_tool_choice_to_responses_tool_choice` into `chat_with_openai`**
- [ ] **Step 3: Update `Docs/Architecture/llm-providers.md` and `TASK-48301`**
- [ ] **Step 4: Run targeted pytest suites + `Tests/lint/ruff_gate.py` + `Tests/lint/mypy_gate.py` and verify zero regressions**
