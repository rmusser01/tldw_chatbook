# Anthropic Signed Thinking Replay Design (`TASK-48302`)

**Date:** 2026-12-21  
**Task:** [TASK-48302](../../../backlog/tasks/task-48302%20-%20Preserve-Anthropic-signed-thinking-blocks-across-multi-turn-tool-calls.md)  
**ADR:** [ADR-425](../../../backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md)  
**Authoritative modules:** `tldw_chatbook/LLM_Calls/anthropic_thinking.py`, `tldw_chatbook/LLM_Calls/LLM_API_Calls.py`, `tldw_chatbook/Chat/console_provider_gateway.py`

## Problem

Anthropic's Messages API requires that when Extended or Adaptive Thinking is active during a multi-turn tool-use loop, every `assistant` turn carrying `tool_use` blocks must echo back its unmodified `thinking` blocks (including their cryptographic `signature`) and `redacted_thinking` blocks (including `data`) in exact original order before `text` and `tool_use` blocks. Today `chat_with_anthropic`:
1. Ignores `thinking` / `redacted_thinking` blocks in `content_block_start` / `content_block_delta` (`thinking_delta`, `signature_delta`) during streaming and in non-streaming `response_data["content"]`.
2. Rebuilds assistant `tool_calls` turns with `text` + `tool_use` blocks only, causing Anthropic HTTP 400 rejections on round 2 of thinking-enabled tool loops.

## Design

Mirror Chatbook's established provider-private round-trip mechanism (`google_thought_signature`, `cohere_tool_plan`) via a dedicated pure module `tldw_chatbook/LLM_Calls/anthropic_thinking.py`:

1. **Private carrier key:** `ANTHROPIC_THINKING_BLOCKS_KEY = "anthropic_thinking_blocks"`, added to `_PRESERVED_FRAGMENT_EXTRAS` in `Chat/console_provider_gateway.py` (surviving `_ToolCallAccumulator` merges and excluded from visible prose/bug-report projections).
2. **Streaming capture (`AnthropicStreamThinkingTracker`):**
   - `on_block_start(index, block)`: records `thinking` (`thinking`, `signature`) and `redacted_thinking` (`data`) blocks in block-index order; returns any initial `thinking` text as a `reasoning_content` SSE delta (never `redacted_thinking.data`).
   - `on_block_delta(index, delta)`: appends `thinking_delta.thinking` (returning it as `reasoning_content` SSE delta) and `signature_delta.signature` (private, never emitted as prose).
   - `attach_to_first_tool_fragment(fragment)`: attaches a validated copy of accumulated signed `thinking` (requiring non-empty `signature`) and `redacted_thinking` (requiring non-empty `data`) blocks onto the first `tool_use` fragment (`position == 0`).
3. **Non-streaming capture (`extract_anthropic_thinking_blocks`):**
   - Extracts ordered valid `thinking` (with `signature`) and `redacted_thinking` (with `data`) blocks from `response_data["content"]`.
   - Attaches them onto `message_payload["anthropic_thinking_blocks"]` (and onto `tool_call_entries[0]["anthropic_thinking_blocks"]` when tool calls exist) and optionally populates `message_payload["reasoning_content"]` from visible `thinking` blocks only.
4. **Request replay (`replay_anthropic_thinking_blocks`):**
   - In `chat_with_anthropic`, reads `msg.get("anthropic_thinking_blocks")` or falls back to the first `tool_calls` entry carrying `"anthropic_thinking_blocks"` (matching `cohere_tool_plan`), validates strict schema (`type=="thinking"` with str `thinking` + non-empty str `signature`, or `type=="redacted_thinking"` with non-empty str `data`), and prepends them verbatim before `text` and `tool_use` blocks.
   - Existing 4-breakpoint `cache_control` placement and degrade-retry remain untouched (`_without_cache_control` preserves thinking blocks intact).
5. **Cross-provider hygiene (`strip_anthropic_thinking_extras`):**
   - OpenAI (both Chat Completions and Responses) and DeepSeek strip `anthropic_thinking_blocks` from message dicts and nested `tool_calls` entries before sending, so switching Claude → OpenAI or Claude → DeepSeek mid-conversation never leaks Anthropic-private keys.
