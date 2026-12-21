---
id: TASK-48302
title: 'Preserve Anthropic signed thinking blocks across multi-turn tool calls'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-1
  - providers
  - anthropic
dependencies: []
references:
  - backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
  - backlog/decisions/063-hosted-provider-wire-and-durable-tool-continuation.md
  - tldw_chatbook/LLM_Calls/LLM_API_Calls.py
  - tldw_chatbook/Chat/console_provider_gateway.py
  - tldw_chatbook/Provider_Contract/thinking_blocks.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Capture Anthropic `thinking` (with cryptographic `signature`) and `redacted_thinking` content blocks during streaming and non-streaming tool turns, replay them verbatim before `tool_use` blocks on subsequent Anthropic rounds, and strip them cleanly on cross-provider switches (Claude <-> DeepSeek <-> ChatGPT).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Anthropic streaming (`content_block_start`/`content_block_delta` `thinking_delta` + `signature_delta` + `redacted_thinking`) and non-streaming responses capture ordered signed thinking and redacted_thinking blocks without losing signature bytes.
- [ ] #2 `chat_with_anthropic` replays retained `thinking` (with `signature`) and `redacted_thinking` blocks in exact original order before `text` and `tool_use` blocks on assistant tool-call turns within the same Anthropic tool loop.
- [ ] #3 Signed thinking and redacted_thinking blocks stay out of visible assistant prose, FTS indexes, logs, and error strings, and are omitted cleanly when a conversation switches mid-session to OpenAI or DeepSeek.
- [ ] #4 Existing Anthropic 4-breakpoint `cache_control` placement, 1-hour TTL header handling, and degrade-retry behavior remain intact with thinking blocks present.
- [ ] #5 Unit and loopback-HTTP tests prove multi-round Claude Extended/Adaptive Thinking tool loops (including `redacted_thinking`, parallel `tool_use`, and mid-session provider switch) succeed cleanly.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/425-tldw-server-local-agent-llm-gateway-and-oauth-lifecycle.md
Reason: Amends ADR-063 provider-private thinking/continuation semantics to cover Anthropic signed thinking blocks.
<!-- SECTION:PLAN:END -->
