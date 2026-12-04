---
id: TASK-44081
title: Report interrupted Cohere streams as incomplete replies
status: Done
created_date: 2026-12-02 16:43
priority: high
references:
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- tldw_chatbook/Chat/Chat_Functions.py
- tldw_chatbook/Chat/console_provider_gateway.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CON-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A streamed Cohere reply emits text and then its HTTP read fails or ends before Cohere's message-end. The partial answer looks finished. An agent can treat an interrupted response as its final answer; the gateway records a complete exchange.

Reached through ConsoleProviderGateway.stream_chat → _stream_generic_chat → chat_api_call → chat_with_cohere. Affected code is chat_with_cohere.stream_generator_cohere_sse (LLM_API_Calls.py:3267,3292).

Evidence (measured). Offline production gateway plus production Cohere adapter with a controlled requests.Session.post. One POST/one close apiece: explicit message-end, premature EOF, and a real requests.exceptions.ChunkedEncodingError after the first text all yielded ['first'] with normal completion (console-stream-probe.py). The handler logs exceptions at 3267–3274 and generates [DONE] at 3292–3293. The gateway sets completed on normal exhaustion at 6759 and closes the exchange at 6805.

Smallest improvement. Turn a read failure or premature EOF into a provider stream error. Use the existing terminal event as the success signal and retain partial text on the failed row. Small adapter and regression-test change.

Related work. Searched active, Done, archived and draft records for chat_with_cohere, stream_properly_closed, ChunkedEncodingError, Cohere interrupted/truncated/error-message-end and partial completion. TASK-32805.1 covers Stop/close and TASK-32805.2 covers usage; neither covers interrupted reply success.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A text delta followed by a connection error or premature EOF produces a failed/interrupted Console result, keeps available text and records no successful terminal exchange.
- [x] #2 A genuine message-end still completes once, releases its response and does not repeat the provider request.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise the real Console gateway with a Cohere text delta followed by message-end, EOF, or an interrupted read. Preserve the delta and surface an interrupted result through the existing provider error contract.

ADR required: no
ADR path: backlog/decisions/211-ephemeral-provider-failure-presentation.md and backlog/decisions/222-provider-http-session-reuse.md
Reason: Restore existing failure-presentation, request-privacy and response-lifetime contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Propagated premature EOF and failed Cohere reads as provider errors. A Console gateway test verifies that the real capture keeps its partial text, records an error, sends one request and closes once. A genuine message-end still completes normally. Targeted provider, transport and logging checks passed. Existing ADRs 211 and 222 apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
