---
id: TASK-44142
title: Remove streamed Cohere reply text from sensitive DEBUG logging
status: Done
created_date: 2026-12-02 16:49
priority: high
references:
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- tldw_chatbook/Chat/console_provider_gateway.py
- tldw_chatbook/Utils/sensitive_llm_logging.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CON-06 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A sensitive streamed Cohere call completes (or closes after text) while DEBUG diagnostics are enabled. A local debug sink can retain the start of a private assistant answer. The adapter additionally keeps every output fragment and joins the full reply merely to create a 100-character preview, even when DEBUG is disabled.

Reached through ConsoleProviderGateway._stream_generic_chat.worker enters sensitive_llm_request for automatic work → chat_api_call → chat_with_cohere. Affected code is chat_with_cohere.stream_generator_cohere_sse (LLM_API_Calls.py:3095,3159,3281).

Evidence (measured). console-provider-errors.py consumed the production dispatcher/adapter inside sensitive_llm_request() using a synthetic answer and one mocked POST. The unique answer marker appeared in one DEBUG record, the terminal 'Total text' preview. Tests/Chat/test_sensitive_llm_logging.py:503 exercises only streaming=False. Default file logging is INFO; this is a DEBUG-sink exposure.

Smallest improvement. Replace the fragment list and joined preview with a scalar fragment count, which satisfies the retained status diagnostic. Small localized change.

Related work. Searched Cohere reply/output/DEBUG/metadata-only, accumulated_text_for_log, sensitive_llm_request and test filenames across tasks/archive/drafts. TASK-41708 isolated DNS in the existing nonstream tests; TASK-2118 handles Hugging Face tool schemas and TASK-2119 exception traceback locals.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Sensitive streaming replies finish and stop normally without any output text or synthetic marker in captured DEBUG logs.
- [x] #2 A multi-chunk stream still renders its entire reply and reports fragment count, with no retained list used only for logging.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Capture a sensitive multi-fragment reply through the public dispatcher, including early Stop. Track fragment count without retaining reply content for diagnostics.

ADR required: no
ADR path: backlog/decisions/211-ephemeral-provider-failure-presentation.md and backlog/decisions/222-provider-http-session-reuse.md
Reason: Restore existing failure-presentation, request-privacy and response-lifetime contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Removed reply accumulation and replaced output previews with fragment counts. Sensitive multi-chunk completion and Stop tests capture DEBUG logs, retain the delivered content and verify no answer marker is logged. The checked diagnostic inventory was updated for the reviewed provider owner. Targeted provider, transport and logging checks passed. Existing ADRs 211 and 222 apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
