---
id: TASK-44141
title: Preserve Google's safety-refusal reason for direct nonstreaming callers
status: Done
created_date: 2026-12-02 16:49
priority: medium
references:
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- tldw_chatbook/Provider_Contract/__init__.py
- tldw_chatbook/Chat/Chat_Functions.py
- tldw_chatbook/Chat/document_generator.py
- tldw_chatbook/UI/Library_Modules/library_media_controller.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CON-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

The Google provider returns HTTP 400 with a safety-block message on a normal request. The provider's explanation gets replaced with a Python constructor diagnostic for direct dispatcher callers. The request cannot be fixed by changing an argument on the user's machine.

Reached through DocumentGenerator._call_llm and LibraryMediaController._dispatch_library_media_analysis → chat_api_call → chat_with_google. Affected code is chat_with_google HTTP-400 handler (LLM_API_Calls.py:4327); ChatProviderError.__init__ (Provider_Contract/__init__.py:136).

Evidence (measured). console-direct-google.py: one mocked HTTP POST per case. A Google response saying the prompt was blocked produced TypeError at the handler and ChatBadRequestError(400), 'Configuration/Parameter Error for google: ChatProviderError.__init__() got an unexpected keyword argument …', at the public dispatcher. A plain 400 preserved its actual detail. console-provider-errors.py independently confirmed ConsoleGateway reconstructs the wire reason from exception context and does show it.

Smallest improvement. Raise the existing typed 400 error using supported fields and the provider's bounded, policy-appropriate reason. Small change at one constructor call.

Related work. No matches for is_content_filter, Content blocked by API, Google/Gemini safety 400 and blocked-prompt variants across active/Done, archived and draft records. TASK-42529 is an OpenAI streaming rate-limit classifier; TASK-33621.26 covers invalid automatic-work tool definitions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A synthetic Google HTTP 400 safety-block response produces a typed 400 with an intelligible safety refusal at both adapter and dispatcher, without any Python constructor diagnostic.
- [x] #2 Ordinary bad requests and requests under the sensitive logging policy keep their existing classifications, safe copy and single-POST behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise both the Google adapter and direct dispatcher using blocked and ordinary HTTP 400 responses. Preserve the policy-approved message and the typed bad-request contract.

ADR required: no
ADR path: backlog/decisions/211-ephemeral-provider-failure-presentation.md and backlog/decisions/222-provider-http-session-reuse.md
Reason: Restore existing failure-presentation, request-privacy and response-lifetime contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Google safety refusals now use ChatBadRequestError with the bounded non-sensitive reason. Tests exercise direct adapter and dispatcher calls, ordinary errors and sensitive errors, all with a single POST. Targeted provider, transport and logging checks passed. Existing ADRs 211 and 222 apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
