---
id: TASK-44659
title: Send standalone local chat requests to the admitted canonical endpoint
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - providers
dependencies: []
references:
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:110-140'
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:182'
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:289-300'
  - tldw_chatbook/Provider_Contract/provider_endpoint_contract.py
documentation:
  - Docs/Development/codebase-audit.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-05 (P1) on dev f6f6e6c5a4.

The shared standalone/OpenAI-compatible transport validates the configured endpoint with the provider contract and then builds the POST target independently from the raw string. A recording Session showed an admitted bare local host produced a scheme-less target and a mounted models URL produced a path with a second v1 suffix. The shared route affects local and Custom adapters outside Console.

Source evidence

- tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:110-140,182,289-300
- tldw_chatbook/Provider_Contract/provider_endpoint_contract.py

Existing work checked

TASK-41131 covers refusal, TASK-367 covers discovery and TASK-39042 covers Console settings.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared local and Custom dispatch actually posts to the contract's canonical chat URL for accepted bare hosts, complete endpoints and mounted roots or model URLs.
- [x] #2 Endpoint refusal continues to occur before any POST and route-owning providers keep their documented wire paths.
- [x] #3 Tests assert actual request URLs at the transport boundary through normal dispatch.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/343-console-custom-endpoint-registry.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py and add or run the focused regression before modifying production code.
2. Shared local and Custom dispatch actually posts to the contract's canonical chat URL for accepted bare hosts, complete endpoints and mounted roots or model URLs.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Tests assert actual request URLs at the transport boundary through normal dispatch.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
239 local provider and gateway tests passed. Real dispatch reached the canonical URLs, and Stop closed the acquired response before first read, during active reads and on exhaustion. [Implementation PR #3952](https://github.com/rmusser01/tldw_chatbook/pull/3952).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/LLM_Calls/test_local_chat_streaming.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
