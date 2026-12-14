---
id: TASK-44664
title: Close an acquired local SSE response when stopped before its first read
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
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:374-385'
  - 'tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:409-469'
  - 'tldw_chatbook/Chat/console_provider_gateway.py:6889-6900'
  - 'tldw_chatbook/Chat/console_provider_gateway.py:7130-7135'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-10 (P2) on dev f6f6e6c5a4.

Local chat acquires an HTTP response eagerly and returns a generator whose finally closes the response only after iteration begins. A gateway Stop can call close before the first next. A recording response saw zero closes on that path, one on normal exhaustion, and one from the hosted response-owning iterator in the equivalent early-close case.

Source evidence

- tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py:374-385,409-469
- tldw_chatbook/Chat/console_provider_gateway.py:6889-6900,7130-7135

Existing work checked

TASK-32805.1 fixed yield-in-finally during iteration. TASK-38609 covers gateway cancellation and assumes stream close works.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Closing the returned stream before its first read releases the acquired response exactly once and keeps the shared session usable.
- [x] #2 Cancellation after the POST returns and before first read is covered through the gateway.
- [x] #3 Mid-stream cancellation, errors and normal exhaustion retain correct cleanup.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/LLM_Calls/LLM_API_Calls_Local.py and add or run the focused regression before modifying production code.
2. Closing the returned stream before its first read releases the acquired response exactly once and keeps the shared session usable.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Mid-stream cancellation, errors and normal exhaustion retain correct cleanup.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
239 local provider and gateway tests passed. Real dispatch reached the canonical URLs, and Stop closed the acquired response before first read, during active reads and on exhaustion. [Implementation PR #3952](https://github.com/rmusser01/tldw_chatbook/pull/3952).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/LLM_Calls/test_local_chat_streaming.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
