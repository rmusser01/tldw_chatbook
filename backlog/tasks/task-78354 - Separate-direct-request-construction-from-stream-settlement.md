---
id: TASK-78354
title: Separate direct request construction from stream settlement
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78303
labels:
- refactor-2026-12-31
- phase-6c
- console
priority: medium
references:
- tldw_chatbook/Chat/console_streaming_request.py
- Tests/Chat/test_console_refused_stream_retry.py
- Tests/Chat/test_console_variant_stream.py
- Tests/UI/test_console_streaming_fence_parity.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The direct chat call mixes request shaping with streaming callbacks and recovery. Isolate stream completion so failed or partial responses preserve their existing semantics.

Roadmap section 6C at dev 8a51e84cb6. Requires TASK-78303. Keep stream retirement aligned with the extracted dispatch lifecycle.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Recording tests compare the exact message sequence, options, tool metadata and provider selection passed to the direct provider before and after extraction.
- [ ] #2 Streaming success, a pre-output refusal, a mid-stream disconnect, empty completion and an explicit non-streaming request retain their text, usage and error classification.
- [ ] #3 Cancellation closes the active stream once. Partial output cannot be duplicated or silently replayed through the fallback. An old callback cannot edit the new reply.
- [ ] #4 Direct settlement can be exercised without the provider SDK. A real Console route and the existing parity tests prove it is used. PR #3326 retains keep-alive filtering work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
