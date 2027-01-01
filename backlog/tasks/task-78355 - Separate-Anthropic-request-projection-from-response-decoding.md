---
id: TASK-78355
title: Separate Anthropic request projection from response decoding
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6c
- providers
priority: medium
references:
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- Tests/Chat/test_anthropic_streaming_usage.py
- Tests/LLM_Calls/test_anthropic_subscription.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/179-generic-hosted-provider-engine-and-preset-registry.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Anthropic handler combines provider-specific payload mapping and incremental response decoding. Preserve dispatch, callback order and error semantics while making both sides independently testable.

Roadmap section 6C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Existing handler registration and public signature are unchanged. Recorded requests preserve system placement, model parameters, optional tools and thinking fields under the same provider settings.
- [ ] #2 Offline event fixtures cover split text, interleaved tool arguments, usage updates, terminal events, provider errors and truncated input. Decoding yields the same ordered outputs and usage once.
- [ ] #3 The non-streaming path and stream cancellation preserve their existing return and cleanup contracts. No fallback repeats a partially consumed request.
- [ ] #4 Both projection and decoding are directly testable, and a recording transport proves the public handler uses them. No live key, network or provider contract change is required.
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
