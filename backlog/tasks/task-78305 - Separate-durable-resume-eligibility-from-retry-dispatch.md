---
id: TASK-78305
title: Separate durable resume eligibility from retry dispatch
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78302
- TASK-78304
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_chat_store.py
- Tests/Chat/test_console_dispatch_recovery_relaunch.py
- Tests/Chat/test_console_close_during_durable_postcommit.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/345-console-run-hooks.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 1,048-line durable resume path couples recovery admission to effects. A restarted app must distinguish an unstarted dispatch from one whose outcome is unknown.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78302, TASK-78304. Retry needs both the durable outcome and the read-only eligibility decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The eligibility result can be exercised directly for missing, already claimed, disposed, previously contacted and recoverable attempts without a provider call.
- [ ] #2 The actual resume entry uses that result and the existing serialized claim. Duplicate Retry presses, cancellation and restart produce at most one authorized dispatch for the same action.
- [ ] #3 Reopen tests compare user and assistant IDs, trace evidence, provider-call counts and queue status. Unknown contact never becomes a claim of no contact.
- [ ] #4 A negative control bypassing the eligibility decision fails a production-path test. The initial-send behavior remains unchanged.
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
