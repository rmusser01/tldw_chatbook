---
id: TASK-78303
title: Separate Console dispatch and terminal settlement
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78302
- TASK-36951.3
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_agent_reply.py
- Tests/Chat/test_console_dispatch_recovery.py
- Tests/Chat/test_console_refused_stream_retry.py
- Tests/Chat/test_console_send_diagnostics.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/345-console-run-hooks.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Dispatch currently coordinates provider calls, Stop, partial output and queue release in one submission path. Give each attempt one terminal disposition and keep the reply on its original branch. Keep branch and tab fixes on PRs #4662 and #4688 with their current owners.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78302, TASK-36951.3. Dispatch consumes the durable outcome and the immutable agent request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Direct and agent sends use the accepted attempt identity. Recording tests compare frozen messages, tool selection, model, origin and initial call counts with the base.
- [ ] #2 Streaming, non-streaming fallback, refusal, partial-output failure and cancellation each settle once. No uncertain external call is replayed automatically.
- [ ] #3 A late completion following tab change, navigation or a branch fork never modifies the new composer. Queue, hook and lease cleanup execute once on every exit.
- [ ] #4 The public send matrix and diagnostics pass. Compare input-to-echo and first-reply samples on equivalent base and head runs and record any changed delay.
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
