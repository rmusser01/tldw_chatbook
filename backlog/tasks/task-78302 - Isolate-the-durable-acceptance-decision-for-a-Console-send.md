---
id: TASK-78302
title: Isolate the durable acceptance decision for a Console send
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78301
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_chat_store.py
- Tests/Chat/test_console_chat_store_atomic_promotion.py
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
A failure on either side of the database commit requires different cleanup. Make the durable result unambiguous to the calling coordinator.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78301. The admission result fixes the point at which an attempt may commit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 There is one observable acceptance decision per attempt. Existing controller and store operations retain authority for committing and rolling back.
- [ ] #2 A failure injected before commit leaves no durable exchange, no provider contact and the correct staged inputs available. Retrying accepts the original input once.
- [ ] #3 A failure injected after commit retains exactly one exchange and the appropriate recovery record after reopen. Pre-commit rollback cannot run on that result.
- [ ] #4 Real SQLite tests prove both outcomes through the submission path, including the queue disposition. No schema, acceptance timing or hook semantics change.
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
