---
id: TASK-78301
title: Separate draft admission from Console submission
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78300
- TASK-36947.4
- TASK-36951.2
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_turn_preparation.py
- tldw_chatbook/Chat/console_library_preparation.py
- Tests/Chat/test_console_turn_preparation.py
- Tests/Chat/test_console_compaction_ask_hold.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/345-console-run-hooks.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Validation, hook refusals, configuration and evidence preparation share the send method with durable writes. Isolate the pre-commit decision so a held send can resume without repeating side effects. Coordinate the existing approval, queued-message and first-send fixes, including PRs #4645 and #4661.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78300, TASK-36947.4, TASK-36951.2. The outcome matrix, service host and compaction state must be stable before changing admission.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Submission delegates admission and preparation to a directly testable owner that reports ready, paused or refused through existing transition types. Its tests need neither a screen nor a write to history.
- [ ] #2 Manual, queued and voice inputs preserve origin, revision, configuration identity and hook order. A rejected or stale attempt cannot consume someone else's staged input.
- [ ] #3 Resuming a compaction or Library hold performs no duplicate hook, history append or dispatch. A changed service still refuses the held attempt.
- [ ] #4 The transition matrix passes via the public entry. Reuse the configuration and history owners of TASK-34563.9 and TASK-34563.16 without changing their capture or worker contracts.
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
