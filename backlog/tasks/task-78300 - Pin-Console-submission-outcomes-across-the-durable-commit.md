---
id: TASK-78300
title: Pin Console submission outcomes across the durable commit
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: high
references:
- tldw_chatbook/Chat/console_chat_controller.py
- tldw_chatbook/Chat/console_turn_preparation.py
- Tests/Chat/test_console_send_gate_queue_race.py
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
The 2,289-line submission method has 186 conditional statements. A move can change who owns an input after Stop or navigation even when a normal send passes. This task establishes the behavior contract only.

Roadmap section 2B at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.

Use deterministic fake providers and a scratch profile. Coordinate PRs #4633, #4645, #4661 and #4662 for the specific existing behavior fixes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A recording provider and controlled barriers drive the real submission entry point before commit, immediately after it and after the first chunk. No case relies on a sleep.
- [ ] #2 Pre-commit refusal and Stop show no committed assistant reply or provider call. The original draft revision, staged evidence and queue or compaction hold have the observed disposition for each origin.
- [ ] #3 Post-commit interruption leaves one accepted turn. Reopen, retry and a late branch change preserve reply ownership, submission hooks and one final disposition per lease.
- [ ] #4 Direct and agent runs exercise applicable cases. A disabled acceptance check and a deliberate second dispatch each make a named assertion fail. Record existing defects separately, including TASK-33621.72.
- [ ] #5 The targeted matrix passes against an unchanged production path. Existing assertions from the first-send, held-message and postcommit fixes are reused where available.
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
