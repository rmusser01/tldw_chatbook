---
id: TASK-46118
title: 'test_destination_shells Library mount loses under -n 8 on dev'
status: To Do
assignee: []
created_date: '2026-12-10 20:00'
labels:
  - tests
dependencies: []
references:
  - Tests/UI/test_destination_shells.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_primary_destination_wrappers_mount[library…] lost 1 of 30 whole-file -n 8 runs on dev (TASK-44965's loops, 2026-12-10); TASK-46101 saw 0 of 42 with its repairs, which is weak evidence against a 1-in-30 rate, and no cause was established. It exists on dev today; the burn-down does not fix it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; TASK-46101's review; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The failure is reproduced (or forced) and its cause named in the notes with the run evidence
- [ ] #2 The fix holds in 30 consecutive whole-file -n 8 runs with the load recorded
<!-- AC:END -->
