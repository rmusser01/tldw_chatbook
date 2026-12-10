---
id: TASK-46113
title: 'Roleplay quit-guard tests fail at setup under load on dev'
status: To Do
assignee: []
created_date: '2026-12-11 00:30'
labels:
  - roleplay
  - tests
dependencies: []
references:
  - Tests/UI/test_roleplay_quit_guard.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_roleplay_quit_guard.py, run whole and plain on dev 9fc2b5ae5b at load 20-25 on a 14-core machine, failed 7 of its 9 tests (2026-12-10; .worktrees/.b3-fu/inv/dev-qg.log), and 5 of 9 on Roleplay frame B3's head (b3-qg.log). The burn-down's b5 run saw the same tests time out at setup under load on both trees, and `vanished[recovery]` pass 1 of 3 on each. The file pins Roleplay's Ctrl+Q guard (TASK-33622.14), so a load-sensitive setup hides whether the guard still holds. It exists on dev today; the B3 follow-up burn-down does not fix it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The setup failure's cause is named in the notes with the run evidence that shows it
- [ ] #2 The file passes whole, plain, in 10 of 10 runs alone and under -n 4, with the load recorded
- [ ] #3 Each test still fails when the guard it pins is removed (named mutation per guard branch)
<!-- AC:END -->
