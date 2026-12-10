---
id: TASK-46106
title: 'test_destination_shells: tools-hub tests'' exit shape, a vacuous Schedules assert, and a stale bootstrap_profile docstring'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - tests
dependencies:
  - TASK-46101
  - TASK-44965
references:
  - Tests/UI/test_destination_shells.py
  - Tests/UI/app_factory.py
  - Tests/conftest.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The burn-down's reviews found three test-hygiene gaps. All three exist on dev today, and the burn-down does not fix them: TASK-44963, TASK-44965 and TASK-46101 leave them as they are.
- The seven other `_ToolsPaneHarness` tests leave run_test while the hub's load may still be mounting. TASK-44965 fixed that shape for one test, with a settle helper on its branch. None of the seven failed in TASK-44965's 40 `-n 8` runs, so this fix is preventive.
- test_schedules_empty_state_reads_as_live_queue_with_recovery_path asserts `disabled is True` with nothing before it that waits for the load. The asserts are even read after run_test exits, and the button is already disabled before the load runs.
- app_factory.py's docstring (~100-102) says bootstrap_profile is only for tests that neither save config nor assign into app.app_config. TASK-36478's restore (Tests/conftest.py `_restore_bootstrap_profile_config`, ~1455-1470) made both safe: it writes the config bytes back and drops config.py's caches after each bootstrap_profile test.

Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each tools-hub test settles the hub before leaving run_test, or the notes show why one need not
- [ ] #2 The empty-state assert waits for the load and still fails when the button enables (named mutation)
- [ ] #3 The app_factory docstring states the TASK-36478 restore for both saved config and in-place app.app_config edits
<!-- AC:END -->
