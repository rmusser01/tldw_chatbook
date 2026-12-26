---
id: TASK-49470
title: Repair out-of-date scheduling tests
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 01:50'
labels:
  - tests
  - scheduling
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 30 scheduling tests fail every time on `dev`. They were found while verifying TASK-49037. A PR that changes one of these files gets a red required check for a reason it did not cause, and the tests protect nothing while they fail. For each one it must first be settled whether the test is out of date or the app is wrong.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of each listed failure is recorded, and each is shown to be the test and not the app
- [ ] #2 `test_schedules_marks_legend.py`, `test_schedules_new_button.py`, `test_schedules_sync_surface.py` and `test_schedules_disabled_state.py` pass
- [ ] #3 `test_scheduler_heartbeat.py` and `test_task_run_ledger.py` pass without listing the scheduler loop's private state by hand
- [ ] #4 The two listed tests in `test_schedules_unified_list.py` and the static content test in `test_schedules_workbench.py` pass
- [ ] #5 No assertion is weakened, and the staleness tests fail when the behaviour they guard is removed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the failures on `dev` and trace each to its cause.
2. Repair the test, or report it if the app is wrong.
3. Break the guarded behaviour temporarily to show the repaired tests notice.
4. Run the affected files alone and on top of PR 4460, which adds the profile mark to two of them.
<!-- SECTION:PLAN:END -->
