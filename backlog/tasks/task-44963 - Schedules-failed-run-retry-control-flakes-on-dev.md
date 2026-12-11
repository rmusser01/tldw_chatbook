---
id: TASK-44963
title: 'Schedules failed-run retry control flakes on dev'
status: Done
assignee: []
created_date: '2026-12-03 16:26'
updated_date: '2026-12-11 09:05'
labels:
  - tests
  - bug
dependencies: []
references:
  - Tests/UI/test_destination_shells.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_destination_shells.py::test_schedules_failed_run_exposes_consistent_retry_control_state fails alone on dev d7bab8ee25 in 1 of 10 runs (0 of 5, then 1 of 5; 2026-11-29): `follow_button.disabled is False` reads the control before its enable lands. It exists on dev today; Roleplay frame B3 does not touch Schedules and does not fix it. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test waits for the retry control's state with a bounded poll before asserting, and passes alone in 30 of 30 runs
- [x] #2 A Schedules failed run enables its retry control in the same refresh as its status, or the task notes record the refresh between them
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the follow control from compose to enable (compose, mount, the `load_tasks` worker, the active-work adapter); the file must run on the bootstrap profile for the test to run at all.
2. Measure the pre-fix rate: each Schedules follow test alone 30 times, the file whole serial, and under -n 8.
3. Force the race with a 1 s adapter delay (red), add a wall-clock-bounded poll on `not follow_button.disabled` in both Schedules follow tests (green), and check that a control that never enables fails by name.
4. AC#2: probe the order of the status write and the enable; leave the product alone if they land together, else record the refresh between them.
5. Post-fix loops (alone 30 of 30 each, -n 8), then the gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only fix. The race is in the test, exists on dev today, and this change fixes it: `#schedules-follow-in-console` composes disabled (`task_detail.py`), the old test asserted as soon as `_wait_for_selector` found it, and the enable lands only at the end of the mount's `load_tasks` worker. Both Schedules follow tests (`test_schedules_failed_run_exposes_consistent_retry_control_state`, `test_schedules_pending_run_uses_shared_approval_status_taxonomy`) now wait for `not follow_button.disabled` with the file's `_wait_until` helper (10 s wall-clock bound, TASK-41127) before the unchanged assert. The tests run at all only with the file's `bootstrap_profile` marker from TASK-46101, earlier in this branch; on dev the file has no marker and both tests fail at the profile read (RecoveryRequired, TASK-36381). Product code unchanged. Evidence: `.worktrees/.b3-fu/d2/` (`m44963-*.log`, `loop-pre44963-*`, `loop-post44963-*`).

**AC#2: status and enable land in one call; the refresh between them is the mount's load.** Schedules paints no failed-run status at all since #707 (8a9ce5cf9c) retired `Status: failed` and `#schedules-retry-run`; the "retry control" this test pins is Follow in Console. `_apply_console_context` (`schedules_workbench.py`) stores the item, status included, and enables the button (`_update_follow_button_state` -> `set_follow_available` in `task_detail.py`) in one synchronous call, so the product needs no change. The chain from compose to enable: compose (disabled) -> `on_mount` -> `_request_tasks_refresh` -> exclusive `load_tasks` worker (`list_tasks`, queue definitions, `_build_rows` off-thread, `_render_table`) -> `_refresh_console_context` -> the adapter's `build_dashboard_input` -> `_apply_console_context` -> enabled. Probe with the adapter delayed 1 s: selector found at 0.058 s (not loaded, disabled), apply exit at 1.030 s (loaded, enabled).

**AC#1 evidence.** RED: with the adapter delayed 1 s, the unfixed test fails every time at the follow assert (`assert True is False`); GREEN: 2 passed with the poll. A control that never enables (`console_available=False`) fails by name at 10 s. Pre-fix the failure did not reproduce alone (0 of 60 runs, 30 per test); it showed whole-file (serial 1 of 1 for the pending-run test; -n 8 1 of 10 for each test), so the flake needs the file's load more than machine load. Post-fix: alone 30 of 30 for each test (load 30-115); 0 failures in 30 whole-file -n 8 runs. Those loops ran on dev 2fc70869d4 with the marker; the branch was then rebased onto TASK-46101's repair with these two hunks unchanged, and that stack passed the file whole serial 10 of 10 (TASK-46101's notes).

**Gates.** No ratchet or census change from this task.
<!-- SECTION:NOTES:END -->
