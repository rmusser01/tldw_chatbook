---
id: TASK-44963
title: 'Schedules failed-run retry control flakes on dev'
status: To Do
assignee: []
created_date: '2026-12-03 16:26'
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
- [ ] #1 The test waits for the retry control's state with a bounded poll before asserting, and passes alone in 30 of 30 runs
- [ ] #2 A Schedules failed run enables its retry control in the same refresh as its status, or the task notes record the refresh between them
<!-- AC:END -->
