---
id: TASK-46630
title: Find why the Watchlists Runs Inspector sometimes never shows a selected run
status: To Do
assignee: []
created_date: '2026-12-13 08:30'
labels:
  - watchlists
  - flaky-test
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_watchlists_inspector.py::test_selecting_run_updates_inspector_actions` opens the Runs section, selects a run with `RunsPane.select_run_by_id`, and expects the Inspector to show the run's actions (`#inspector-stage-console-button`). It waits with bare `pilot.pause()` calls. That kind of wait is not bounded by time (see TASK-46080), so the test fails intermittently.

The selection may also be lost outright, which would be a product race and not only a test one. TASK-46250's Linux runs (Ubuntu container, Python 3.12.3, 2026-12-13) found:
- the test failed 3 times in 8 runs on that branch and 0 in 7 on dev;
- in a probe that waited up to 40 pauses on dev `cad94fb818`, one run in six never showed the actions at all;
- focus was on the navigation bar throughout, so the sidebar focus change in TASK-46250 never ran.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of a selected run's actions not appearing is known: a test-only race, or a product race in which the selection is lost
- [ ] #2 If it is a product race, selecting a run always shows its actions, proven by a test that fails before the fix
- [ ] #3 The test waits for the actions with a time-bounded wait, and passes 20 runs in a row under load
<!-- AC:END -->
