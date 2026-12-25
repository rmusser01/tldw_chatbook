---
id: TASK-48668
title: A late Workflows panel update during removal closes the app
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-24 21:50'
updated_date: '2026-12-24 21:50'
labels:
  - ui
  - workflows
  - bug
dependencies:
  - TASK-41501
priority: medium
references:
  - tldw_chatbook/UI/Workflows_Modules/console_context.py
  - Tests/UI/test_screen_navigation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console region of the Workflows tab reads its status on a worker thread and then updates its labels. If the app exits, the user leaves the tab, or the region is removed at that moment, the labels are already gone and the update raises `NoMatches: No nodes match '#workflows-run-status'`. That failed worker closes the app.

It also makes `test_overlapping_navigate_requests_complete_in_fifo_order`, which gates pull requests, fail at random on a loaded machine. TASK-41501 fixed the same problem for the Workflows and Schedules screens, but not for the panels inside Workflows. Found while testing TASK-48530.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Console-region update that lands while the region, its screen or the app is going away is dropped without raising
- [ ] #2 The other Workflows panels with the same gap drop late updates too
- [ ] #3 A quick test covers all three ways of leaving and fails without the fix
- [ ] #4 The two TASK-41501 removal tests and the overlapping-requests test pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a small app test that sends an update on every event-loop step through exit, `switch_screen` and `remove()`; confirm it fails on dev.
2. Move the check TASK-41501 added to `WorkflowsScreen` into a function the panels can share, and use it in `apply_context`.
3. Check every other thread or deferred update in `Workflows_Modules`; fix only those with the same cause.
4. Run the navigation and Workflows tests, then preflight.
<!-- SECTION:PLAN:END -->
