---
id: TASK-56911
title: Console rail width tests stop at start-up and expect an open Workspaces section
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 23:55'
updated_date: '2026-12-28 23:55'
labels:
  - console
  - tests
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
All 7 tests in `Tests/UI/test_console_rail_width_budget.py` fail on dev before they reach the Console, so nothing checks that the left rail's rows and buttons fit. Found while working on PR 4580.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The file passes on its own, with no helper plugin
- [x] #2 The cause of each failure is known, and is shown to be the test or the app
- [x] #3 The row width checks still fail when a Workspaces row does not fit
- [x] #4 No test in the file passes because it looks for something that never existed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add the missing `bootstrap_profile` marker.
2. Find why the Workspace label has no size, and fix the test or the app accordingly.
3. Break a width on purpose to show the checks still catch it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only the tests were wrong; no app code changed.

- **Start-up:** the file lacked the `bootstrap_profile` marker, so every test stopped with `raw_source_selection_changed`.
- **Rows with no size:** Workspaces has started closed on purpose since TASK-23193, and a closed section has no geometry. The row test now opens it with the shared helper. Opening it rebuilds the tray, so the test waits until every widget it measures stays laid out.
- **Wrong tray:** Switch, New and RAG were checked against the Conversations tray. They are now checked against their own.
- **Two weak tests:** the summary test would have passed with no conversation selected, and now expects the title alone. The retired-groups test looked for ids the app never had; it now uses the real ones, and waits for the Chats group first so a wrong id cannot pass.

**Checked by breaking the app on purpose:** a wider Switch button, a wider label column, a RAG button pushed right, a " - Chats" suffix and a returned "starred" group each fail the matching test. Unbroken, all 7 pass in 3 of 3 runs, with no helper plugin.
<!-- SECTION:NOTES:END -->
