---
id: TASK-56601
title: Views stay partly blank when a second action cancels a redraw
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-29 09:40'
updated_date: '2026-12-29 11:00'
labels:
  - ui
  - bug
dependencies:
  - task-55021
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-55021 keeps the app open when a task is cancelled while it waits for widgets to be removed. It does not draw the area again. When the cancelled task was the only one that would mount the new widgets, that area stays blank until something else redraws it. The clearest case: press Create Card twice in Study. The card is saved, but the card list stays empty. The verdicts of TASK-55021 name 28 places where this could happen, from reading the code only. This task checks each one in a running view and fixes those that happen.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the 28 RESIDUAL rows has a verdict here: fixed, closed with the reason, or handled by a named PR
- [ ] #2 Pressing Create Card or Create Question twice saves one item and shows it in the list
- [ ] #3 Refreshing the MCP hub twice leaves the selected tool's details and permission block filled and current
- [ ] #4 No fix lets an older redraw put old content over newer content
- [ ] #5 Each fix has a deterministic test that fails without it
<!-- AC:END -->


## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write one test per row that holds an old widget in its removal, repeats the user's action, and checks the area. Run it on the unfixed code first.
2. Fix each confirmed row at the smallest shared point. Prefer a successor that redraws, or not cancelling after a save. Use `finish_removal` only where a lock keeps the redraws in order.
3. Close the rows that cannot happen, with the reason.
4. Compare the affected test files with `dev`, run the gates, review.
<!-- SECTION:PLAN:END -->
