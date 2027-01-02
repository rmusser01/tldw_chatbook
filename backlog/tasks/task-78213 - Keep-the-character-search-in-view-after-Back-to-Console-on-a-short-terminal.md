---
id: TASK-78213
title: Keep the character search in view after Back to Console on a short terminal
status: Done
assignee:
  - '@claude'
created_date: '2026-12-31 22:35'
updated_date: '2026-12-31 22:35'
labels:
  - console
  - focus
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Back to Console from Library puts focus in the character search. In an 80x24 terminal the search box is below the fold of the Context rail, so the rail has to scroll to it. Sometimes it does not, or it stops a row short: the user then types into a box they cannot see. It also makes the 80x24 case of `test_unavailable_route_returns_to_originating_console_character` fail at random. ADR required: no. Reason: a timing fix inside the rail and its tray; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Back to Console at 80x24 the focused character search is fully inside the visible rail, also when its list redraws during the return
- [x] #2 A row added above the search after the rail scrolled to it does not push it out of view
- [x] #3 A user who scrolls the rail away from the focused search is not scrolled back
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the real return at 80x24 until it fails, and find what loses the scroll
2. Write a deterministic test for each cause
3. Fix each cause where it happens and run the return many times
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
When the character search gets focus, the rail scrolls to it once. Traces of the real return showed four ways to lose that one scroll:

- A layout pass ran on the reopened rail before it had a size. It counted the scroll hint as a viewport one row high, read the sections as empty and dropped the scroll. `_snapshot_outer_viewport_height` now says 0 until the rail has a layout.
- The scroll ran before the redrawn search box had a size. Textual then scrolls nothing and reports nothing.
- The Conversations section settled a row taller after the scroll and pushed the box a row out of view. For both, the rail now repeats the scroll after each screen layout while the control keeps focus. It stops when focus moves, another section is activated, or the user scrolls the rail or the section.
- The Conversations tray put back the rail offset it had read before its own redraw. It no longer does so when that would hide the focused control.

Checks: each cause has a deterministic test that fails on the old code. On top of TASK-70081's change, 45 real returns at 80x24, 15 of them the first after a start, all ended with the search fully in view, and so did 24 more on the final code; with only the first cause fixed, 2 of 9 first returns did not. That loop is not part of the suite: it takes minutes and depends on timing.

An Opus review found that the first version fought the user: it undid scrolling inside the Character section and a scroll made just after a layout, and the tray check worked in one direction only. A second pass found that the tray could still hide the control when it grew during its redraw, and that its late callback could fail on a removed rail. A third found that the tray could undo a scroll made while its restore waited. All of these are fixed and tested.

Known limit: if the rail's content shrinks for a moment and Textual lowers the offset by itself, the repeat takes that for a user's scroll and stops. Not seen in the traces.

- Changed: `UI/Console_Modules/left_rail.py`, `Widgets/Console/console_workspace_context.py`
- Tests: `Tests/UI/test_console_rail_reconciliation.py`
<!-- SECTION:NOTES:END -->
