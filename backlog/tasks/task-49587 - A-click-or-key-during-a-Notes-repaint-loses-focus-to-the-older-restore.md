---
id: TASK-49587
title: A click or key during a Notes repaint loses focus to the older restore
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-25 20:30'
updated_date: '2026-12-25 20:30'
labels:
  - library
  - notes
  - focus
dependencies: []
references:
  - tldw_chatbook/UI/Library_Modules/canvas_sync.py
  - tldw_chatbook/Widgets/Library/library_canvas_sync.py
  - tldw_chatbook/UI/Navigation/base_app_screen.py
  - Tests/UI/test_library_notes_move_never_false_conflicts.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the Library's Notes list or note pane repaints, the app puts keyboard focus back on the control that had it when the repaint was asked for. If the user clicks another control, or presses Tab, Shift+Tab, / or F6, before the repaint is done, that older restore undoes the move and the next keys go to the wrong control.

It happens in normal use. With nothing slowed down, Tab from the Notes list's New button jumped back to New in 15 of 112 tries, and a click into the Library's search box was undone in 22 of 56. The same thing failed the CI of PR 4461 (run 51860832151) in `test_a_genuine_conflict_offers_a_working_refresh`: a repaint already on its way took focus from the Refresh button the test had just focused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a click, Tab, Shift+Tab, / or F6 that comes once a Notes repaint has been asked for and before its focus restore, focus stays where the user moved it. A click that the guard of TASK-14903 drops never reaches the screen and does not count
- [ ] #2 A key pressed while the repaint has removed the focused control acts on that control after the repaint, not on the neighbour Textual parks focus on. Keys that wait are sent again in the order they were pressed, and a click in the meantime wins. Shift+F6 does not wait: it acts at once
- [ ] #3 A repaint in which nobody moves focus puts it back on the control that had it, and the neighbour Textual picks when the focused control is removed, hidden or disabled does not count as the user's move
- [ ] #4 With a late repaint forced just before it sets focus, `test_a_genuine_conflict_offers_a_working_refresh` passes; on the code before the fix it fails that way
- [ ] #5 The list keeps the scroll position it had when the repaint was first asked for, also when more are asked for before it runs. Only if the user moved focus since does it scroll, as far as needed to show the control that ends up with it
- [ ] #6 A test with real keys and clicks covers #1 to #3 and #5 and is red on the code before the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the CI failure, then check with real keys and clicks during a repaint, held and at natural timing, whether users are affected.
2. Write the failing test on dev's code.
3. Let the screen keep the control focus was last put on, apart from Textual's own moves, and let the Notes restore follow it.
4. Let keys wait for the repaint that has focus parked.
5. Run the Notes and Library suites, the gates and a code review.
<!-- SECTION:PLAN:END -->
