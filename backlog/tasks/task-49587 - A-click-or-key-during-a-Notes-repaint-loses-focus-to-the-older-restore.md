---
id: TASK-49587
title: A click or key during a Notes repaint loses focus to the older restore
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 20:30'
updated_date: '2026-12-25 23:51'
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
- [x] #1 After a click, Tab, Shift+Tab, / or F6 that comes once a Notes repaint has been asked for and before its focus restore, focus stays where the user moved it. A click that the guard of TASK-14903 drops never reaches the screen and does not count
- [x] #2 A key pressed while the repaint has removed the focused control acts on that control after the repaint, not on the neighbour Textual parks focus on. Keys that wait are sent again in the order they were pressed, and a click in the meantime wins. Shift+F6 does not wait: it acts at once
- [x] #3 A repaint in which nobody moves focus puts it back on the control that had it, and the neighbour Textual picks when the focused control is removed, hidden or disabled does not count as the user's move
- [x] #4 With a late repaint forced just before it sets focus, `test_a_genuine_conflict_offers_a_working_refresh` passes; on the code before the fix it fails that way
- [x] #5 The list keeps the scroll position it had when the repaint was first asked for, also when more are asked for before it runs. Only if the user moved focus since does it scroll, as far as needed to show the control that ends up with it
- [x] #6 A test with real keys and clicks covers #1 to #3 and #5 and is red on the code before the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the CI failure, then check with real keys and clicks during a repaint, held and at natural timing, whether users are affected.
2. Write the failing test on dev's code.
3. Let the screen keep the control focus was last put on, apart from Textual's own moves, and let the Notes restore follow it.
4. Let keys wait for the repaint that has focus parked.
5. Run the Notes and Library suites, the gates and a code review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Real keys and clicks are affected, so this fixes the product. The failing test was right.

**Cause.** A Notes repaint noted the focused control when it was asked for and gave focus back to it when it was done, whatever the user had done in between. The count in `_LibraryNotesRestoreGuard`, which the resize path uses, is not enough here: it only cancels a restore, and a canvas repaint also removes the control the user has just moved to.

**What changed**
- `BaseAppScreen.focus_place` is the control focus was last put on. Textual's own moves away from a removed, hidden or disabled control leave it alone, and so does clearing focus. A move that is refused because its target is being removed counts while focus is parked: `widget.focus()` only queues the move, so a key pressed right before a repaint would be lost.
- `follow_notes_focus` (`library_canvas_sync.py`): the restore goes to that control or to its replacement, found by role, or by id if it has none, and scrolls it into view. It compares controls by name, not by widget: several requests can share one repaint, and the restore of the newer one is not a move.
- `key_waits_for_notes_repaint` (same file): a key that reaches the screen while a Notes repaint has focus parked on a neighbour is sent again after the repaint. `on_key` asks first, the Tab action once more. A click in the meantime, or a dialog on top, drops the key. Shift+F6 does not wait: it is a priority binding.
- The "Load more" button's own restore gives way to a newer move.

**Evidence**, dev `03ada2ae09` against this branch

| Check | Dev | Fix |
|---|---|---|
| `test_a_newer_click_or_key_beats_an_older_repaints_restore`, 20 cases | 18 end elsewhere | all right |
| CI's failing test with the forced late repaint | fails at the same step | passes |
| Real app, Enter on a folder, then Tab within 30 ms | 9 of 13 lost | 0 of 24 |
| Real app, Enter on a folder, then / within 30 ms | 6 of 14 lost | 0 of 24 |
| Test app, background repaint, Tab from New at a random moment | 6 of 73 undone | 0 of 77 |
| Test app, background repaint, / from a note row at a random moment | 11 of 77 undone | 0 of 72 |

**Behaviour that changed besides**
- A control without a focus role, such as Export, keeps focus when nobody moves it. The filter used to get it. That is also the second case of TASK-34000.89.
- `test_a_capture_in_a_prune_keeps_the_pruned_control_only_on_textuals_landing` had pinned the defect: the replay undid the user's own move to the "Library notes" switch. It now expects that move to stay.

**Known limits, as on dev**
- A click on a control inside Notes can still be dropped while the list repaints, by the guard against a Textual crash (TASK-14903).
- A click into the rail's search box shortly before a repaint can end on the Notes rail row (TASK-34000.89, first case).
- What an action asks its own repaint to focus (`then=`) still comes last.
- Two pairs of controls share a focus role, so a repaint puts focus on the first of each: Restore and Delete of a Trash row, the Info region and the Info button.
- Enter or Space that passed the screen a few milliseconds before focus was parked acts on the neighbour. A paste does not wait.

New with this change, and accepted: a key on its way exactly when the repaint ends can overtake one that waits, and there is no limit on how long keys wait. If a repaint stalls, they are all sent when it ends.

**Files.** `UI/Navigation/base_app_screen.py`, `Widgets/Library/library_canvas_sync.py`, `UI/Library_Modules/canvas_sync.py`, `UI/Screens/library_screen.py`, `Widgets/Library/library_notes_canvas.py`; tests in `Tests/UI/test_library_notes_move_never_false_conflicts.py`, `Tests/UI/test_library_notes_focus_capture_and_export_outcomes.py` and `Tests/Architecture/test_base_app_screen_recompose_focus_seam.py`; the User Guide's Notes page, `Docs/Architecture/library-shell.md` and two lessons files.

**Review.** Local code review in three rounds and a check of the head. It led to these fixes: a file over its size limit, a Tab that did not wait right after a list was entered, a list that scrolled although nobody moved when two requests shared a repaint, and texts that said F6 does not wait.
<!-- SECTION:NOTES:END -->
