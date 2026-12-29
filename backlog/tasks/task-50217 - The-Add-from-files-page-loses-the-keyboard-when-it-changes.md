---
id: TASK-50217
title: The Add from files page loses the keyboard when it changes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:00'
updated_date: '2026-12-28 16:00'
labels:
  - library
  - notes
  - focus
dependencies: []
references:
  - tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py
  - tldw_chatbook/Widgets/Library/library_note_work_pane.py
  - tldw_chatbook/UI/Library_Modules/canvas_sync.py
  - Tests/UI/test_library_notes_add_from_files_page_focus.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library ▸ Notes ▸ Add from files, pressing Enter on **Keep a folder synced** changes the page into its setup form, but keyboard focus ends on the grip of the closed Notes list. The next keys then work that grip instead of the form. The same happens after **Check changes**, **Next** in a review and **Activate reviewed root**, when a review opens from **Manage sync folders**, and after the file picker of **Import once** is closed. A keyboard user has to find the way back into the page after almost every step.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After every change of the page, by Enter and by click, focus is on a control of the page that goes on from the one last used, or stays on it if it is still there. This covers the setup form, a check, a review and its pages, a refused or outdated review, an activation, a receipt and the resolution history
- [x] #2 A review opened from Manage sync folders has the keyboard. So does the folder list after going back or after a step that ends there, and Import once after its file picker is closed
- [x] #3 A click or key that moves focus elsewhere while the page repaints is kept
- [x] #4 If the terminal window is inactive while the page changes, focus is on the page when the user comes back
- [x] #5 What a sync asks for after its repaint also runs while the page stays open, so nothing waits until the page is left and then runs over the next one
- [x] #6 Tests with a real Enter and a real click on the full Library screen pin this and are red on the code before the fix
- [x] #7 The control that gets focus after a change of the page is in view
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce it on dev and check the suspected cause, also for the page's other changes and for Import once.
2. Write the failing tests: walks on the full Library screen by Enter and by click, and one test per page change on the page alone.
3. Let the page keep focus through its own rebuild and pass it on to one of its new controls.
4. Stop queuing a sync's follow-up on the Work pane when that pane stays as it is.
5. Give the keyboard to whatever task the Work pane shows next: a review, the folder list or Import once.
6. Check it in the real app, run the gates and the related suites, and get a code review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The page (`LibraryNotesAddFromFilesCanvas`) rebuilds itself while the Work pane around it stays. The rebuild removes the focused control, Textual moves focus to the control in front of it, the grip of the closed Notes list, and nothing brought it back. `_sync_library_canvas` had queued its focus restore and its follow-up on the Work pane, which does not rebuild. So they waited, more came with every sync, and all of them ran over the next page when this one was left. A sync that changes the Work pane to another task restored no focus at all.

**What changed**
- The page holds focus itself while it rebuilds, then passes it on: to a conflict that an Apply has just left open, else to the control with the same id if it acts on the same thing, else to its counterpart (Previous on the last page, Resolution history after Return), else to the phase's safe control, as when the page opens. If focus is no longer on the page itself by then, a click or key has moved it and the page leaves it there. An Enter or Space typed before that waits for the page. It is dropped if another control has focus by then, and still works the same one.
- The page skips Textual's handling of its own `Focus` and `Blur`. Textual restyles a widget and everything in it for each of them. That made a review of 100 rows cost 3.8 s of CPU instead of 2.3 s, and a box flashed around the page.
- After its own rebuild, the Work pane focuses the task it shows now: a review opened from Manage sync folders, the folder list after a step that ends there, or Import once. If the control in use is still there, it gets focus back. A click, a key or a follow-up that has moved focus meanwhile wins.
- `_sync_library_canvas` queues nothing on a Work pane that keeps this page. A sync's follow-up runs with the Items canvas, which always rebuilds.
- `focus_owner` and `give_focus` in `recompose_capture_guard.py` serve both. In an inactive terminal window they read and set the control that Textual gives focus back to. `give_focus` also scrolls to the control: `set_focus` alone does not reach one that was mounted just now.
- `test_the_list_refocus_yields_to_an_armed_entry_after_import_once` began with focus on the grip, where a cancelled picker used to leave it. It now runs from the page and from the grip. The second case still fails 3 of 3 without the guard it protects.

**Evidence**, dev against this branch

| Check | Dev | Fix |
|---|---|---|
| `test_library_notes_add_from_files_page_focus.py`, 15 cases on the full Library screen | 10 fail | all pass |
| 4 of the other 5, a move made during the repaint, with the guards broken on purpose | | 4 fail |
| `test_library_notes_add_from_files_canvas.py`, 30 cases for changes of the page on its own | 29 fail | all pass |
| Real app, a setup with a folder of 252 notes and back to the list, 13 steps by click | 8 end on the grip | none |
| The same by keyboard, with an extra **Previous** | | none |
| Real app: Import once with its picker closed, **Next** with 100 rows listed, an activation that fails, an Apply that leaves a conflict, **Dismiss** and **Undo** with a second Enter | | focus on the right control, in view |
| CPU time of one page change in a review of 100 rows | 1.7 to 1.8 s | 1.6 to 1.8 s |

**Code review** (Opus, three passes): no critical finding, two important ones (a check answered while the folder list repaints; a step that fails and ends on the folder list), five minor ones and an optional guard. All are in, the behavioural ones with a test that failed first.

A fourth pass, on 2026-12-28, found two more important ones, both on the full screen:
- Two syncs during one rebuild of the folder list left focus on "‹ Notes" after a check that found nothing, so the next Enter left the list. On dev focus stayed on **Check changes**.
- An Enter typed while the page rebuilt then pressed whatever had focus. In the setup review that had just opened that was "‹ Notes", and the setup was gone.

Both are fixed, each with a test that failed first. In the real app, with every rebuild held open for two seconds, the code before lost the setup to a second Enter and left **Check changes** 3 of 3 times. Now the review stays open and focus stays on **Check changes**, and an Enter there checks again. A fifth pass, over these two fixes, found only a wrong word in the notes.

**Behaviour that changed besides**
- After **Next** or **Previous** the pager keeps focus and is scrolled into view, as in the Notes Trash list. A review page longer than the window therefore shows its end first; it showed its top when focus was lost.
- After **Dismiss** or **Undo** focus is on the page's scroll body, so that a second Enter neither works the next receipt nor leaves the review.

**Rebased on 2026-12-28** onto dev `097186b3c3`, which has TASK-49587. There 10 of the 15 page tests still fail without this change, and all pass with it. A key pressed while the Work pane rebuilds now waits and then works the new task.

**Known limits**
- Letters typed before the setup form is there are lost. On dev they worked the Library's shortcuts: `i` opened Import.
- At 60 columns the bottom row of a review is wider than the window, as on dev. "‹ Notes" is cut off or outside it when it has focus. At 80 columns it is in view.
- As on dev: if the user opens the Notes list while an Apply or an activation runs, the list closes again when its notes are refreshed, and nothing has focus then. `_reconcile_library_entry_state` clears focus, the layout rule for this page closes the list, and the restore finds no filter to focus.
<!-- SECTION:NOTES:END -->
