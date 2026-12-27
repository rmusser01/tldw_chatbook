---
id: TASK-49936
title: A click during a Notes list repaint does nothing
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:28'
updated_date: '2026-12-27 03:05'
labels:
  - library
  - notes
  - mouse
dependencies: []
references:
  - tldw_chatbook/Utils/text_selection_crash_guard.py
  - tldw_chatbook/Widgets/recompose_capture_guard.py
  - tldw_chatbook/Widgets/Library/library_notes_canvas.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While the Library's Notes list repaints, its old controls stay on screen for a moment although they are already gone. A click that lands in that moment is lost: on the filter, a note row, a folder or a button, and also if the repaint comes between press and release. The user clicks and nothing happens.

It happens in normal use. With real mouse events at random moments around a repaint, about 4 in 10 clicks on the Notes filter did nothing (`dev` at `03ada2ae09`: 22 of 68 and 31 of 69).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A click on a control of the Notes list, of Recently deleted or of the New note page that lands while that page repaints acts on the control it was aimed at, also if the repaint comes between press and release, and also if the control has moved
- [x] #2 If after the repaint that control is gone, does something else (Select is now Done) or acts on something else (another note in its row, Remove placement for another selected note), the click does nothing
- [x] #3 Input that comes in while a click waits keeps its order and its target: text typed after a click into the filter goes into the filter, and a second click, also one outside these pages, goes to what was on screen when it was made, or nowhere
- [x] #4 However many clicks wait, they hold input back for 120 frames at most (about two seconds, longer in a busy app), so a repaint that hangs does not block it for good
- [x] #5 The guard against the Textual crash (TASK-14903) still drops a press that would raise, and controls outside these pages behave as before
- [x] #6 Tests with real mouse events cover #1 to #5. Those for #1 are red on dev's code and green with the fix
- [x] #7 A scrolled Notes list or Recently deleted list stays where it is through a repaint and when a note opens, and every note stays on its line, without a moment at the top in between. Otherwise another note is under the mouse
- [x] #8 The Notes list does start at its top with another filter (clearing it brings back the place from before) or sort order, when Notes is entered from another part of the Library, where the first note gets focus, and when New note, Recently deleted or an import page opens or closes beside it, where a note just created or restored is near the top
- [x] #9 Opening a note is no edit: the note keeps its version and its place in the list, also when it is opened right after another one
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure with real mouse events and trace where the clicks get lost.
2. Write the failing tests.
3. Let the press, or the release, wait in an App mixin until the repaint is laid out. Then send it to the control that replaced the one it was aimed at, found by what it acts on. If there is none, drop it.
4. Turn it on for the Notes list, Recently deleted and the New note page, and let their actions on the selection say which item they are for.
5. Keep both lists in their place through a repaint, from the first layout on. A list that shows its top for a moment has another row under the mouse.
6. Let a note's fields report only what the user types, so that a note opened right after another is not saved.
7. Run the Notes and Library suites, the gates and a code review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** A repaint removes a page's controls and mounts new ones. Until those have a layout, Textual still finds the old ones under the mouse. A click got lost there in four ways, and only the first leaves a log line:
- A press on a removed field or text raises in Textual, and the guard of TASK-14903 drops it.
- A press on a removed button ends in its closed message queue.
- A press before the repaint and its release after it hit two widgets, and Textual makes no click of that.
- A button that is removed before it has handled its click ignores it. For that, the repaint only has to be due when the release comes in.

**What changed**
- `RepaintClickGuard`, an App mixin in `Utils/text_selection_crash_guard.py`: a press or release that would get lost waits for the new layout. Then it goes to the control that replaced the one it was aimed at, also if that has moved. The two must agree in type, id, label, state and in what they act on (`note_id`, `name` and other text attributes). Digits in id and label do not count: there they are a row's place, a count or an age. If there is no such control, or more than one, the click is dropped.
- All input behind a waiting click waits too and keeps its order. Each click among it goes to what was on screen when it was made, or nowhere. Together they wait 120 frames at most: about two seconds, longer in a busy app.
- A widget opts in with `RECOMPOSE_KEEPS_CLICKS`: the Notes list, Recently deleted and the New note page. Actions on the selection (Move note, Remove placement, Undo and so on) now carry the id of what they act on, so a click meant for one note cannot reach another's.
- `RECOMPOSE_KEEPS_SCROLL`: a rebuilt list is at its old offset from its first layout on. Before, it showed its top rows for a moment, or stayed there, and a click aimed at one note met another. For the same reason "Locating note…" now comes after the notes: as the first row it moved all of them down for a moment. Another page of Recently deleted, too, starts where the page before it was: from its top, a second click on Next would meet a row's button. That replaces a part of ruling T8-h (TASK-34000.29): there, only the later replay of the old offset is still withheld.
- `forget_scroll` starts a list at its top where dev did that by accident: for another filter or sort order (clearing the filter then brings back the place from before it, as on dev), when Notes is entered from another part of the Library, and when a page other than a note opens or closes beside the list. Without it the first note, which gets focus on entry, and a note just created were out of view.
- `NoteEditorInput` reports no edit when it is built with a note's title. That report could come seconds late, when the next note was already open, and put the first note's title into its draft. The next note was then saved although nobody had edited it, and moved to the top of the list. Quick clicks on two notes, which now work, made that common: it happened in 6 of about 136 pairs in the real app, and in none of 65 since this change.

**Evidence**, dev `fadf070af2` against this branch

| Check | Dev | Fix |
|---|---|---|
| `test_library_notes_clicks_during_repaint.py`, 2 tests on the real screen | both fail | pass |
| `test_repaint_click_guard.py`, 51 tests | 29 of 51 fail | pass |
| Test app, clicks at random moments around a repaint: filter | 39 of 127 did nothing | 0 of 123 |
| The same on a note row | 26 of 84 did nothing | 0 of 75 |
| The same on New | 27 of 73 did nothing | 0 of 90 |
| The same on a random note of a scrolled list, and which note opens | 9 of 38 did nothing, 1 opened another note | 0 of 37 |
| Real app, a click on a second note 0.1 to 1.6 s after the first | 25 of 28 did nothing | all 65 opened it |
| Real app, two quick clicks on Next in Recently deleted | none of 14 went on two pages | all 14 did |
| Scrolled list, top rows shown during a repaint | for 0.1 to 0.4 s, once 1.9 s | never |
| CPU time of one rebuild, list and pane | 95 and 104 ms | 95 and 104 ms |

Each of 34 rules of the guard and 9 about a list's place was switched off once: every time a test failed, and each of the guard's 51 tests failed at least once. Those that survived at first have stricter tests now, and one rule that turned out not to be needed is gone. The tests on the real screen also pass at background priority, as slow as on a loaded CI runner: 6 of 6 runs.

**Behaviour that changed besides**
- The Notes list stays where it is when a note opens and after Escape from it. It used to jump to its top.
- "Locating note…" is below the notes. In a list that is longer than the pane it can be out of view.

**Known limits**
- The buttons of the open note, and the import, Add from files and sync folder pages, are not covered: their controls do not say what they act on.
- A control whose text has changed in more than its digits counts as gone.
- A press on a scrollbar and a turn of the wheel in that moment still do nothing.
- In a window so low that a page of Recently deleted has to be scrolled, a click on Previous right after Next is dropped if the new page is much shorter.
- In select mode, the second of two clicks on the same row during a repaint does nothing: its checkbox shows another state by then.
- While "Locating note…" shows, "Recently deleted" is one line lower. A click on its old line does nothing.
- As on dev, focus can land on a row that is out of view: the first note after Dismiss on a deletion's receipt and after Folder files, "Recently deleted" after Back from its page.
- A repaint that is asked for after the release was passed on, but before the button has handled its click (two or three turns of the event loop), still swallows it.

**Files.** `Utils/text_selection_crash_guard.py`, `Widgets/recompose_capture_guard.py`, `Widgets/Library/library_notes_canvas.py`, `Widgets/Library/library_note_work_pane.py`, `UI/Library_Modules/canvas_sync.py`, `UI/Library_Modules/library_browse_route_swap.py`, `UI/Library_Modules/library_notes_controller.py`, `UI/Screens/library_screen.py`; the two new test files and `Tests/Widgets/test_recompose_capture_guard.py`; the User Guide's Notes page, `Docs/Architecture/app-shell.md`, `Docs/Architecture/library-shell.md` and the lessons.

**Review.** Four rounds by a separate reviewer (Opus), a look at what had changed since, and a last round on the tests that were changed after that. All findings are fixed.
<!-- SECTION:NOTES:END -->
