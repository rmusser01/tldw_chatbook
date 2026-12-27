---
id: TASK-50412
title: >-
  Library Trash: opening can take focus from the control the user just chose
status: Done
assignee: []
created_date: '2026-12-26 18:00'
updated_date: '2026-12-26 18:00'
labels:
  - library
  - media
  - focus
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Right after Media Trash opens, or while its page result is being drawn, the app moves keyboard focus itself. If the user has just clicked or tabbed into a control, that move can take focus away again, for example from Search to Back, and the letters they type next are lost. It needs the screen to be busy. It was seen only in tests on a loaded machine, not in the running app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Trash control the user focuses keeps focus when the app's opening focus move runs before the screen has handled the user's focus event.
- [x] #2 The same control has focus after the page result rebuilds Trash, whether the user chose it just before or during the rebuild.
- [x] #3 The app still puts focus on the first row, or its fallback, when the user has not moved focus.
- [x] #4 The same holds for a control outside Trash, such as the rail search box, reached by click, Tab or F6.
- [x] #5 A page request, its result or its failure, and a finished delete or restore, do not take focus back from a control the user went to meanwhile.
- [x] #6 Returning to the Library with Trash open gives focus back to the Trash control the user last chose.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the app's focus move to run before the screen handles the user's focus event, and see the test fail.
2. Count a live user move inside Trash before the app moves or restores focus.
3. Let a rebuild give focus back to a control the user chose while it was running.
4. Close the further cases code review finds in the same focus decisions (AC 4-6).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The app now asks one question before it moves focus in Trash: has the user moved since the app decided to?

- `count_trash_user_focus` counts a focus move the screen has not handled yet. It runs right before the app's own move, after a sync has made its claim, and when a rebuild removes the focused control.
- The user's last Trash choice is kept apart from the app's own target (`trash_chosen`, with the focus generation of the move). `wanted_trash_focus` picks between them, or neither when the user has left Trash.
- The app's move is made at once with `set_focus`. `Widget.focus()` queues it behind a click or Tab the app already holds, so it could still land after the user's.
- Where Textual parks focus when a rebuild removes a control is marked as the app's move, unless the user then clicks it.
- Only a new page request claims focus. Its result used to claim again and undo what the user had pressed while it loaded; `trash_focus_request_key` existed for that and is gone. Retry takes focus as the failure arrives, not on every redraw, and only while the request still has its claim (`trash_request_owns_focus`): anything the user presses in Trash meanwhile ends it.
- Delete and restore compare the focus generation at their start and end (`user_moved_since`).
- F6 and Shift+F6 move focus at once and count as the user's own move, like Tab.

Checked 2026-12-26 on dev 183d6a5712: the new cases fail without the fix and pass with it. In the rest of `test_library_media_trash.py` two tests fail, on dev too: the bounded type chooser paint test (PR 4492) and, about one run in ten, `test_media_trash_commit_unknown_blocks_back_but_refresh_can_be_abandoned` (its missing waits are in PR 4487; with that PR merged in locally it passed 10 of 10).

The branch `fix/trash-grip-focus` (TASK-49907) changes the same decision for a click on an already focused grip; the two merge cleanly.

Not part of this task: a restore that finishes while the user types in the rail search box rebuilds the rail and drops the unsubmitted text.

Files: `library_media_focus_preservation.py`, `library_media_controller.py`, `library_media_state.py`, `library_notes_state.py` (docstring), `library_screen.py`, `Tests/UI/test_library_media_trash.py`, `Tests/UI/test_library_notes_filter_fast_path_and_draft_extended.py`, `Tests/Architecture/test_library_media_wiring.py`.
<!-- SECTION:NOTES:END -->
