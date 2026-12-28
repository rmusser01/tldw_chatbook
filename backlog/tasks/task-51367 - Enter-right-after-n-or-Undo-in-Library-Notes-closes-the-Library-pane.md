---
id: TASK-51367
title: Enter right after n or Undo in Library Notes closes the Library pane
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 07:35'
updated_date: '2026-12-28 23:22'
labels:
  - library
  - notes
  - focus
dependencies: []
references:
  - tldw_chatbook/Widgets/Library/library_canvas_sync.py
  - tldw_chatbook/UI/Library_Modules/library_notes_controller.py
  - tldw_chatbook/UI/Navigation/base_app_screen.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Right after `n` for a new note, until its title has focus, and right after Undo for a deleted note, until its row has, keyboard focus sits on the Library pane's grip although nobody put it there. An Enter in that moment, such as a second one on Undo, closes the pane. That is saved, so the pane is still closed after a restart. In a test app with a real database it happened in 2 of 2 tries each, on dev `183d6a5712` as well as with the fixes of TASK-49587.

Since TASK-49587, keys that are pressed during a Notes repaint wait until it is done. Here no repaint is on its way any more when the key comes, but the control that is meant to have focus has not got it yet, so the key does not wait.

By reading only: text typed right after `n` goes to the list in that moment, where letters such as `i` and `n` are commands.

An idea from the review of PR 4483, not tried: ignore Enter and Space while focus is on a grip that nobody chose (`focused is not focus_place`). If focus ever stayed there for good, Enter would then seem dead.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Enter or Space pressed right after `n`, before the title has focus, closes no pane and saves no pane setting
- [x] #2 The same holds right after Undo for a deleted note, also for a second Enter on Undo
- [x] #3 Text typed right after `n` runs no command of the list
- [x] #4 A grip that the user clicked or tabbed to still opens and closes its pane with Enter and Space
- [x] #5 Tests with real keys pin #1 to #4, and those for #1 and #2 are red on the code before the fix
<!-- AC:END -->

## Implementation Plan

1. Measure with a probe what has focus, what repaints and which worker runs after n and Undo
2. Tests with real keys over a real database, with the save or the restore held
3. In WaitingKeys, drop Enter and Space on a grip nobody chose while a note is being created or restored, and letters while one is being created; let the grip work again after a second when nothing runs
4. Compare the Notes tests with the base, check in the real app, update the User Guide

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Creating or restoring a note repaints more than once. Between two repaints only a worker runs, and focus is parked on the Library pane's grip. TASK-49587 makes keys wait for a repaint, so a key in such a gap went to the grip. Measured gaps: about 0.03 to 0.7 s.

**What changed**
- `WaitingKeys._comes_too_early` (`library_canvas_sync.py`): Enter and Space do nothing on a pane grip that nobody chose (`focused is not focus_place`) while a note is created or restored, or while `n` goes to the New note page. A letter does nothing while a note is being created. These keys are dropped, not kept: the title does not have focus yet, and the key was not aimed at it.
- If nothing runs any more and focus stays on such a grip, only the first Enter and those within a second of it are ignored. So the grip is not dead for good.
- `sync_notes_layout` (same file): in a window below about 98 columns, `n` closes the list, and the layout moved focus to the list's grip as if the user had. That grip no longer counts as chosen. The review found this one.

**Tests.** Real keys over a real database, with the save or the restore held in the gap. On the code before the fix, all 8 cases after `n` and all 3 after Undo are red; in the two cases at 80x24 a setting for the list pane was saved. The tests for a clicked and a tabbed grip are green on both. Without the change to the layout, only the two small-window cases are red. A test that presses a button twice has to wait 0.2 s in between, because Textual's `Button` ignores a press during the flash of the one before.

**Real app,** scratch profiles, before and after the fix: `n` then Enter saved the closed pane in 1 of 7 rounds and 0 of 18; Undo and one more Enter in 3 of 6 and 0 of 9. At 80x24, `n` then Enter or Space opened the note in 12 of 12 rounds; before the fix the panes switched in the fifth round and no note opened after that.

**Known limits**
- Letters typed right after `n` can be lost. The User Guide says so.
- If the terminal window loses focus and gets it back in that short moment, Textual puts focus on the grip again, and it then counts as chosen.
- While a create or restore hangs, Enter stays without effect on a grip nobody chose. A click on the grip or Tab helps.
<!-- SECTION:NOTES:END -->
