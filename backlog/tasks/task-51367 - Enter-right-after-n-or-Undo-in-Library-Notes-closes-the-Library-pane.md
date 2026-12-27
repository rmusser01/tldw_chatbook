---
id: TASK-51367
title: Enter right after n or Undo in Library Notes closes the Library pane
status: To Do
assignee: []
created_date: '2026-12-27 07:35'
updated_date: '2026-12-27 07:35'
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
- [ ] #1 Enter or Space pressed right after `n`, before the title has focus, closes no pane and saves no pane setting
- [ ] #2 The same holds right after Undo for a deleted note, also for a second Enter on Undo
- [ ] #3 Text typed right after `n` runs no command of the list
- [ ] #4 A grip that the user clicked or tabbed to still opens and closes its pane with Enter and Space
- [ ] #5 Tests with real keys pin #1 to #4, and those for #1 and #2 are red on the code before the fix
<!-- AC:END -->
