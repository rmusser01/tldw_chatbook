---
id: TASK-42970
title: A click on a Notes list action can miss while the note is opening
status: To Do
assignee: []
created_date: '2026-11-28 22:47'
updated_date: '2026-11-28 22:47'
labels:
  - notes
  - library
  - ux
dependencies: []
priority: low
references:
  - tldw_chatbook/Widgets/Library/library_notes_canvas.py
  - Tests/UI/test_library_notes_folder_picker_lists_every_folder.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing an intermittent folder-picker test (TASK-42940). Seen under the test harness only; not tried by hand in a running app.

Opening a note in Library ▸ Notes shows the list's actions enabled while the note is still loading. When the editor arrives the panes relay out and the actions move: at 160x45 **Move note** moves 34 columns and the Keywords box takes the cells it had, so a click aimed at the action lands in that box instead. The list also repaints as the note's loads arrive, and a click that reaches a button being replaced does nothing. In neither case is the reader told why nothing opened.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While a note is opening, a Notes list action shown as enabled stays where it was shown, or is not shown as enabled until it will stay there
- [ ] #2 A click on a Notes list action made as the list repaints still runs that action
<!-- AC:END -->
