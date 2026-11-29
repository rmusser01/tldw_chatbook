---
id: TASK-43106
title: Closing the command palette twice quickly closes the screen under it
status: To Do
assignee: []
created_date: '2026-11-29 18:50'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - navigation
  - bug
dependencies: []
priority: medium
references:
  - tldw_chatbook/UI/stable_command_palette.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two quick dismissals of the command palette close the palette and then the screen under it, and the app is left blank. TASK-41051's live check found it on dev f25b733e25 and on its branch: with Research open, Ctrl+P, type, then two fast clicks outside the palette (or Escape and a click). On the branch the next navigation then crashed with `ScreenStackError: No screens on stack`; whether it also crashes on dev was not recorded.

The app's palette is `StableCommandPalette`, which overrides only the keyboard selection. Other dialogs that close on a click outside were not checked.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Dismissing the command palette twice in a row, by two clicks outside, by Escape and a click, and by Escape twice, leaves the screen under it mounted and usable; shown red first
- [ ] #2 Navigating afterwards works
- [ ] #3 The notes say whether the app's other click-outside dialogs have the same fault
<!-- AC:END -->
