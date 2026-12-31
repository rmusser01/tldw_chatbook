---
id: TASK-49907
title: >-
  Library Trash: keyboard focus can stay on the Library grip after a rebuild
status: Done
assignee: []
created_date: '2026-12-26 14:45'
updated_date: '2026-12-26 15:15'
labels:
  - library
  - media
  - focus
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Trash search, or anything else that rebuilds the Trash list, keyboard focus could stay on the Library pane grip instead of returning to the control the user used. Typing then went nowhere, and Enter collapsed the Library pane. It needs the screen to be busy during the rebuild. It was reproduced only with an added stall, so how often users hit it is unknown.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a Trash search, focus returns to the search box even when the screen handles the grip's focus event late.
- [x] #2 A grip the user clicks while focus is parked on it keeps focus.
- [x] #3 With focus on a grip the user chose, "x" still moves focus to Cancel in the delete confirmation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the screen's queue held during the rebuild.
2. Stop counting Textual's own focus reset in the Trash view as a user move.
3. Count a click on the grip that already has focus as a user move.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`on_descendant_focus` treats the landing recorded by `_reset_focus` as programmatic in the Trash view, unless a click or Tab chose that control. `get_focusable_widget_at` raises `focus_intent_generation` when a click in the Trash view lands on the grip that already has focus, because such a click posts no focus event. The existing generation checks then drop the older restore.

A first version checked for a held grip inside the restore itself. Review found that it also stopped "x" from focusing Cancel while the user sat on the grip, so it was replaced. The click rule covers grips only: a click on a control the rebuild is about to remove must not cancel the restore.

Changed: `UI/Screens/library_screen.py`, a docstring in `UI/Library_Modules/library_notes_state.py`, `Tests/UI/test_library_media_trash.py`.
<!-- SECTION:NOTES:END -->
