---
id: TASK-51013
title: Console closing the More menu right after opening it can crash the app
status: Done
assignee: []
created_date: '2026-12-26 23:55'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A message's More menu is moved into place just after it opens. If it is closed before that happens, the app stops with `NoScreen: node has no screen`. It showed up as a test that failed once while TASK-49460 was being rechecked; the menu code is the same on `dev`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Closing the More menu before it has been placed does not stop the app
- [x] #2 A test closes the menu first and then places it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a test that removes the menu and then runs its placement.
2. Skip the placement when the menu is no longer attached.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_clamp_within_owner` returned early on `not self.is_mounted`, but Textual leaves `is_mounted` true after a widget is removed. It now checks `is_attached`, as the selection menu's method of the same name does.

`test_more_menu_closed_before_it_is_placed_does_not_crash` fails with `NoScreen` without the change and passes with it.

Files: `tldw_chatbook/Widgets/Console/console_message_more_menu.py`, `Tests/UI/test_console_transcript_region.py`.
<!-- SECTION:NOTES:END -->
