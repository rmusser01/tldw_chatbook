---
id: TASK-70141
title: >-
  Keep focus in the Character list while the terminal window is inactive or the
  list loads
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 22:25'
updated_date: '2026-12-30 22:25'
labels:
  - console
  - focus
  - bug
dependencies:
  - TASK-70111
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review of TASK-70111 named two older ways the Console's Character list loses focus. When the list redraws while the terminal window is inactive, nothing has focus once the user comes back. When a dialog closes while the list shows "Refreshing…", focus goes to the navigation bar or the message box instead of the group or chat that had it. ADR required: no. Reason: a focus fix inside one widget; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A list redraw while the terminal window is inactive leaves focus where it was once the window is active again, also when a dialog closes meanwhile
- [x] #2 The same holds when the window comes back, or becomes inactive, in the middle of the redraw
- [x] #3 A dialog that closes while the list loads leaves focus to the group or chat that had it, once the list shows it again, also under a search
- [x] #4 If that load fails, focus goes to the character search
- [x] #5 Focus the user moves out of the list meanwhile stays where the user put it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both cases with the real Console, with eager and lazy tasks
2. While the window is inactive, read and set the widget Textual gives focus back to, instead of the focus itself
3. Say that the list holds focus until its load has ended, and give focus to the search when the result has no such control
4. Run the Character list and Console focus tests
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Inactive terminal window.** Textual clears focus when the window becomes inactive and remembers the widget for when it is back. A redraw replaced that widget, so nothing had focus afterwards. While the window is inactive, the list now reads and sets the widget Textual remembers (`_held_focus`, `_hold_focus`) and leaves the focus itself empty. A control left there by a dialog that has closed counts as nothing.

**Dialog closed while the list loads.** "Refreshing…" shows no groups or chats, so focus stays empty until the result. The list knew which control to focus, but `focus_restore_pending` was False once that redraw had ended, and Textual's auto-focus or Console's own restore took over. It now stays True until the load ends, and also while Textual remembers one of the list's controls. If the result does not show the control, the search gets focus.

- Changed: `Widgets/Console/console_character_context.py` only. `compose()`, the hold and the fallback share one check for "Refreshing…".
- Tests, in `test_console_character_section_collapsed_render.py`: 10 window cases and 6 dialog cases, with eager and lazy tasks. 14 of the 16 fail on the old code; the two with focus in the message box guard behaviour that already worked. Three more came from the review: a dialog that closes in an inactive window, a reload under an open search, and a new search typed right over a cleared one.
- Code review (Opus): one Important finding, that the first review fixes would have broken an existing test, and several Minor ones. All are fixed, and the last pass found nothing.

Not covered, and there before: a dialog that opens while the window is inactive still costs the Console its focus. Textual drops the widget it remembers when another screen is on top, so this affects every Console control, not only this list.
<!-- SECTION:NOTES:END -->
