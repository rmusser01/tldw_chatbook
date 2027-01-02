---
id: TASK-70111
title: >-
  Keep focus in the Character list over a covered redraw and after a cleared
  search
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 20:20'
updated_date: '2026-12-30 20:20'
labels:
  - console
  - focus
  - bug
dependencies:
  - TASK-70081
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console's Character list loses the user's focus in two ways that TASK-70081 left out. When the list redraws while a dialog or another screen covers the Console, focus moves off the character search to a neighbouring control. After a search is cleared, a later reload applies the focus and scroll position of that clear again, over whatever the user has focused since. ADR required: no. Reason: a focus fix inside one widget and the screen that owns it; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A list redraw under a dialog or another screen leaves focus in the character search when the Console is shown again
- [x] #2 A dialog or screen that closes while the list redraws also ends in the character search, not in the navigation bar
- [x] #3 Clearing a search still puts focus and scroll back once, and a later reload does not apply them again
- [x] #4 Focus the user moves out of the list during a redraw stays where the user put it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both cases with the real Console, with eager and lazy tasks
2. Read the focus of the list's own screen instead of the screen on top, and keep Textual's auto-focus out while a redraw holds focus
3. Apply the state's restore target only when it is new
4. Run the Character list and Console focus tests
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Redraw under another screen.** The list read `app.focused`, which belongs to the screen on top. Under a dialog it did not see that its own search had focus, removed the box, and Textual moved focus to the button next to it. It now reads its own screen's focus. If the cover closes while the redraw holds focus at None, Textual's auto-focus would take the navigation bar's Home button, so `ChatScreen` turns that auto-focus off for such a resume. A run without that line ends on Home or in the message box.

**Cleared search.** The target that a cleared search publishes stays in the state, and every later snapshot copies it. The list applied it again each time: focus left the search or the message box, and the rail scrolled back. It now applies the target only when it differs from the previous snapshot's. The scroll position waits beside `_pending_focus_restore`, so a snapshot that overtakes the clear's own redraw does not lose it. This replaces `_focus_intent_generation`, which had no other use.

- Changed: `Widgets/Console/console_character_context.py`, `UI/Screens/chat_screen.py`.
- Tests, in `test_console_character_section_collapsed_render.py`: a redraw under a dialog and under a screen, closed after and during the redraw, and snapshots after a cleared search, all with eager and lazy tasks. All 12 cases failed on the old code. Two more came from the review: a snapshot that overtakes the clear, and the Retry button, which now hands its focus to the search because "Refreshing…" does not show it.
- Code review (Opus, two passes): nothing Critical or Important. The Minor findings about this change are fixed.

Not covered, and there before: a focused group or row can lose focus when a cover closes between "Refreshing…" and its result, and a redraw while the terminal window itself is not focused probably loses the search focus (found by reading, not reproduced).
<!-- SECTION:NOTES:END -->
