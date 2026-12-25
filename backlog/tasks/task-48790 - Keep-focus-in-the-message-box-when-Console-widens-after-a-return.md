---
id: TASK-48790
title: Keep focus in the message box when Console widens after a return
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 23:30
updated_date: 2026-12-24 23:30
labels:
- console
- focus
- bug
priority: low
references:
- tldw_chatbook/UI/Screens/chat_screen.py
- tldw_chatbook/UI/Console_Modules/workspace.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Back to Console from Library, in a terminal too narrow for the Context rail, puts focus in the message box. If the terminal is then widened while Console is still settling, focus jumps to the character search and the next keys go there instead of the message. ADR required: no. Reason: one condition in an existing resume step; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a return in a terminal too narrow for the rail, widening it while Console is still settling leaves focus in the message box
- [x] #2 Opening the Character section by hand afterwards still uses the pending return
- [x] #3 A return in a terminal wide enough for the rail still focuses the character search
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace who runs the focus restore a second time
2. Add a test that holds reconciliation open while the terminal widens
3. Restore return focus on a real return only, not on the replayed resume
4. Run the return cases and the Console resume tests
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ChatScreen.on_screen_resume` runs twice for one return: once from Textual, and once more when attach reconciliation finishes and replays it. In a terminal too narrow for the rail the return stays pending on purpose, so that opening the Character section by hand can still use it. If the terminal had widened before the replay, the replay took that pending return for a new one and moved focus from the message box to the character search.

The return focus is now restored only by the real resume, not by the replay. The pending return itself is untouched.

- Changed: `UI/Screens/chat_screen.py` (one condition).
- Test: `test_widening_after_a_narrow_return_keeps_focus_in_the_composer` holds reconciliation open, widens the terminal, and checks that focus stays in the message box and that opening the section by hand still goes to the search. Without the change it fails with the focus in the search.

Not covered: the replay also runs `_restore_console_workbench_focus`. If that lands while the Character list redraws, when nothing has focus, it picks the message box over the search. That was forced on dev and seen once unforced, and has its own cause.
<!-- SECTION:NOTES:END -->
