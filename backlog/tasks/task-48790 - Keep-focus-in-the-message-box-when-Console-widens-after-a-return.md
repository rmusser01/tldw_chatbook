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
Back to Console from Library, in a terminal too narrow for the Context rail, puts focus in the message box. If the terminal is then widened while Console is still settling, focus jumps to the character search and the next keys go there instead of the message. ADR required: no. Reason: one flag beside an existing pending return; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a return in a terminal too narrow for the rail, widening it while Console is still settling leaves focus in the message box
- [x] #2 Opening the Character section by hand afterwards still uses the pending return
- [x] #3 A return in a terminal wide enough for the rail still focuses the character search
- [x] #4 After such a return, closing a dialog, coming back to Console again or a late start-up timer leaves focus where the user has it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace who runs the focus restore a second time
2. Add a test that holds reconciliation open while the terminal widens
3. Restore return focus on a real return only, not on the replayed resume
4. Run the return cases and the Console resume tests
5. After review: replace the replay condition with a flag on the return itself, so that every later resume and the start-up timer are covered
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ChatScreen.on_screen_resume` runs twice for one return: once from Textual, and once more when attach reconciliation finishes and replays it. In a terminal too narrow for the rail the return stays pending on purpose, so that opening the Character section by hand can still use it. If the terminal had widened before the replay, the replay took that pending return for a new one and moved focus from the message box to the character search.

The same happened without any replay. Textual resumes Console whenever a dialog closes, and the pending return outlived the first placement, so closing the command palette in a widened terminal also moved focus. So did a 0.2 s start-up timer. A first version of this fix skipped only the replay; the code review found the other two.

A return that put focus in the message box is now marked as placed, and automatic restores skip it. Opening the Character section by hand ignores the mark and still uses the return, and no longer closes an open Inspector. A new return clears the mark.

- Changed: `UI/Console_Modules/workspace.py` (the mark), `UI/Screens/chat_screen.py` (the section toggle says it is by hand). The size limit for `workspace.py` goes up by 17 lines.
- Test: `test_a_return_moves_focus_once` holds reconciliation open, widens the terminal, closes a dialog, makes the timer's call, reopens the section by hand with the Inspector open, and returns a second time. Its wide case checks that a return through the real resume goes to the search.
- Also checked in the running app on a throwaway profile: Back to Console at 52x20, widen, open and close the command palette. Text typed after each step stayed in the message box. At 180x45 with the Inspector open, closing and reopening the Character section sent typing to its search and left the Inspector open.

Not covered: the replay also runs `_restore_console_workbench_focus`. If that lands while the Character list redraws, when nothing has focus, it picks the message box over the search. That was forced on dev and seen once unforced, and has its own cause. A wide return that lands in the same redraw may also find no search box and stay pending; review suspected that, and it has not been seen.
<!-- SECTION:NOTES:END -->
