---
id: TASK-70081
title: Keep the character search focused when Console resumes during a list redraw
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 07:50'
updated_date: '2026-12-30 07:50'
labels:
  - console
  - focus
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Back to Console from Library or Roleplay, in a terminal wide enough for the Context rail, puts focus in the character search. Sometimes it ends in the message box instead, and the next keys go to the message. It happens when Console restores focus while the Character list redraws. The race is rare in use, but it also fails UI Fast Lane on pull requests that do not touch this code. ADR required: no. Reason: a focus fix inside one widget and its two callers; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Console resume that lands while the Character list redraws leaves focus in the character search
- [x] #2 A return that lands in such a redraw ends in the character search and does not stay pending
- [x] #3 Focus the user moves during the redraw stays where the user put it
- [x] #4 In a terminal too narrow for the rail, a return still ends in the message box
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold the list redraw open in a test and run Console's focus restore, and then the return itself, inside it
2. Let the list say that it holds focus for a redraw, and let the return hand its focus to that redraw
3. Run the return, resume and Character list tests
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
While the Character list redraws, nothing has focus: the list drops it before the old search box is removed and puts it back in the new one. Console's own focus restore, which every resume runs, took that for lost focus and chose the message box. The list then respected that as the user's move. The list now says that it holds focus for a redraw (`focus_restore_pending`), and the restore leaves focus alone until the redraw ends.

The case TASK-48790 only suspected is real too, in two forms. A return that landed after the old search box was gone stayed pending, so a dialog closed much later could take focus from the message box. A return that landed just before gave focus to the old box, and focus then went to a neighbouring button with it. The return now hands its focus to the redraw (`claim_search_focus`).

`_pending_focus_restore` is now the one place that names what a redraw will focus; moving focus out of the list clears it, so the user's own move wins. The redraw sets focus at once instead of queueing it, because a queued move left the same gap open.

The redraw also scrolls the control it focuses into view. The new box has no size when it gets focus, and Textual drops a scroll to such a widget, so on a short screen (80x24) the search could have focus and stay out of view.

- Changed: `Widgets/Console/console_character_context.py`, `UI/Screens/chat_screen.py`, `UI/Console_Modules/workspace.py`. The size limit for `workspace.py` goes up by 4 lines.
- Tests: `test_a_focus_restore_during_a_list_redraw_leaves_the_search_its_focus` and `test_a_return_that_lands_in_a_list_redraw_reaches_the_new_search` hold the redraw open. Eight of their ten cases fail on the old code; the other two guard behaviour that already worked. `test_a_refreshing_redraw_without_rows_does_not_lose_the_focused_group` also fails there. The older return test now also runs with eager tasks, as the app does.
- Code review (Opus) found no serious problem. Fixed from it: a focused row or group no longer loses focus when "Refreshing…" is shown, a redraw that is only scheduled counts too, and a list that is hidden does not hold focus.

Not covered, and there before this change: a list redraw under a dialog or another screen moves focus off the search, and after a search is cleared, a reload can prefer the group that was open before the search. Textual's own auto-focus on a resume can also land in a redraw; that window is a single event.
<!-- SECTION:NOTES:END -->
