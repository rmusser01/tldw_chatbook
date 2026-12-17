---
id: TASK-47700
title: 'Roleplay Resume chat''s opening state can stick when activate is not callable'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - roleplay
  - bug
dependencies:
  - TASK-33910.62
references:
  - tldw_chatbook/UI/Persona_Modules/personas_conversations_controller.py
  - tldw_chatbook/UI/Screens/personas_screen.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`_resume_in_console` (personas_conversations_controller.py ~1135) sets `_resume_cancellation` (~1181) before it binds `activate` (~1182-1186). Two paths can then leave it set:
- The `not callable(activate)` return (~1187-1190).
- A callable descriptor with no `__get__`, which raises outside the try. This path also leaves the attempt's `_resume_in_flight_attempts` entry behind, and the `run_worker` default exit_on_error would take the app down.

While `_resume_cancellation` is stuck, `resume_opening` stays True, so from any work-pane focus or from no focus Escape runs only its rung 2, cancel (`roleplay_frame_state.escape_rung`; `action_roleplay_escape`, personas_screen.py ~17346), and `cancel_resume()` only sets the stuck event again. Editor cancel, transcript back, leaving a work-pane field and back to the list all stop working until another resume clears the field; from the items list and its search box, Escape still clears the search and the marks. Before Roleplay frame B3 (TASK-33910.5, PR #3981), dev's `action_personas_escape` returned as soon as `cancel_resume()` was True, so every Escape did nothing; B3 narrowed that to the work pane and added the footer's `esc cancel`, which stays up in that state. Both paths are effectively unreachable today, because the real app's activation method is a plain function. It exists on dev; the burn-down does not fix it. TASK-33910.62 only makes B3's footer show the stuck state at once and edits the same lines, so this lands after it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Renumbering provenance

Filed 2026-12-10 as TASK-46110 on the unmerged B3 follow-up filing branch (`chore/b3-followup-burndown-new-tasks`). TASK-46110 reached dev first on 2026-12-12 as the private-SQLite helper distribution-audit task (5e4a158bfc), which dev's code already cites, so this task renumbers to TASK-47700 (2026-12-17, per the TASK-19601 rule). Nothing else cited the old id.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `_resume_cancellation` is set only once `activate` is bound and callable
- [ ] #2 Every early return, and a binding that raises, leaves `_resume_cancellation` clear and drops the attempt's `_resume_in_flight_attempts` entry
- [ ] #3 Tests with a non-callable bound activate and with a raising binding pin #1 and #2, and show the next Escape reaching its next action (named mutation)
<!-- AC:END -->
