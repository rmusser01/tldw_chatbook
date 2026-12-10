---
id: TASK-46110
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

On dev, while `_resume_cancellation` is stuck, every Escape on the Roleplay screen does nothing. `action_personas_escape` (personas_screen.py ~16920) returns as soon as `cancel_resume()` is True, and the stuck event keeps it True. Editor cancel, transcript back, search clear and marks clear all stop working until another resume clears the field. The footer's `esc cancel` that stays up in that state is new with B3 (TASK-33910.5, PR #3981). Both paths are effectively unreachable today, because the real app's activation method is a plain function. It exists on dev; the burn-down does not fix it. TASK-33910.62 only makes B3's footer show the stuck state at once and edits the same lines, so this lands after it. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `_resume_cancellation` is set only once `activate` is bound and callable
- [ ] #2 Every early return, and a binding that raises, leaves `_resume_cancellation` clear and drops the attempt's `_resume_in_flight_attempts` entry
- [ ] #3 Tests with a non-callable bound activate and with a raising binding pin #1 and #2, and show the next Escape reaching its next action (named mutation)
<!-- AC:END -->
