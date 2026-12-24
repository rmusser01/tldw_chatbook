---
id: TASK-48452
title: Stop repeating the Paused notice for reviewed agent work
status: Done
created_date: 2026-12-23 17:50
dependencies:
- TASK-41284
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/137-queued-console-agent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
If the app closes before the end of a queued agent is confirmed, the next start shows a "Paused" notice. Nothing recorded that the user had dealt with it, so it came back at every start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The notice is shown at each start until the user has opened View all runs for that chat.
- [x] #2 After that it goes away at once and does not return at a later start.
- [x] #3 The run, its result and its chat stay as they were, and nothing is started.
- [x] #4 A run list that could not be loaded does not count as reviewed.
- [x] #5 A notice raised while the app is running closes the same way without a restart.
- [x] #6 A run the list did not show, or showed before it ended, keeps its notice.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through the mounted Console: notice, View all runs, close, next recovery.
2. Record the review on the run without a schema change.
3. Leave reviewed runs out of the recovery query and drop the pause that is showing.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Opening **View all runs** is what the notice asks for, so closing that list after it loaded is the review.

- The run's `wake_delivered_at` records it. No wake can carry a run without a confirmed end, so that stamp was always empty there, and no schema change is needed.
- The history dialog keeps the runs it listed, with the status shown. Only those are recorded, and only if the status is still the same.
- `unconfirmed_queued_work` leaves stamped runs out. `close_unconfirmed_review` drops the pause in memory, unless the same work chain still has results waiting. A review cut off between its record and the pause is finished by the next one.
- The chain itself stays in `review_required`, so nothing can start from it.
- The queued-agent branch later began to raise the same notice during a session. The review therefore covers every chain whose notice is showing, in the store that holds it, and skips an agent of this app run that has not ended.

Files: `DB/queued_run_storage.py`, `Chat/console_queued_wake.py`, `UI/Console_Modules/agent.py`, ADR-137, `Docs/User_Guide/console/agent-runs-and-tools.md`.

Criterion 5 is covered by `test_looking_at_an_end_from_this_app_run_closes_its_notice`. The code also handles a Temporary Chat's private store, but no notice is shown in such a chat: its Agent section has no chat identity (TASK-48480). An earlier wording of this criterion claimed otherwise.

Criterion 6 came from the code review of 2026-12-24: closing the list used to clear every notice of the chat. It is covered by `test_an_end_the_list_did_not_show_is_still_announced`, `test_the_list_knows_which_runs_it_showed` and the mounted test below.

Checked: `Tests/UI/test_console_automatic_work_pause.py::test_reviewed_unconfirmed_work_is_not_announced_again` drives the mounted Console. It failed before the change, with the notice still there after the list was closed, and passes now. The case of a list that cannot be read was added after the fix. There, "the next start" is a second `recover()` in the same process. The running app was checked too, in a scratch profile with one seeded cut-off run: it showed Paused after a restart, the notice went when View all runs was closed, and it stayed gone after another restart.
Checked again in the running app on 2026-12-24 (scratch profile, the cut-off run behind 50 newer ones): closing page 1 kept the notice, closing page 2 ended it.
<!-- SECTION:NOTES:END -->
