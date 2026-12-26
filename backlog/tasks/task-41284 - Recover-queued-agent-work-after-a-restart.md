---
id: TASK-41284
title: Recover queued agent work after a restart
status: Done
created_date: 2026-12-23 02:50
dependencies:
- TASK-41283
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The app can close between an agent starting, its request being written and its result arriving. After a restart the user must still find the result, and nothing may run twice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a restart a finished result with its transcript row is delivered once.
- [x] #2 If the row is missing or does not match, the result stays visible with the notice "Delegated request could not be restored", and nothing is delivered or overwritten.
- [x] #3 Work that was cut off, or that has no confirmed end, is shown for review and starts nothing.
- [x] #4 A saved queued agent can be continued only by the work it belongs to. Any other attempt is refused before its text is read or a model is called.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Startup discovery finds a queued agent's confirmed result, which has no parent run.
2. The ledger's recovery takes queued work of an earlier owner without a confirmed end to the existing `review_required` / `interrupted_work` state.
3. After recovery and before any delivery, check the saved request row of each owed result against its receipt (ID, chat, parent, role, origin, run). A missing or different row, or a missing reply between them, puts the chain in review as `queued_request_missing`.
4. Show both states with the existing pause notice; the second one reads "Delegated request could not be restored".
5. `send_to_agent` continues a finished queued agent, or one its wake started, only for an automatic turn of the same chain while the chat shows its messages. Check before the saved transcript is copied and again just before the launch.
6. Tests first, on a real restart: new database handles, a new store and the launch entry point.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
After a restart, a finished queued agent delivers its result once, and anything unproven waits for the user.

- **Finished.** Launch discovery no longer needs a parent run for a queued agent with a confirmed end. The result then follows the branch rule of TASK-41283.
- **No confirmed end.** The ledger's `recover()` now covers queued runs of an earlier owner that never settled, and puts their chain in the existing `interrupted_work` review.
- **Request missing or changed.** `review_after_restart` compares each owed result's receipt with its saved row before any delivery. A mismatch, or a missing reply in between, becomes `queued_request_missing` with the notice "Delegated request could not be restored". Nothing is written to the chat.
- **Continuing a saved agent.** `send_to_agent` accepts one only from an automatic turn of the same chain while the chat shows its messages. It is checked before the transcript is read and again just before the launch.

Not in this change: a retained run whose row is only in a Temporary Chat's private store counts as ordinary work here. That belongs to TASK-41285.

Files: `DB/automatic_work.py`, `DB/queued_run_storage.py`, `Chat/console_queued_projection.py`, `Chat/console_queued_wake.py`, `Chat/console_fleet_wake.py`, `Chat/console_launch_wake.py`, `Agents/automatic_work_runtime.py`, `Agents/fleet_coordinator.py`, `Agents/agent_run_tools.py`, `UI/Console_Modules/agent.py`.

Checks (2026-12-23, `feat/queued-delegation`, merge base ea7c6ad61f):
- `Tests/Chat/test_console_queued_recovery.py` (23, on new database handles, a new store and the launch entry point) and `Tests/Agents/test_queued_continuation.py` (8). All but one control in each file were seen failing first.
- In the running app, on a sandboxed scratch profile with a stand-in model, killed with SIGKILL and started again: a result held on another branch was still waiting, uncharged, and was delivered once on return with one model call. An agent cut off mid-reply made no call; its chat showed the request again, and the Inspector showed Agents "Paused".

Second independent review (2026-12-23), fixed: a pause the user can act on is now named before old interrupted work.

Known: nothing lets the user dismiss the "Paused" notice of an agent whose end was never confirmed, so it returns at every start.
<!-- SECTION:NOTES:END -->
