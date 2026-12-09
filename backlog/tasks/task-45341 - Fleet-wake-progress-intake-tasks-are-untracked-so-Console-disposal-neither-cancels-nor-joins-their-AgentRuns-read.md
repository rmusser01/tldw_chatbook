---
id: TASK-45341
title: Fleet wake progress-intake tasks are untracked, so Console disposal neither
  cancels nor joins their AgentRuns read
status: Done
assignee:
- '@claude'
created_date: 2026-12-06 20:57
labels:
- follow-up
updated_date: 2026-12-09 22:11
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ConsoleFleetWakeCoordinator._schedule_progress_intake starts _intake_progress with loop.create_task and keeps no reference. Each one reads AgentRuns (progress_source_conversation) through a bare run_owned_db_call. dispose() cancels only _delivery_tasks, and runtime disposal joins only those, so an intake read in flight at quit can still hold its AgentRuns handle when disposal retires the file. Found while fixing TASK-44744; not reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Console disposal ends or joins every in-flight progress-intake AgentRuns read before it retires AgentRuns
- [x] #2 A test holds a progress intake inside its AgentRuns read when disposal starts, and is red without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Test first (Tests/Chat/test_console_fleet_wake.py, beside TASK-44744's delivery test): ConsoleRuntime.dispose with a progress intake held inside ledger.progress_source_conversation on its worker thread; the read is released 0.1 s after the intake's cancel if it still waits, else only after AgentRuns retirement was tried. Record the red on unchanged code.
2. ConsoleFleetWakeCoordinator: keep intake tasks in a set under the registry lock (as _attempt keeps _delivery_tasks), drop each when it finishes, cancel them in dispose().
3. Route the intake's progress_source_conversation read through run_owned_db_call_to_end; nothing else in the intake changes (what it reads, when it is scheduled, its error handling).
4. ConsoleRuntime._dispose_owned adds the intake tasks to the bounded drain beside the delivery tasks.
5. Green; repeat the new test; covering tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Summary: progress intakes are now tracked like wake deliveries. dispose() cancels them, Console runtime disposal joins them in the same bounded drain before it retires AgentRuns, and a cancelled intake ends only after its AgentRuns read has returned.

Changes:
- Chat/console_fleet_wake.py: _schedule_progress_intake keeps each intake task in _intake_tasks under the registry lock (a task created after disposal is cancelled at once, as _attempt does for deliveries) and drops it when it finishes (_forget_intake_task). dispose() cancels intakes with the deliveries. _intake_progress reads progress_source_conversation through run_owned_db_call_to_end; what it reads, when it is scheduled and its error handling are unchanged.
- Chat/console_runtime.py: _dispose_owned adds _intake_tasks to the drain beside _delivery_tasks and _fenced_delivery_tasks.
- Tests/Architecture/test_module_size_ratchet.py: console_runtime.py re-pinned 7212 -> 7214 (measured; the drain line and its comment).
- Tests/Chat/test_console_fleet_wake.py: test_dispose_retires_agent_runs_after_a_cancelled_progress_intakes_read_ends. It holds an intake inside progress_source_conversation (a threading.Event gate holding an AgentRuns connection) when ConsoleRuntime.dispose starts; the read is released 0.1 s after the intake's cancel if the intake still waits, else only after retirement was tried, so an untracked intake fails every run.

How criterion #1 holds past the grace: the drain is the existing bounded one (CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS), and quit does not wait past it (coordinator's TASK-45340 ruling). An intake read still running then stays registered with the coordinator. While it holds its AgentRuns connection, which is the case the test covers, close_idle_connections finds that handle in use, so retirement is refused and not performed: the file is not closed under the read. In every case a still-registered read makes AgentRuns retirement incomplete, and the refusal names it by category, `sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)` (TASK-45340, same branch). One edge is narrower: a read registered but not yet holding a connection (still queued for a worker thread when the grace ends) does not block close_idle_connections, so the idle handles are closed while it waits, and when it runs the store can open a fresh per-thread handle for it. Retirement is still reported incomplete and names the intake (the still-registered rule).

Evidence (2026-12-09, branch arch/fu-wake-dispose2, not rebased onto newer dev):
- Red on unchanged code: SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns (console_runtime.py:7028, raised from the test's await runtime.dispose()).
- Negative control: tracking kept, the read put back on bare run_owned_db_call: red with the same refusal (the cancelled intake ended while its read ran). Restored.
- Green, then 10/10 serial runs of the new test.
- Covering Chat files (test_console_fleet_wake, test_progress_wakes, test_saved_progress_close, test_console_runtime_shutdown, test_console_fleet_wake_safety/_staleness/_view_mark, test_fleet_wake_retry, test_automatic_wake_budget/_dispatch/_recovery/_scheduling, Performance/test_console_fleet_recovery_shutdown; -n 4 --dist loadfile): 178 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
