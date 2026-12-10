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
- Past the grace (ruling, after TASK-45340's fence): Chat/console_runtime.py _dispose_owned reads the coordinator's registered calls right after close_agent_runs() and skips retire_agent_runs_db when any remain, so retirement is incomplete without closing a handle. console_runtime.py re-pinned 7223 -> 7222 (measured).
- Tests/Chat/test_console_fleet_wake.py: test_a_queued_intake_read_past_the_grace_keeps_agent_runs_unretired, the queued-read edge. A stand-in for run_owned_db_call_to_end keeps the intake's read registered but not started on a worker thread, and, like the real call, does not give up on a cancel. dispose(timeout_seconds=0.2) must refuse with `(fleet-wake intake)`, attempt no retirement and close no AgentRuns handle (the registry's handle count is unchanged). Released after disposal returns, the read runs and the handle count is unchanged again: it closed the handle it opened.
- Tests/Chat/test_console_fleet_wake.py: test_dispose_retires_agent_runs_after_a_cancelled_progress_intakes_read_ends. It holds an intake inside progress_source_conversation (a threading.Event gate holding an AgentRuns connection) when ConsoleRuntime.dispose starts; the read is released only once disposal's drain (_bounded_wait) is waiting on the intake task and the intake has been cancelled; otherwise only at the retirement fence, where the intake is still registered. So an intake that disposal does not join fails every run. (A review finding replaced an earlier fixed 0.1 s delay after the cancel, which did not prove the drain joined the intake.)

How criterion #1 holds past the grace (coordinator ruling, 2026-12-09): the drain is the existing bounded one (CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS), and quit does not wait past it. After the TASK-45340 fence, disposal checks the coordinator's registered AgentRuns calls. If an intake read is still registered, whether running or still queued for a worker thread, disposal does not retire AgentRuns at all: no handle is closed, and retirement is reported incomplete as `sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)`. So AgentRuns is never retired while an intake read is in flight. With nothing registered, retirement runs as before.

Evidence (2026-12-09, branch arch/fu-wake-dispose2, not rebased onto newer dev):
- Red on unchanged code: SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns (console_runtime.py:7028, raised from the test's await runtime.dispose()).
- Negative control: tracking kept, the read put back on bare run_owned_db_call: red with the same refusal (the cancelled intake ended while its read ran). Restored.
- Green, then 10/10 serial runs of the new test.
- Queued-read edge, on the branch head before the skip: test_a_queued_intake_read_past_the_grace_keeps_agent_runs_unretired red, AssertionError: AgentRuns was retired under a queued read. With that assertion removed temporarily, it was red on the handle count instead: `a handle was closed`, assert 0 == 1. Green after the skip; serial repeats and covering runs are listed in TASK-45340's evidence.
- Covering Chat files (test_console_fleet_wake, test_progress_wakes, test_saved_progress_close, test_console_runtime_shutdown, test_console_fleet_wake_safety/_staleness/_view_mark, test_fleet_wake_retry, test_automatic_wake_budget/_dispatch/_recovery/_scheduling, Performance/test_console_fleet_recovery_shutdown; -n 4 --dist loadfile): 178 passed.
- Drain-join release (review follow-up, 2026-12-09): with the drain join removed (the `drain_tasks.update(_recovery_owner._intake_tasks)` line, a temporary edit, restored), the intake test failed with `SqliteRetirementIncomplete: sqlite_retirement_incomplete:AgentRuns (fleet-wake intake)`. Green, then 10/10 serial runs, and the covering set, as recorded in TASK-45340's evidence.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
