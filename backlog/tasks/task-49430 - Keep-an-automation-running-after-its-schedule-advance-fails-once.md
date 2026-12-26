---
id: TASK-49430
title: Keep an automation running after its schedule advance fails once
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 00:45'
labels:
  - scheduling
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a scheduled automation is dispatched, its run row is inserted before the schedule is advanced. If that advance fails once (for example a locked database), or the app stops in between, the automation keeps its past run time. Every later dispatch then finds the existing run for the same slot and stops there, so the automation never runs on schedule again until the user edits it, and nothing tells them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria

<!-- AC:BEGIN -->
- [x] #1 After one failed schedule advance, the next dispatch of the same slot moves the automation to its next run time
- [x] #2 That dispatch does not execute the slot or add a second run for it, and the following slot runs normally
- [x] #3 A stale queued copy of an automation does not overwrite the next run time of one that has since advanced or been edited
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a test that fails the advance once and dispatches the same slot again.
2. Finish the missed advance where the duplicate slot is detected, only while the stored row still has that slot and version.
3. Cover the stale-row cases, run the scheduling suite and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Reproduced first: with one failed advance, dispatching the same slot again left `next_run_at` in the past.

- `_dispatch` in `Scheduling/scheduler/handlers/automation_handler.py` now finishes the missed advance when the slot turns out to have a run already, and asks the queue to reload. It does not execute the slot or add a run. This also frees automations that are already stuck, and covers a dispatch that was cancelled or cut off by an app exit before the advance.
- It advances only while the stored definition still has the queued row's `next_run_at` and version, because queue rows are snapshots and may be older than a user's edit. Removing either check fails one test.
- The missed slot itself is not run; its failed run stays in the history. The retry happens at the next queue reload, up to about 30 minutes later.
- Left as is: an edit saved between that check and the write (milliseconds) can still be overwritten. The normal advance has the same gap without any check; closing both needs a conditional UPDATE in the database layer.
- Tests: `Tests/Scheduling/test_automation_handler.py`, 23 passed on 2026-12-25 (branch from `dev` 03ada2ae09). In all of `Tests/Scheduling`, 10 other tests failed on a heavily loaded machine: 8 in `test_scheduler_heartbeat.py` and `test_task_run_ledger.py` fail the same way on plain `dev`, and 2 in `test_scheduler_loop.py` passed when rerun.
<!-- SECTION:NOTES:END -->
