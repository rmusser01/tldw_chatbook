---
id: TASK-44744
title: Console disposal can retire AgentRuns while a cancelled wake delivery's read
  still runs on its thread
status: To Do
created_date: 2026-12-05 01:58
labels:
- follow-up
- console
- tests
priority: medium
references:
- tldw_chatbook/Chat/console_fleet_wake.py
- tldw_chatbook/DB/base_db.py
- tldw_chatbook/Chat/console_runtime.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Console runtime disposal joins its wake-delivery tasks before it retires AgentRuns (TASK-42028), so that no delivery still holds an AgentRuns handle. A cancelled delivery breaks that. `ConsoleFleetWakeCoordinator.dispose()` cancels each in-flight delivery; `_deliver` swallows the `CancelledError` and its task ends. But a read it was awaiting through `run_owned_db_call` (a bare `asyncio.to_thread`) keeps running on its worker thread. Disposal then finds that handle in use: `close_idle_connections` returns False and `_dispose_owned` raises `SqliteRetirementIncomplete("sqlite_retirement_incomplete:AgentRuns")`. At a real quit this is logged and the handle closes with the process (ADR225). In the test harness it is a teardown error, and the conftest refuses config retirement.

Seen in TASK-43600 (2026-12-05): `Tests/UI/test_console_automatic_work_pause.py::test_mount_seed_discovers_saved_results_without_badges` failed at teardown in 4 of 12 runs of the file on its own. A stack dump taken when `close_idle_connections` refused showed a worker thread inside `automatic_work.pending_progress_sources` opening its AgentRuns connection, called from `_deliver` (`Chat/console_fleet_wake.py`, the `run_owned_db_call(ledger._db, ledger.pending_progress_sources, ...)` call). TASK-43600 made that test wait for the delivery to end; the product gap remains. `Tests/UI/test_console_fleet_wake_wiring.py`'s mount-claim test leaves while a delivery may still run, in the same shape.

The UI already has the pattern for this: `owned_display_read` (`UI/Console_Modules/view_workers.py`, TASK-33620.15.4) shields the read and, on cancellation, waits for the executor callback to end before re-raising. `Chat/` must not import `UI/`, so a shared helper would live with `run_owned_db_call` in `DB/base_db.py`.

A related path to check: the mount seed runs `ConsoleFleetWakeCoordinator._seed_owned_history` as a screen worker (group `console-fleet-seed`, `UI/Console_Modules/wiring.py`), and it reads AgentRuns through a bare `run_owned_db_call` too. That group is not in `UI/Console_Modules/view_workers.py`'s `_GROUPS`, so a cancelled seed worker's read may also outlive it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When Console disposal cancels a wake delivery that is inside an AgentRuns call, disposal still retires AgentRuns, with no SqliteRetirementIncomplete
- [ ] #2 A test holds a wake delivery inside an AgentRuns read when disposal starts, and is red without the fix
- [ ] #3 Every AgentRuns call started by a wake delivery has ended before disposal retires AgentRuns, including after the delivery was cancelled
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
