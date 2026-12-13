---
id: TASK-46525
title: Console runtime disposal stops at a failed maintenance pass and never finishes its teardown
status: To Do
assignee: []
created_date: '2026-12-13 19:20'
labels:
  - console
  - lifecycle
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the TASK-46192 review. `ConsoleRuntime._dispose_owned` (`tldw_chatbook/Chat/console_runtime.py`, around 6667-6680) re-raises any exception stored in the legacy trace-maintenance task when disposal reaches it. That can be:
- a pass still in flight that fails;
- a loop that had already died before disposal, for example a missing GC worker raising `ImportError`, as `test_a_missing_physical_worker_fails_the_loop_before_any_pass` pins.

It raises before the rest of its teardown runs (line refs at 770e39aea2):
- the execution capacity close (6697);
- `detach_view` (6698);
- the canvas gateway `aclose` (6720);
- `begin_shutdown` (~6762);
- the goals shutdown;
- the voice worker `aclose` (6779);
- turn cancellation;
- the provider gateway close (~6976).

A repeated `dispose()` raises the same stored error again. `Tests/Chat/test_console_trace_maintenance_parking.py` pins that such an error is "never discarded" (around line 623). So that teardown never runs.

With a real file-backed DB, a retryable pass error that overlaps disposal (for example `database is locked` past the busy timeout) does the same in the shipped app. This is the product side of the "Native app workers remain uncertain; config retirement refused" teardown that TASK-46192 saw.

A known maintenance result is different from a failure boundary. Once the worker of a failed pass has returned, or the loop has died, nothing of it still runs: the rest of the teardown can run safely and the error can be raised at the end. `MaintenanceReturnUnknown` (`tldw_chatbook/Chat/console_trace_maintenance.py`, raised around 2214) is not such a result. Its worker was cancelled and its thread may still be running against the DB, so it must keep stopping downstream disposal.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A stored maintenance task exception whose worker has returned (a failed pass, in flight at disposal or earlier, or a loop that died before disposal) no longer stops the rest of `_dispose_owned`: every later teardown step runs. `MaintenanceReturnUnknown` (worker cancelled, its thread possibly still running) still stops downstream disposal
- [ ] #2 The maintenance error is still surfaced, raised after the teardown completes, and is never silently discarded (the parking test's guarantee holds)
- [ ] #3 Tests inject a failing in-flight maintenance pass at disposal, and a maintenance loop that died before it, and prove for each that the later steps ran and the error was raised at the end (each fails before the change); a third proves `MaintenanceReturnUnknown` still stops downstream disposal
<!-- AC:END -->
