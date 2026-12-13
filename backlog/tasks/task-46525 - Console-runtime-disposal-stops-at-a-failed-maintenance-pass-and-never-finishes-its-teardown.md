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
Found by the TASK-46192 review. `ConsoleRuntime._dispose_owned` (`tldw_chatbook/Chat/console_runtime.py`, around 6667-6680) re-raises the error of a trace-maintenance pass still in flight when disposal reaches it. It raises before the rest of its teardown runs:
- `begin_shutdown`
- the goals shutdown
- the voice worker `aclose`
- turn cancellation
- closing the canvas and provider gateways and the execution capacity
- `detach_view`

A repeated `dispose()` raises the same stored error again; `Tests/Chat/test_console_trace_maintenance_parking.py` pins that the error is "never discarded". So that teardown never runs.

With a real file-backed DB, a retryable pass error that overlaps disposal (for example `database is locked` past the busy timeout) does the same in the shipped app. This is the product side of the "Native app workers remain uncertain; config retirement refused" teardown that TASK-46192 saw.

Later steps in the same function already log and continue ("app exit must keep progressing"), and the `wake_fence_error` handling keeps its error until the end.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A maintenance pass error that overlaps disposal no longer stops the rest of `_dispose_owned`: every later teardown step runs
- [ ] #2 The maintenance error is still surfaced, raised after the teardown completes, and is never silently discarded (the parking test's guarantee holds)
- [ ] #3 A test injects a failing in-flight maintenance pass at disposal and proves both: the later steps ran, and the error was raised at the end; it fails before the change
<!-- AC:END -->
