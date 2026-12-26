---
id: TASK-48991
title: Name what is pending when a Console test waits out its attach
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 22:30'
labels:
  - tests
  - console
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-12-25 (UTC) `test_an_enter_deferred_behind_a_send_never_sends_another_tab_draft` failed once in UI Fast Lane (10): the Console did not finish attaching within 30 s. That lane feeds the required check, so the failure can block unrelated PRs. The stall could not be reproduced without injecting a failure, and the CI log only says `timed out waiting for <function ...>`. The next occurrence should say which part of the attach was stuck.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A start-up wait that runs out names the pending Console work, whether the reconcile is running, its retries, and the config refusals
- [x] #2 A test fails if that detail is dropped from the shared start-up wait
- [x] #3 The wait's condition and its 30 s limit are unchanged
- [x] #4 The task records what was ruled out and what could still explain the CI failure
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the CI log and trace every path on which the attach can stop.
2. Force each path and compare its result with the CI failure.
3. No natural cause was found, so only make the shared wait report its state.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The cause of the CI failure was not found.** This change only makes the shared wait (`ready_console`, used by the Console send tests) report its state when it runs out. The condition, the 30 s limit and all product code are unchanged.

CI evidence (run 51721993778, job 159903047300): the wait began about 2.7 s into the test, so this was a stall, not a slow start. The only error was the timeout. No worker had failed, tear-down took 1.03 s, and the next two tests passed. None of 45 other failed UI jobs checked shows it.

Tried on the old code, on a loaded Mac:

| Condition | Result |
|---|---|
| The test alone; the test after the lane's preceding file | passes |
| 28 mounts under a one-thread pool, delayed thread jobs, contended config or storage locks, a stalled loop, or a mix | all attached, in 4.9 s or less |
| Config rebuild lock held for 12 s | attaches within the 30 s limit |
| Resume step raising for 1 s | recovers (2.2 s; the loaded Mac spread the retries past 1 s) |
| Resume step raising for 8 s | fails with CI's message |

Both resume rows raise from `on_screen_resume` inside the reconcile, after the first full sync completed; the time runs from the first such call.

- The last row is the one route found with CI's exact shape. The reconcile swallows an exception, retries three times (0.05, 0.1 and 0.2 s apart), then gives up until the next screen resume. Once the first full sync has completed, nothing re-arms it on a Console that stays visible, even after the cause clears. (If the first sync itself raised, a later full sync that completes re-arms it.) The limit is deliberate: `test_persistent_attach_sync_failure_has_bounded_backoff_and_resume_retry` pins it. The exception was injected: no unforced one was seen, so this does not explain the CI failure.
- Two more mounts failed before attaching, with `ConsoleExecutionBusy`: the probe had delayed the previous app's clean-up, which still held the execution lock. That kills the app with `WorkerFailed`, which CI did not show.
- PR 4402 (TASK-48721) shortens the retry wait after a busy lock. It does not touch this route and is not shown to fix the failure.
- If the wait runs out again, read `first sync complete` first. True with `exhausted=True` points at that route; True with neither `exhausted` nor a running reconcile points at a dropped reconcile. False means no full sync has completed: `exhausted=True` means the first sync itself kept raising, any non-zero `refusals` points at the config read (the count restarts at 1, so it need not be high), and zero at a sync that was held, paused or stuck.

Changed: `Tests/UI/test_console_send_acknowledgement.py`.
<!-- SECTION:NOTES:END -->
