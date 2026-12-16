---
id: TASK-46528
title: Plugin calls queued around the worker stop can hang or raise RuntimeError
status: Done
assignee: []
created_date: '2026-12-13 22:16'
labels:
  - plugins
  - lifecycle
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-46512, and corrected by its review round 1. The first text blamed only agent-thread calls that arrive after a successful finalize. Those are already refused with a typed error by `_start`'s `_require_open`.

The real window is a call accepted before the worker loop's stop and queued, or about to be queued, while close runs:
- a terminal call (`settle_data_user`, `complete_run`, hook `settle_process`) admitted while the service is closing;
- a `_call` or `_call_from_agent` whose start had already landed when close began.

`loop.stop()` ends the batch in hand. Such a call's first step, or its done callback, can fall in the next batch, which never runs, so the caller waits for good; an agent thread's `.result()` has no timeout. A call queued after the loop has closed raises `RuntimeError('Event loop is closed')`. TASK-46512's first fix made this worse by stopping the loop as soon as finalize returned. `complete_run` drops its live run before its terminal settle, so a close can pass `plugin_owned_work_not_drained` while that settle is in flight.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A call accepted before the worker's stop, from the event loop or an agent thread, either runs or resolves with a typed `PluginUnavailable`. It never hangs and never raises `RuntimeError`. (Reworded 2026-12-13: it said "a call from an agent thread after close begins", which `_start` already refused.)
- [x] #2 Tests queue such a call during finalize and resume a waiter after the loop has closed, and fail before the change. (Reworded 2026-12-13: it said "after a successful finalize", which could not fail before any change.)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Turn the review's probes into bounded tests: a terminal call queued during a held finalize (event loop and agent thread), and a waiter whose start landed before close that resumes after the loop has closed.
2. Drain the worker loop after its stop, so queued calls are refused and still resolve.
3. Check admission and queue each call under the lock that marks the service closed.
4. Run a control for each change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed on branch `arch/bl-plugin-close-startup` together with TASK-46512's review round 1; the details and controls are in TASK-46512's notes.
- `_worker` drains the loop after its stop with `_settle_queued`, so every queued `_invoke` is refused and resolves its caller.
- `_submit` checks admission and queues each call under the lock that marks the service closed, so a call that comes later is refused with `PluginUnavailable` instead of reaching a stopped or closed loop.
- Tests in `Tests/Plugins/test_service_startup_cancellation.py`:
  - `test_a_terminal_call_queued_during_finalize_still_resolves[event-loop]` and `[agent-thread]` hung on 09fda3f55b and fail without the drain.
  - `test_a_waiter_whose_start_landed_before_close_is_refused` raised `RuntimeError('Event loop is closed')` on 09fda3f55b and fails without the admission check in `_submit`.
<!-- SECTION:NOTES:END -->
