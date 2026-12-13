---
id: TASK-46512
title: Plugin service close during startup strands waiters and half-closes
status: To Do
assignee: []
created_date: '2026-12-13 02:25'
labels:
  - plugins
  - lifecycle
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A review of TASK-45977 found three problems in `PluginService` shutdown that are the same on dev. A probe showed the first; the second and third come from reading the code and have not been reproduced:
- A waiter that is not cancelled hangs forever if `aclose` runs while the worker is starting. Close stops the worker loop in the same batch as the waiter's `run_coroutine_threadsafe` callback, so `_invoke` never runs. The probe logged "Task was destroyed but it is pending!", "coroutine '_invoke' was never awaited" and "RuntimeError: Event loop is closed". `_ordinary_calls` is only checked inside `finalize`, and `finalize` is skipped while the start is in progress.
- An `aclose` cancelled while it awaits `finalize` leaves `_closing=True` and `_closed=False`, and the worker loop keeps running until someone retries `aclose`.
- `finalize` (`usage.shutdown()`) is skipped for a start that lands after close has begun.

The reviewer's probes are in `/private/tmp/claude-501/s/100002625798/scratchpad/rv4169/` (`live_waiter*.log`, `probe.py`); that location is temporary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A call waiting on the worker start when close begins either runs or is refused with a typed error; it never hangs
- [ ] #2 A close cancelled during finalization leaves the service either fully closed or retryable, never with a running worker behind a closing service
- [ ] #3 A start that lands after close began is finalized or refused, never left running without its usage shutdown
- [ ] #4 Each of the three has a test that fails on the code before its fix
<!-- AC:END -->
