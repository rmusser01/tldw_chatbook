---
id: TASK-45977
title: Plugins service shutdown raises CancelledError after a cancelled start
status: Done
assignee: []
created_date: '2026-12-12 03:25'
labels:
  - bug
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - backlog/tasks/task-45973 - UI-tests-hidden-behind-the-config-redirect-fail-for-other-causes.md
  - tldw_chatbook/Plugins/service.py
  - tldw_chatbook/app_lifecycle.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45973 (2026-12-12, base dev 2ea33145bc). Full-app size-matrix nodes fail in app teardown, not in their assertions:

- `Tests/UI/test_product_maturity_phase1_visual_audit.py::test_clean_run_top_level_visual_snapshots_survive_terminal_size` (compact, laptop, large)
- `Tests/UI/test_product_maturity_phase6_focus_visual_sweep.py::test_phase6_visual_chrome_survives_release_terminal_size_matrix` (compact, default, wide)

Every traceback: `app_lifecycle._shutdown` -> `_shutdown_console_runtime` -> `Plugins/service.py` `aclose` -> `if ready.done() and ready.exception() is None:` -> `concurrent.futures.CancelledError`.

Update, same day: once TASK-45973 re-pinned the two size-matrix destination tables to the current nav (Plugins joined it in 177a2936c7), the matrices visit Plugins and leave it again. After that, every size node of both matrices failed in this same `aclose` frame in serial macOS runs (6 of 6 in one run, 3 of 3 in a second, load about 16). Linux passed them in the one full run. So on macOS this defect, not load, now decides these 6 nodes.

Second update, after TASK-45973 rebased onto dev 3a9adfec6a (#4143, which changes nothing in Plugins or app shutdown): the failure follows timing, not the platform.

- Serial macOS, 3 runs: 5 of the 6 nodes fail in this frame every time (15 of 15); phase1 `compact` passes all 3.
- macOS at -n 4: 0, 2 and 6 of 6 in three runs.
- Linux CI image at -n 4 (no network, read-only tree): 0 of 6 in the first run, 6 of 6 in the second, all in this same `aclose` frame.

So the defect decides these nodes on both platforms; whether a run escapes it depends on whether the Plugins worker finishes starting before the matrix leaves Plugins.

By reading (not yet reproduced in isolation): `_call` awaits `asyncio.wrap_future(self._start(...))`. If that awaiting task is cancelled while the storage worker is still starting, asyncio cancels the shared `concurrent.futures.Future` `self._ready`. The worker's `ready.set_result(loop)` then fails and the worker exits, and `aclose` calls `.exception()` on a cancelled future, which raises. A later `await asyncio.wrap_future(ready)` in `aclose` would raise too (an `asyncio.CancelledError`, which `except Exception` does not catch). So one cancelled caller during startup makes the whole app shutdown raise.

<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancelling a caller that is waiting for the plugin worker to start does not cancel the shared readiness future, or `aclose` handles a cancelled readiness future without raising
- [x] #2 A regression test cancels a waiter during worker startup and shows `aclose` completes
- [x] #3 The 6 size-matrix nodes above pass on macOS and in a Linux run
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the cancelled-waiter path in isolation: hold the worker's start, cancel a waiting `_call`, then check the shared readiness future and `aclose`.
2. Stop a waiter's cancellation from reaching the shared readiness future, and make close tolerate a start that failed or was cancelled.
3. Re-run the six size-matrix nodes with TASK-45973's re-pinned destination tables.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause:** confirmed in isolation. `_call` awaited `asyncio.wrap_future(self._start(...))`. Cancelling that waiter cancels the shared `concurrent.futures.Future` `self._ready`, so the worker's `set_result` fails, the worker exits before its loop runs, and `aclose`'s `ready.exception()` raises `CancelledError`.

**Fix (`tldw_chatbook/Plugins/service.py`):**
- `_call` awaits the start through `asyncio.shield`, so one waiter's cancellation never reaches the readiness future every caller shares. `_retrieve_outcome` reads the wrapped future's outcome. `asyncio.shield` stops reading it once the waiter is cancelled, so without this a later start failure is logged as "never retrieved".
- `aclose` waits the same way, so a cancelled close never cancels the start either. Its own cancellation is re-raised. Because the service is already marked closed by then, `_stop_started_loop` stops the worker loop of a start that lands later, so the worker never runs on behind a closed service. A first round of review fixes waited on a thread instead (`_settled_loop`, at 3f120ad5a3). The review then found that a cancelled close left that executor thread blocked forever on a wedged start, which would hang interpreter exit.
- `_start` and `aclose` check `cancelled()` before `.exception()`.

**Tests (`Tests/Plugins/test_service_startup_cancellation.py`):**
- `test_a_cancelled_startup_waiter_leaves_readiness_and_close_intact` holds the worker at `PluginRuntimeOwner.try_acquire`, cancels a waiting `_call`, asserts the shared readiness future is not cancelled, and checks that `aclose` completes once the start settles. It runs on every platform.
- `test_after_a_cancelled_startup_waiter_the_next_call_runs` (`@managed_runtime`) checks that the next `_call` runs. The real runtime owner refuses every platform but 64-bit macOS.
- `test_a_failed_start_after_a_cancelled_waiter_still_closes` lets the start fail, closes, drops the service and collects garbage, then asserts nothing was reported "never retrieved". The check comes after the drop because the readiness future and a held failure traceback keep the waiter's wrapper alive until then.
- `test_a_cancelled_close_leaves_the_start_alone_and_stops_it_later` cancels `aclose` while the start is held. The start is not cancelled, and the worker thread ends after release.

**Controls (each run with only one change):**
- Dev's `service.py`: all 4 fail.
- No shield in `_call`: the first three fail.
- `_call` without `_retrieve_outcome`: only the never-retrieved test fails.
- The threaded close at 3f120ad5a3: only the cancelled-close test fails (the worker thread stays alive).
- With the fix: 4 passed.
- The `cancelled()` guards cannot be reached once the shield is in, so no test pins them.

**Runs (macOS, scratch-profile runner), at 2a963ece23:**
- `Tests/Plugins` at -n 4: 1300 passed and 3 failed. The 3 failures are dev reds that #4109 fixes.
- The six size-matrix nodes, with TASK-45973's re-pinned destination tables from `arch/bl-wlui-rest` laid over this tree: 6 of 6 in each of 3 serial runs, with no "never retrieved" log. The earlier fix (3bf4521fd2) passed them 6 of 6 in 5 serial runs.

**Linux (ubuntu:24.04 aarch64 container, Python 3.12.3, CI-like install, network off; run by another session on 2a963ece23, with the same two test files):**
- The six nodes, serial: with the fix, 18 of 18 at load 1 to 2 and 6 of 6 twice at load 27 to 29. Plain dev 02768d14b8: 5 of 18, and all 13 failures were `CancelledError`.
- The new tests: 3 passed and 1 skipped (the `@managed_runtime` one) in every run. With dev's `service.py` all 3 that run fail; the cancelled-close test fails with `TimeoutError`.
- Whole `Tests/Plugins`: the same 45 tests fail on both trees. 42 of them are the platform's runtime-owner refusal.
- No "never retrieved", "Task was destroyed", "never awaited" or "Event loop is closed" in the fix's logs.
- An earlier Linux run, on 3bf4521fd2, found the platform refusal behind the `@managed_runtime` split.


**Third review (2026-12-13), at 1e17bb0116:**
- **M1. `aclose` caught `BaseException`.** That swallowed `GeneratorExit`, so a close whose coroutine was closed while it waited for the start went on to join the worker thread. The reviewer's probe hung interpreter exit. Now `aclose` catches `Exception` (a failed start still needs joining). Any other exit, a cancellation or a closed coroutine, registers `_stop_started_loop` and re-raises.
- **N2.** The `cancelling()` check is gone: its other branch could not be reached once nothing cancels the readiness future, and `current_task()` is None outside a Task.
- **New tests:**
  - `test_a_close_whose_coroutine_is_closed_still_stops_a_late_start`. On 1e17bb0116 it fails with "coroutine ignored GeneratorExit", and the run then hung at exit, as the review said; the hung pytest was stopped by hand after 15 min.
  - `test_a_cancelled_close_leaves_no_failed_start_unretrieved` (M2) covers `aclose`'s retrieval callback, which no test pinned. Without the callback it fails with a "never retrieved" `plugin_owner_busy`.
  - Each new test fails only under its own control, and the file passes 6 of 6 with the fix.
- **N3.** The cancelled-close test polls `_closed` in a bounded for-loop instead of a `while` loop (ruff ASYNC110).
- **N1, not fixed here.** Tests 2 and 4, and the "late start is stopped" half of the closed-coroutine test, catch a regression only on 64-bit macOS, where the start succeeds. (Corrected at the fourth review: the test's `GeneratorExit` half fails on every platform.) The per-PR macOS plugin job runs a fixed file list without this file, and adding it is a workflow edit, so it goes to the lanes PR.
- **Pre-existing problems the review found (the same on dev), filed as TASK-46512:** a waiter that is not cancelled hangs if close runs during the start; a close cancelled during `finalize` leaves the service half closed; `finalize` is skipped for a start that lands after close began.

**Fourth review (2026-12-13), at c723aa9bc8:** M1, M2, N2 and N3 confirmed fixed; 5 Plugins nodes that failed under `-n 4` pass serially (5 passed in 44.58 s).
- **Minor 1.** When the close coroutine was closed and the start then failed, shield's outer future went unread ("Future exception was never retrieved", `plugin_owner_busy`). `aclose` now reads it too (`shielded.add_done_callback(_retrieve_outcome)`). New test `test_a_closed_close_leaves_no_failed_start_unretrieved`.
- **Minor 2.** On a regression the closed-coroutine test hung its pytest run at exit: a 300 s executor-join wait, then no exit. If the worker is still alive after its join, the test's `finally` now stops the worker loop. On 1e17bb0116 the file now fails in 15 s and exits.
- **Nit 1.** A readiness future cancelled by someone else made `aclose` raise `CancelledError`, which would skip the rest of app shutdown. No caller cancels it today. `aclose` now joins in that case. Every other `BaseException` (its own task's cancellation, judged by `cancelling()` with `current_task()` None treated as its own; a `GeneratorExit`; a `KeyboardInterrupt` or `SystemExit` thrown in; a start that failed with a non-`Exception`) registers `_stop_started_loop` and re-raises. This brings back a narrower form of the check N2 removed. Known limit (fifth review): the check cannot tell the two cancels apart if the readiness future is cancelled and a third party also cancels and then `uncancel()`s the close task before it wakes. The close's own cancel is then swallowed. Nothing cancels the readiness future today. New test `test_a_cancelled_start_is_joined_not_raised_by_close`.
- **Nit 2.** The N1 bullet is corrected above. TASK-46512 now says that only its first problem was probed.
- **Controls.** Dropping the outer-future read fails only the Minor 1 test (unretrieved `plugin_owner_busy`). Re-raising every `BaseException` fails only the Nit 1 test (`CancelledError`). With the fix the file passes 8 of 8.
- **Fifth review (2026-12-13), at a86aefbbc4:** clean. 8 passed; `asyncio.timeout` around `aclose` re-raises `TimeoutError` and leaves `_ready` intact. Two nits, both covered in the Nit 1 line above: its wording, and the uncancel limit.
<!-- SECTION:NOTES:END -->
