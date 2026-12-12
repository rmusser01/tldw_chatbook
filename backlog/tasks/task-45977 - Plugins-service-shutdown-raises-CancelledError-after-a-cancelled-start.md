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

## Acceptance Criteria
- [x] Cancelling a caller that is waiting for the plugin worker to start does not cancel the shared readiness future, or `aclose` handles a cancelled readiness future without raising
- [x] A regression test cancels a waiter during worker startup and shows `aclose` completes
- [x] The 6 size-matrix nodes above pass on macOS and in a Linux run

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
- `_call` awaits the readiness future through `asyncio.shield`, so one waiter's cancellation never reaches the future every caller shares. The wrapped future retrieves its own outcome, so a waiter abandoned at app teardown doesn't leave a later start failure "never retrieved".
- `aclose` waits for the start on a thread (`_settled_loop`, a blocking `ready.result()` that returns None on failure). No asyncio future is bound to a start that fails after the closing loop has stopped.
- `_start` and `aclose` check `cancelled()` before calling `.exception()`.

**Tests (`Tests/Plugins/test_service_startup_cancellation.py`):**
- `test_a_cancelled_startup_waiter_leaves_readiness_and_close_intact` holds the worker at `PluginRuntimeOwner.try_acquire`, cancels a waiting `_call`, asserts the shared readiness future is not cancelled, and checks that `aclose` completes once the start settles. It runs on every platform.
- `test_after_a_cancelled_startup_waiter_the_next_call_runs` (`@managed_runtime`) checks that the next `_call` runs after the cancellation. The real runtime owner refuses every platform but 64-bit macOS (`runtime_owner._qualify_root`), so this half is marked. The other platform's run found that.
- `test_a_failed_start_after_a_cancelled_waiter_still_closes` lets the start fail (`plugin_owner_busy`) after the waiter is cancelled. `aclose` completes and no "never retrieved" is reported.
- With dev's `service.py`, all three fail; with the fix, all three pass.

**Runs (macOS, scratch-profile runner):**
- `Tests/Plugins` at -n 4: 1297 passed, 4 failed. Three of the four are dev reds that #4109 fixes. The fourth, `test_mcp_initialization.py::test_owned_result_currentness_after_required_post_join[definition]`, passed 4 of 4 serially with the new tests, and flakes on dev's service too under EPERM.
- The six size-matrix nodes, with TASK-45973's re-pinned destination tables from `arch/bl-wlui-rest` laid over this tree, passed 6 of 6 in each of 5 serial runs.
- One early run logged a "never retrieved" start failure, from a `_call` waiter abandoned at teardown; the retrieval callback was added after it. The last 3 runs logged none.

**Linux (ubuntu:24.04 aarch64 container, Python 3.12.3, CI-like install, network off; run by another session on 3bf4521fd2):** the six nodes, serial, with the same two test files.
- With the fix: 18 of 18 at load 1 to 2, and 6 of 6 in two more runs at load 26 to 28, with no `aclose` frame in any log.
- Plain dev 02768d14b8: 1 of 18; all 17 failures were `CancelledError`.

That run also found the platform refusal behind the test split above. The commit after it changes only the test file.
<!-- SECTION:NOTES:END -->
