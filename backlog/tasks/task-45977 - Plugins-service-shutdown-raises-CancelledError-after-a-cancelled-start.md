---
id: TASK-45977
title: Plugins service shutdown raises CancelledError after a cancelled start
status: To Do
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
- [ ] Cancelling a caller that is waiting for the plugin worker to start does not cancel the shared readiness future, or `aclose` handles a cancelled readiness future without raising
- [ ] A regression test cancels a waiter during worker startup and shows `aclose` completes
- [ ] The 6 size-matrix nodes above pass on macOS and in a Linux run
