---
id: TASK-43744
title: "Four prompt mix-in tests leave a SQLite storage lease open"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:42'
updated_date: '2026-12-03 16:08'
labels:
- follow-up
- tests
- console
priority: low
references:
- Tests/Chat/test_console_prompt_mixin_retry.py
- Tests/Chat/test_console_prompt_mixin_admission.py
- Tests/conftest.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-33621.173) while laning the mix-in suites. Under `--storage-lease-guard` (`_StorageLeaseGuard` in Tests/conftest.py, which dreams-boundary's boundary step passes), four tests error at teardown with "left 1 new live storage lease(s) open: ['SQLite ...']":
- `Tests/Chat/test_console_prompt_mixin_retry.py::test_temporary_attempts_promote_with_retry_lineage`
- `...::test_result_seal_guards_rollback_gc_and_fork_authority`
- `...::test_promoted_history_gets_no_seal_and_first_durable_trace_can_retry_off`
- `Tests/Chat/test_console_prompt_mixin_admission.py::test_temporary_promotion_seeds_preferences_atomically`

Measured serially on dev a1e85a8fc9 + round 30 at load 15-21 (298 passed, 4 errors). All four promote a temporary chat. A lease left open makes a later backup pause in the same process time out, far from the leak (TASK-38986). The suites therefore run in dreams-boundary's admission-sensitive step, which has no lease guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The holder of each lease is found (test harness or product) with evidence
- [x] #2 The four tests pass under --storage-lease-guard
<!-- AC:END -->

## Implementation Plan

1. Reproduce the four errors under `--storage-lease-guard` and read each leaked lease's thread and database from the guard's message.
2. Match each lease to the call that opened it (the tests' own `asyncio.to_thread(store...)` calls run on the default executor's `asyncio_N` threads, whose thread-local handles the fixture's main-thread `close()` never reaches).
3. Run those offloaded calls the way the product's worker does (`operation_owned_connection`, as `run_owned_chat_operation` wraps the controller's `_run_durable_db_call`), keeping every assertion; show the four pass under the guard.

## Implementation Notes

Round 31 (ci stream). **The holder is the test harness, in all four.**

- **Evidence.** Reproduced on dev 6b4da075a2 with `--storage-lease-guard -p no:xdist`: 4 passed, 4 errors. The guard named each lease's database and thread: the harness's own database (`controller.sqlite`, `promotion.db`) on `asyncio_0` (and `asyncio_1` for the first test), the default executor's threads. Each test calls the store from the test body through bare `asyncio.to_thread(...)`:
  - `test_temporary_attempts_promote_with_retry_lineage`: two `promote_ephemeral_session` calls (the forced-rollback one and the real one), two leases on `asyncio_0` and `asyncio_1`;
  - `test_result_seal_guards_rollback_gc_and_fork_authority`: one `purge_console_trace`, one lease;
  - `test_promoted_history_gets_no_seal_and_first_durable_trace_can_retry_off` and `test_temporary_promotion_seeds_preferences_atomically`: one `promote_ephemeral_session` each, one lease.
- The handle such a call opens is thread-local to the executor thread, and the fixtures' `close()` / `close_connection()` close only the test thread's handle. The product never offloads these calls bare: the controller's `_run_durable_db_call` runs them through `run_owned_chat_operation`, i.e. inside `operation_owned_connection(database)`, which retires the worker's handle when the call returns.
- **Fix (test).** `run_owned(database, call, *args)` in `Tests/Chat/test_console_prompt_mixin_admission.py` runs the call inside `operation_owned_connection`, as the product does; the five offloaded calls use it. No assertion changed.
- **AC#2.** The four nodes: 4 passed under `--storage-lease-guard`. Both files whole under the guard, `-n 2`, load 26-36: 145 passed, no lease finding.

Files: `Tests/Chat/test_console_prompt_mixin_admission.py`, `Tests/Chat/test_console_prompt_mixin_retry.py`. Overlap: open PR #3856 edits the admission file's imports and lines 978-1160; this change adds a helper above line 720 and edits that one test, so the hunks do not touch.
