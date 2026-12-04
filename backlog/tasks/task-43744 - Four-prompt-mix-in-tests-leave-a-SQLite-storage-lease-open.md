---
id: TASK-43744
title: "Four prompt mix-in tests leave a SQLite storage lease open"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 23:42'
updated_date: '2026-12-03 22:21'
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
- The handle such a call opens is thread-local to the executor thread, and the fixtures' `close()` / `close_connection()` close only the test thread's handle. The controller's `_run_durable_db_call` runs them through `run_owned_chat_operation`, i.e. inside `operation_owned_connection(database)`, which retires the worker's handle when the call returns. (Corrected in review round 1: one product path did offload bare, see below.)
- **Fix (test).** `run_owned(database, call, *args)` in `Tests/Chat/test_console_prompt_mixin_admission.py` runs the call inside `operation_owned_connection`, as the product does; the five offloaded calls use it. No assertion changed.
- **AC#2.** The four nodes: 4 passed under `--storage-lease-guard`. Both files whole under the guard, `-n 2`, load 26-36: 145 passed, no lease finding.

Files: `Tests/Chat/test_console_prompt_mixin_admission.py`, `Tests/Chat/test_console_prompt_mixin_retry.py`. Overlap: open PR #3856 edits the admission file's imports and lines 978-1160; this change adds a helper above line 720 and edits that one test, so the hunks do not touch.

**Review round 1 (2026-12-03): a product leak too.** `_promote_console_temporary_session` (`UI/Console_Modules/session.py`, "Save this chat" and the Temporary chip) ran `asyncio.to_thread(store.promote_ephemeral_session, session_id)` with no owner, so the handle it opened on an executor thread stayed live, with its storage lease, after the call (a later backup pause would wait on it). It now runs through `run_owned_db_call(store.persistence.db, ...)`, as the other Console DB offloads do. New test `Tests/UI/test_console_session_controller.py::test_promote_console_temporary_session_leaves_no_worker_handle_open`: it waits up to 100 pause rounds for worker leases on the chat's database to retire (background reads the save triggers retire on their own). Red with the old call (`[('chachanotes.sqlite', 'asyncio_7')]` still live), green with the fix. `grep` for other product offloads of `promote_ephemeral_session` or `purge_console_trace`: none (the controller's own promotion goes through `_run_durable_db_call`; `purge_console_trace` has no product caller).
- Size row: `Tests/Architecture/test_module_size_ratchet.py` `session.py` 7,012 -> 7,018 (dev's row, which dev measures exactly, + this change's 6 lines). Open PR #3863 lowers the same row to 7,011; whichever lands second re-measures.

**Review round 2 (2026-12-03): another unowned offload.**
- **The leak.** `count_full` in `UI/Console_Modules/capture_policy_bindings.py` (the capture dialog's Full-capture count) ran `asyncio.to_thread(controller.store.stage_full_capture_purge, session_id)` bare. It now uses `run_owned_db_call`, as the Save path does.
- **New test** `Tests/UI/test_console_session_controller.py::test_capture_purge_count_leaves_no_worker_handle_open`, on a saved chat whose count reads the database. Red with the old call (`[('chachanotes.sqlite', 'asyncio_0')]` still live), green with the fix.
- **Remaining `to_thread` offloads** into store or persistence methods under `UI/Console_Modules/` and `Chat/`:
  - `Chat/console_settings_persistence.py:364` / `:474`: `update_conversation_generation_settings` / `update_conversation_context_policy`. Fixed in review round 3, below.
  - `Chat/console_chat_store.py:6019`: `retry_pending_workspace_projection`. Not a leak (corrected in review round 3): it reaches `project_workspace_membership`, which owns its handles (`chat_persistence_service.py`, about lines 2802-2806 and 2829), and Lens A's probe left no lease.
  - Owned inside the called method (`operation_owned_connection`):
    - `Chat/console_settings_persistence.py:557`, `save_conversation_mixin_preferences`;
    - `Chat/console_chat_store.py:9822`, `update_agent_handoff_draft`;
    - `Chat/console_chat_store.py:13530`, `persist_roleplay_projection_plan`.
  - `UI/Console_Modules/library_activity.py:373`, `retry_library_activity`: no leftover lease in Lens A's measurement.
  - The other offloads found are not chat-store or persistence calls:
    - `close_idle_connections`;
    - the run-receipt database construction;
    - the agent inbox `finish_close_inbox`;
    - the visual-identity option reads.

**Review round 3 (2026-12-03): the two settings writes.**
- **The fix.** The Console settings drain (`Chat/console_settings_persistence.py`) wrote the generation settings and the context policy through bare `host.asyncio.to_thread` calls; Lens A measured a live `chachanotes.sqlite` lease 5 s after the context write. Both writes now run through `run_owned_db_call(self.persistence.db, ...)`.
- **New test** `Tests/Chat/test_console_settings_apply_store.py::test_settings_writes_leave_no_worker_handle_open`: a real database, one apply that changes both components.
  - Red before (`[('settings-owned-handles.db', 'asyncio_0')]`) and green after.
  - With either fix reverted alone it is red again, so each write leaked on its own.
- **Size row:** `console_settings_persistence.py` 788 -> 792 (+4).
- **Checks.** The settings and policy files plus first-send atomicity, `-n 2`: 124 passed, 1 failed. The failure is `test_provider_entry_failure_atomically_settles_durable_owner`, which is red on dev 6b4da075a2 too.

