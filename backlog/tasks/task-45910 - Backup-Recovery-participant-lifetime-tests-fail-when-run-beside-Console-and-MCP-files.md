---
id: TASK-45910
title: Backup-Recovery participant lifetime tests fail when run beside Console and MCP files
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 08:14'
updated_date: '2026-12-13 20:25'
labels:
  - follow-up
  - flaky-test
  - backup-recovery
dependencies: []
priority: medium
references:
  - Tests/Backup_Recovery/test_raw_participant_lifetimes.py
  - Tests/Backup_Recovery/test_settings_file_participant_lifetimes.py
  - Tests/Backup_Recovery/test_async_file_participant_lifetimes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 30a292cb5d, three Backup_Recovery participant lifetime files pass when run on their own: 127 of 127 at `-n 4`, under load 54-65. Run at `-n 4` together with ten Console, Chat and MCP files (the 15-file set of PR #4081's check), 29 of their nodes fail under load around 70:
- 19 in `test_raw_participant_lifetimes.py`;
- 7 in `test_settings_file_participant_lifetimes.py`;
- 3 in `test_async_file_participant_lifetimes.py`.

(The same run's 7 failures in `test_raw_related_source_preparation.py` are known dev reds that TASK-45830 fixes, not this problem.) Most fail on bare `assert False` or count checks such as `0 == 1` and `3 == 1`. The three files failed the same way on TASK-45830's branch (PR #4081), so it is not that branch's doing.

It is not yet known whether the cause is state that a Console, Chat or MCP test leaves in the same xdist worker (for example module-level participant or lease registries), or plain load. Any lane or local run that mixes these files is affected. That makes a real Backup-Recovery regression hard to tell from noise.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is named: either the earlier test and the state it leaves that the participant tests read, or load alone, shown by the same failures at the same load without the other files
- [x] #2 If state leaks, the test or product that leaks it cleans up, or the participant tests stop depending on it, and the mixed 15-file run passes these three files under load
- [x] #3 If load alone causes it, the timing the tests depend on is named and each test waits for its condition rather than a wall-clock bound (not applicable: load alone was disproved; see Implementation Notes)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Findings so far (dev 1d6794e3f4, before any change): the 15-file set (`_arch-sdd/drd-check.sh`, PR #4081's check) fails the same participant nodes, nearly all at `assert pause.drain(...)`. A read-only per-test probe of `storage_admission` showed only `Tests/Chat/test_console_chat_controller.py` raising the process's non-startup live-lease count (21 nodes, 25 leases), and none of them ever released. Every leaked lease belongs to a SQLite handle of a store the test built under `tmp_path` and dropped without closing every handle; the store itself is collected, but `_live_leases` -> lease -> `resource_participant` -> `connections` keeps the handle open, so `_LocalPause.drain` refuses for the rest of the worker.

1. Prove the cause: pinned order (serial, the leakers then the three files) fails; the three files alone pass under matching synthetic load; the 14 files without the controller file pass at -n 4.
2. Fix at the owner, `test_console_chat_controller.py`: each leaking test closes every handle of the stores it builds (`close_idle_connections()` for the same-file registry across threads, `close()` for a store's own thread). No change in the participant files or product code.
3. Controls: the probe shows zero leaked leases per test after the fix; reverting one close brings its leak back and the pinned-order run fails again.
4. Re-run the mixed 15-file set at -n 4 at least twice under load; the three files must pass.
5. Checks: ruff F, ruff_gate, preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause (AC #1): leaked SQLite handles from `Tests/Chat/test_console_chat_controller.py`, not load.** Every failing participant node fails at `assert pause.drain(...)`: a local pause drains every non-startup live lease in the process (`storage_admission._LocalPause.drain`). Twenty-one controller nodes left 25 such leases open for the rest of their xdist worker. Each lease is the storage lease of a SQLite handle on a store the test built under `tmp_path` and dropped. The store is collected, but `_live_leases` -> lease -> `resource_participant` -> `connections` keeps the handle alive, so its `__del__` close never runs. There were four shapes:
- no close at all: `AgentRunsDB` in the two inactive-receipt tests and the two agent-bridge tests, and `WorkspaceDB` in `_two_workspace_registry`;
- `close_connection()`, which closes only the calling thread's handle, after other threads had opened their own: the settle/writer threads in the three late-settlement nodes, and the `asyncio_0` and `console-agent-loop` threads in both durable-capture nodes;
- a handle reopened after the test's closes: `shut_down_console_controllers` (Tests/Chat/conftest.py) shuts the controller down at teardown. `_finish_begin_shutdown` abandons every PREPARING/READY/PAUSED preparation, and `_abandon_preparation` -> `_dispatch_branch_transaction` (`console_chat_store.py:22256-22271`) opens a write transaction for each, which reopens `chat_db` on the main thread whether or not the shutdown is then refused for a pending dispatch. This hit 9 nodes of `test_two_saved_turns_keep_history_references_through_production_trace` and its callers (`[changed-history]`, eight `-fresh`/cold retry nodes);
- process-wide product state: the first `@`-reference expansion in a process builds `workspace_file_roots._default_registry_instance` (the session profile's `tldw_chatbook_workspaces.db`) on the loop's default-executor thread `asyncio_0`, and that handle outlived the thread and the test. This hit `test_reference_expansion_reaches_provider_but_echo_stays_raw` whenever it was the first in its worker to build it.

No other file of the 15 changed the count. The probe was a read-only `-p` plugin outside the tree. It recorded the `storage_admission` counts before and after each test. A second probe recorded `participant.owner_id` and a `StorageLease.__init__` stack to name each handle's store and opener.

**Evidence (dev 1d6794e3f4, `-p no:randomly`, run.sh).**
- Mixed 15-file set (`_arch-sdd/drd-check.sh`, PR #4081's check) at -n 4, before the fix:
  - 35 failed at load 40-45 and 33 failed at load 39-41, almost all participant nodes, on all four workers;
  - every worker ended with leaked leases (5/2/14/4).
  - These two runs also had macOS access refusals, which accounted for the 2-3 Console nodes among the failures. The participant set matched drd-check2's.
- Load alone: the three files alone at -n 4 under 40 synthetic CPU spinners: 127/127 passed at load 50-73, and 127/127 at load 74-79.
- Pinned order, serial: two leakers (`test_late_settlement_waits_for_terminal_writer_without_conflict`, `test_inactive_receipt_failure_preserves_compatibility_marker`, 3 leases) then the three files. Result: 29 failed, the task's exact 19/7/3 split (load 76-80). With the fix, the same order passed 129/129.
- Bisect: the 14 files without the controller file at -n 4: 298 passed (load 35-57).

**Fix (AC #2), in `Tests/Chat/test_console_chat_controller.py` and `Tests/Chat/conftest.py`.** No product or participant-test change.
- `owned_store` fixture: the test's controllers are shut down first, then each test-built store is closed with `close()` and `close_idle_connections()` (every same-file handle on any thread). It is used by the inactive-receipt, agent-bridge and review-hook tests, and `_two_workspace_registry` now takes it.
- The late-settlement and durable-capture tests call `close_idle_connections()` in their `finally` blocks, after the threads have joined.
- The durable-capture and two-turn tests shut their controller down in their own `finally`, through the conftest's `shut_down_controllers`, before their closes. `begin_shutdown` sets `_disposed` first, so the conftest then skips that controller.
- The shared `owned_workspace_registry` fixture (Tests/Chat/conftest.py) is on the three `@`-reference tests. It resets the process registry and closes every handle of the instance the test built, on every thread.

**Results after the fix.**
- Mixed 15-file set at -n 4 with 36 spinners: 666/666 passed with the probe at zero leaked leases on all workers (load 17-87), and 666/666 in a plain run (load 59-82).
- The leaker subset serially: 47 passed, 0 leaked.

**Controls.**
- Disabling every close above (`owned_store` teardown, the four `close_idle_connections()` asserts, the in-test shutdown, the registry fixture's close) brought back 26 leases on 22 nodes, each fix's own nodes.
- The pinned order flips 29 failed -> 129 passed with the fix and nothing else changed.

**AC #3** is not applicable: load alone does not cause the failures (above), so the participant tests' wall-clock bounds were left alone.

**Checks.** `ruff check --select F` clean; `ruff_gate` rc 0 (RATCHET OK); preflight passed. No product code changed, so no Architecture inventories or ratchets apply.

**Lesson** added to `backlog/docs/lessons-testing-evidence.md`, merged into the TASK-38759 entry.

**Review round 1 (2026-12-13).** The independent review confirmed the cause and the fix and asked for the following.
- **Shutdown before closes.** `--setup-plan` showed `owned_store` tearing down before `shut_down_console_controllers`, the order the two-turn fix undoes. The conftest's shutdown loop is now `shut_down_controllers(controllers)` in `Tests/Chat/conftest.py`; the fixture calls it at teardown.
  - `owned_store` now depends on `shut_down_console_controllers` and calls the helper on its `built` list before closing its stores.
  - The durable-capture and two-turn tests call it with their controller before `runs_db.close()` and the database closes. The two-turn copy of the pending-dispatch literal is gone, and the conftest's warning is kept.
- **Asserts in `finally`.** A cleanup assert in a `finally` no longer buries the body's failure. The late-settlement and durable-capture tests assert the close after the `try`. The two-turn test, whose body returns early in some scenarios, asserts only when the body did not raise.
- **One registry fixture.** `owned_workspace_registry` now lives once, in `Tests/Chat/conftest.py`, with the cross-thread close. It replaces the copies in this file and in `test_fleet_client_lifecycle.py`, which closed only the teardown thread's handle. `close_idle_handles` (`test_console_trace_action_calls.py`) was left alone: it tracks every store by patching their constructors, and a Tests/UI file imports it, so moving it would widen the diff.
- **Verification on the review head.** No log had a refusal line.
  - The controller file at -n 4 under `--storage-lease-guard`: 368 passed, 0 errors (114.8 s, load 21-25). Base 1d6794e3f4's copy of the file under the guard: 368 passed with 20 teardown errors, each "left N new live storage lease(s) open" on a leaker named above.
  - Pinned order (serial): base copy 29 failed (19/7/3), review head 129 passed.
  - The three files alone at -n 4 under 36 spinners: 127 passed (load 40-51). The mixed 15-file set: 666 passed (load 37-70).
  - The other 14 files that use `shut_down_console_controllers` or `owned_workspace_registry`, at -n 4: 1226 passed, 2 failed. The 2 are `test_console_trace_surface_identity.py::test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery[cancel|send_without_capture]` (`len(app.http_payloads)` 3, expected 2). They fail the same way serially with base 1d6794e3f4's `Tests/Chat/conftest.py`, so they are a dev red, not this change.
  - `ruff check --select F` clean; `ruff_gate` rc 0; preflight passed.
**Review round 2 (2026-12-13).**
- **An early teardown failure no longer skips the closes.** In the durable-capture and two-turn `finally` blocks, `store.end_app_runtime()` and `gateway.aclose()` now run inside a `try` whose `finally` still shuts the controller down and then closes every store.
  - Canary: `gateway.aclose()` made to raise in both tests, 5 nodes, serial, under `--storage-lease-guard`.
  - Round-1 layout: 5 failed on the canary plus 5 guard errors, each leaving 3-4 leases.
  - New layout: the same 5 fail on the canary only, with no guard error.
- **A failed shutdown is reported once.** `shut_down_controllers` raises the collected shutdown errors before its "left running" check, and records each controller whose shutdown failed (`_failed_shutdowns`, a WeakSet) so a later call skips it.
  - A shutdown that fails before `begin_shutdown` leaves `_disposed` False. Before this, `owned_store`'s call hid that error behind "left running", and the conftest's teardown then retried it.
  - `Tests/Chat/test_shut_down_controllers.py` drives a fake controller whose `shutdown` raises early: one `BaseExceptionGroup` with the error, then a second call that neither retries nor raises.
  - Negative controls: with round 1's helper the test fails on "1 Console controller(s) left running"; with the reorder but no skip, the second call raises the same error again.
- **Verification.** No log had a refusal line.
  - The controller, fleet and helper-test files at -n 4 under `--storage-lease-guard`: 381 passed, 0 errors (52.4 s, load 10-11).
  - Pinned order: 129 passed.
  - `ruff check --select F` clean; `ruff_gate` rc 0; preflight passed.
<!-- SECTION:NOTES:END -->
