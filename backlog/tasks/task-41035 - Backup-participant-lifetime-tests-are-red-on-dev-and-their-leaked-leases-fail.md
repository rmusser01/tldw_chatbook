---
id: TASK-41035
title: "Backup participant-lifetime tests are red on dev, and their leaked leases fail test_merged_service_cache_retirement"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 18:49
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- backup-recovery
priority: medium
references:
- Tests/Backup_Recovery/test_operational_participant_lifetimes.py
- Tests/Backup_Recovery/test_participant_lifetimes.py
- Tests/Backup_Recovery/test_domain_owners.py
- Tests/Backup_Recovery/test_merged_service_cache_retirement.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three participant-lifetime files are red on dev ecad404bd4 (2026-11-15), both at `-n 4` and serially. They feed a fourth file's false failures.

- **`Tests/Backup_Recovery/test_operational_participant_lifetimes.py`** fails 32 nodes:
  - 14 LocalResearchService and LocalWritingService params read `owner._connection`. Those services keep `_connections` instead, so the params fail with AttributeError.
  - The `[allocation|setup]` params of `test_previous_raw_allocation_rechecks_participant_before_return` and `test_participant_pause_during_raw_allocation_refuses_return` (8 nodes) expect a `RecoveryRequired` that is not raised.
  - `test_pending_operation_remains_visible_until_refused_on_worker` fails for six stores, on a drain that returns False or a worker event that never fires.
  - `test_source_thread_retires_after_managed_work_and_raw_borrowers[WorkspaceDB|AgentRunsDB|ClientNotificationsDB]` expects a `sqlite3.ProgrammingError` that no longer comes.
  - `test_scheduled_schema_migrations_finish_in_original_admitted_scope` gets 7 where it pins 3.
- **`Tests/Backup_Recovery/test_participant_lifetimes.py`**
  - The `[EventStateRepository]` and `[SyncStateRepository]` params of `test_repository_schema_connection_is_closed_on_return`, `test_actual_worker_transaction_drains_after_commit_and_native_close` and `test_repository_transaction_rolls_back_and_closes_native_file` fail: no `ProgrammingError`, or a drain that returns False.
  - `test_pre_authority_attempt_stays_counted_until_return_and_cannot_allocate_late[authority]` also fails.
- **`Tests/Backup_Recovery/test_domain_owners.py`**: `test_real_file_owner_operations_retire_native_connections[*]` (4 params) expects a `sqlite3.ProgrammingError` that no longer comes.
- **`Tests/Backup_Recovery/test_merged_service_cache_retirement.py`** passes alone (16 of 16). It fails every node when an EventStateRepository test failed earlier in the same xdist worker. TASK-36948.1's review (2026-11-07) traced this to tests that fail before their `repository.close()` and so leave a live lease, which the merged file's `pause.drain()` then waits on. Which worker gets those tests depends on xdist scheduling, so the merged file's result swings from run to run, and a real regression in it can hide.

TASK-36948.1's review also found that EventStateRepository no longer closes on rollback or commit, so some of these expectations are stale rather than wrong product behaviour. None of these files runs on a PR lane (TASK-40307 covers lanes for this directory).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every node of test_operational_participant_lifetimes.py, test_participant_lifetimes.py and test_domain_owners.py passes on dev at `-n 4`; each red node first gets a named cause (test drift with its commit, or a product defect fixed with a test that was red)
- [x] #2 A test that opens a repository closes it on every path, so a failing test leaves no live lease behind
- [x] #3 test_merged_service_cache_retirement.py fails fast at setup, naming the leftover leases, when a lease is already live
- [x] #4 test_merged_service_cache_retirement.py passes 3 of 3 runs at `-n 4` alongside the other three files
<!-- AC:END -->

## Implementation Plan

1. Run the three files at the branch base at `-n 4`, with `--storage-lease-guard`, for the red nodes, their errors and the leases each test leaves.
2. Name each red's cause from the code and its history: a deliberate change (task, ADR or commit message) whose test was never moved, or a product defect. A red with neither stops as NEEDS_CONTEXT.
3. Drifted tests pin the behaviour that replaced theirs, and each new pin gets a negative control (break the product, see it fail). Product defects get fixed with the red test.
4. An `opened` fixture (or try/finally) closes what a test opens on every path. Check with a scratch plugin that fails each test at several lines, under the lease guard: before and after.
5. The merged-cache file fails at setup on a live lease, naming it, with a test of that check.
6. Three runs of the four files together at `-n 4`.

## Implementation Notes

**Every red, with its cause.** Base f25b733e25, `-n 4`: operational and participant files 37 failed (29 + 8), 4 leaking teardowns under `--storage-lease-guard` (load 70); domain_owners 7 failed, 4 leaking teardowns. No red needed NEEDS_CONTEXT: each behaviour change below is stated by its task, ADR or commit message.

| Reds | Cause | Verdict |
|---|---|---|
| operational, 14 Research/Writing params, and 2 of `test_pending_operation...` (the same AttributeError, inside its worker) | `_connection` went away when the services began to hold one connection per thread: TASK-21125 (25be054195, writing) and TASK-21127 (9fdd39c23e, research) | Drift, deliberate |
| operational, `test_participant_pause_during_raw_allocation...[WorkspaceDB, AgentRunsDB]` x4 and `test_previous_raw_allocation...[LibraryCollectionsDB]` x2 | `SQLiteStoreKernel._get_connection` (TASK-33132: cbb39dd767, 7caaac8cfb, b09a906d10, cad9a2d517) checks the gate before the open only. Workspace, AgentRuns and Library Collections also checked after the open and after the setup. ADR-353 does not drop that, e755a8f916 meant to keep the gating, and the same loss was found and repaired in two stores the kernel also serves: 2b032864cb (Guardian; TASK-33132: "independent review found the kernel migration removed them") and bb87e38499 (Dreams). A pause landing during an open returned the new handle | **Product defect, fixed** |
| operational, `test_previous_raw_allocation...[EventStateRepository]` x2 | The store opens through its own module since TASK-21131 (8c0567168d); the test still patched `BaseDB._get_connection`, so it never paused. The store does re-check | Drift, deliberate |
| operational, `test_source_thread_retires...` x3 | TASK-39117 (70810b47eb, f51a894d66) opens these handles with `check_same_thread=False` for the quit's idle close, so SQLite no longer refuses `close()` from another thread | Drift, deliberate |
| operational, `test_scheduled_schema_migrations...` (`7 == 3`) | Schema v4 to v7 (3c3eeed498, 97f90331a6 and later), and 6fc88a71a1 (ADR-097): a current schema skips the chain, so the test's second `_initialize_schema()` no longer migrated or paused anything | Drift, deliberate |
| participant, `test_repository_schema_connection...` x2 | TASK-21105 (92f9dba52c): the schema waits for first use, so construction opens nothing | Drift, deliberate |
| participant, `test_actual_worker_transaction...[EventStateRepository]`, `test_repository_transaction_rolls_back...[EventStateRepository]` | TASK-21131: the connection outlives the transaction | Drift, deliberate |
| participant, `test_actual_worker_transaction...[SyncStateRepository]`, `test_repository_transaction_rolls_back...[SyncStateRepository]` (red when this was filed), `test_pre_authority_attempt...` x2, `test_pause_cancels...`; operational, the other 4 `test_pending_operation...` params | The leases the EventStateRepository failures leave in the worker. Alone at the base, serially, these 9 nodes pass (9 passed, 2 failed: the two `_connection` params) | Contamination |
| domain, `test_real_file_owner_operations...` x4 | TASK-21125, TASK-21127, as above | Drift, deliberate |
| domain, `test_domain_committed_wal...` x2 | TASK-21105: constructing the service creates no file, so the test's plain `sqlite3` connection made a rollback-journal file and its open reader blocked the service's first `journal_mode = WAL` | Drift, deliberate |
| domain, `test_real_config_save_process...` (300 s) | TASK-34407 (6fdf5ecd8f, ADR-352): the loader asks config for its override path, and importing config takes startup admission, which waits the capture out (child stack: `config.py:6` -> `admit_startup` -> `_acquire_storage`). Behind it, the fixture enrols the one file, while the save admits every target, its `.tmp` sibling too, and a file root holds only itself; both rules are in b5251e9a6e, the test's own commit (comment in `raw_participants.scope`, docstring of `_contains_owned_path`) | Drift, deliberate, and a fixture that never enrolled the save's target |

**The kernel fix** (`DB/store_kernel.py`): `_get_connection` checks the gate again after registering the handle and after its setup, inside the block that closes the handle on failure, as each store did before the kernel. An admitted scope still passes (`core_access` lets its own operation through). Guardian's and Dreams' own checks stay: they repeat the kernel's, and removing a working pause check is outside these criteria. Red first on the six nodes (`DID NOT RAISE RecoveryRequired`), green after; `Tests/DB/test_store_kernel.py` unchanged and green.

**What the drifted tests pin now.**
- Services: a held scope keeps its one handle after commit and rollback, rolls back, and counts in the drain until `close()` (`test_held_scope_keeps_its_handle_until_the_owner_closes_it`); a failed native close in `close()` stays counted (`test_owner_close_with_failed_native_close_retains_live_handle`). They replace the services' params of the two per-scope tests, which keep `ScheduledTasksDB`. The other five families run the services through `_transaction`.
- Kernel stores: from another thread, `core_closing` refuses the worker's handle and `close_idle_connections()` closes nothing while the scope runs.
- The two allocation tests warm the deferred schema first: with it cold they opened the schema's own handle and passed with Research's re-checks removed. Their `allocation` params also assert that no statement ran on the refused handle (review 4), for all 13 stores: with only the kernel's first check removed, the 3 kernel allocation nodes fail, and with only the second, the 3 setup nodes; Research's and Events' first check alone fails its node too.
- Events: a busy scope survives another thread's `close()`, the idle held handle still counts in the drain, and a rollback leaves the same handle usable until `close()`.
- The save test starts the child and waits for READY before it takes the capture, enrols the folder, and starts its 0.25 s wait at the save (`SAVING`).

**Negative controls**, each a temporary product edit, the pinning nodes run, the edit reverted: services commit on rollback (4 failed); services' close leaves handles open (6); a failed close forced natively (2); Research opens without re-checks (2); events close ignores a busy scope (1); events commit on failure (1); events open without re-checks (2); sync keeps its handle (2); kernel without re-checks (6); idle close ignores running scopes (3); migrations outside one admitted scope (1); schema handle left open (2); schema created at construction (2); and the save with no capture held (1). None passed.

**AC#2.** `opened` (a fixture in `test_participant_lifetimes.py`) closes what a test opens, on every path; thread starts and pauses moved inside the block that ends them. Checked with a scratch plugin that fails each test at one line of its own body (not in a `finally`), `--storage-lease-guard` on, the three files, ten points from 10% to 100% of each body: one point found a gap (3 teardowns; closed, rerun clean), the other nine 0 leaking teardowns. The merged-cache file, the same ten points: 0. The base at 50%: 13 leaking teardowns, and 179 failures for 110 injected. No conftest sweep.

**AC#3.** An autouse fixture fails at setup with the lease guard's own description of each lease; `test_setup_names_a_lease_left_live` tests it. With one lease left by a scratch plugin: 17 errors in 3.5 s, each naming `left-by-plugin.sqlite`.

**AC#4 and AC#1.** The four files together at `-n 4`, three runs: 233 passed each (53 s, 48 s, 49 s; load 27, 21, 22 at the end); once more after review round 1, with `--storage-lease-guard`: 233 passed, no leak (load 44). AC#1's "on dev" is this branch on f25b733e25.

**Covering runs for the kernel change** (20 files: Tests/DB, Workspaces, Library and Backup_Recovery users of the kernel stores, `-n 4`, load 57-155): 504 passed, 24 failed here; 510 passed, 18 failed on the base. Outside `test_finite_db_retirement.py` the 6 failures here are the base's (3 v18/v20 AgentRuns upgrade nodes, `test_path_recovery_closes_connection...`, 2 of `test_project_index_recovery.py`; the base had one more). That file's 18 (base 11) are `a backup's local pause could not drain`: those failures' leases, in whichever worker got both. Alone it passes: 62 passed, load 155.

**Other sessions.** #3345 (draft) also edits `test_operational_participant_lifetimes.py` and `test_participant_lifetimes.py`; #3806 and #3821 also add to `lessons-testing-evidence.md`. No workflow entry was added (TASK-40307's).

Files: `tldw_chatbook/DB/store_kernel.py`, `tldw_chatbook/DB/Dreams_DB.py` (docstring), `Docs/Architecture/database-layer.md`; `Tests/Backup_Recovery/` test_operational_participant_lifetimes, test_participant_lifetimes, test_domain_owners, test_merged_service_cache_retirement; `backlog/docs/lessons-testing-evidence.md`.
