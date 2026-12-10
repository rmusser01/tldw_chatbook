---
id: TASK-45641
title: test_code_review_boundary_ledger.py leaves a WorkspaceDB lease open
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-10 05:41'
updated_date: '2026-12-10 23:21'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/Agents/test_code_review_boundary_ledger.py
  - Tests/Agents/test_code_review_dispatch.py
  - Tests/Backup_Recovery/test_finite_db_retirement.py
  - .github/workflows/derived-artifacts.yml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The file's fixture opens the gateway's file-tools WorkspaceDB (`tldw_chatbook_workspaces.db`) and never closes it. Under `--storage-lease-guard`, each node's teardown fails with `left 1 new live storage lease(s) open: ['SQLite .../tldw_chatbook_workspaces.db on thread MainThread']` (measured 2026-12-09 for TASK-45343).

Two costs follow:
- The lease-guarded lanes refuse these nodes. TASK-45343 had to put the two review-admission nodes from TASK-44744 and TASK-45340 last in `pr-fast-lane-admission`, apart from their fleet-wake siblings in `recovered-suites`.
- A leaked lease fails `test_finite_db_retirement.py` later in the same process, the shape TASK-43110 records for other files. On dev d28094d420 (2026-12-06), running this file and then that one in one process failed 18 `test_finite_db_retirement.py` nodes with "a backup's local pause could not drain". The file's stale v24 test, deleted since, was red in that run too, so the 18 are not proven to come from this lease alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every node in Tests/Agents/test_code_review_boundary_ledger.py passes under --storage-lease-guard and leaves no storage lease open
- [x] #2 Tests/Backup_Recovery/test_finite_db_retirement.py passes when it runs after this file in the same process
- [ ] #3 The file's review-admission nodes run in recovered-suites, beside their fleet-wake siblings, instead of pr-fast-lane-admission
- [x] #4 No other user of the shared `dispatch_case` fixture leaves the file-tools WorkspaceDB (`tldw_chatbook_workspaces.db`) lease open under --storage-lease-guard: Tests/Agents/test_code_review_dispatch.py, Tests/Agents/test_agent_service_review_containment.py, Tests/Agents/test_code_review_bound_identity_runtime.py, Tests/Agents/test_code_review_completion_recovery.py, Tests/Agents/test_code_review_context.py, Tests/Agents/test_code_review_deepseek_boundary.py, Tests/Agents/test_code_review_history.py, Tests/Agents/test_code_review_isolation.py, Tests/Agents/test_code_review_reports.py, Tests/Agents/test_code_review_reviewer_completion.py, Tests/Chat/test_console_code_review_authority.py, Tests/Chat/test_console_code_review_checks.py
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the open lease under --storage-lease-guard and find the fixture that opens the gateway's file-tools WorkspaceDB.
2. Close that WorkspaceDB in the fixture teardown (test-only change).
3. Verify every node passes under --storage-lease-guard, and Tests/Backup_Recovery/test_finite_db_retirement.py passes after this file in one process.
4. AC #3 is a workflow edit: hand the lane move to the coordinator.
5. Round 2 (AC #4): move the fix into the shared `dispatch_case` fixture so every user is covered, drop the per-file fixture, and prove each listed file under --storage-lease-guard, base against head.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause: `dispatch_case`'s `run` (Tests/Agents/test_code_review_dispatch.py) calls `activation.call` → `run_log.resolve_log_root` → `allowed_file_roots` → `workspace_file_roots._default_registry_factory`. That factory caches a process-wide `LocalWorkspaceRegistryService` over `WorkspaceDB(get_workspaces_db_path(), client_id="file-tools")` and never closes it. Only the first node in each process opened it, so only that node failed the guard. Every user of `dispatch_case` has the same leak, not just this file.

Fix (test-only, in the shared fixture): `dispatch_case` patches `_default_registry_instance` to None for each case, and on teardown closes the instance the case built (`owned.db.close()`). Monkeypatch then restores any instance the process had already cached. `Tests/Tools/test_frozen_workspace_root_read_admission.py` already uses this pattern. Round 1 put it in an autouse fixture in this file alone; round 2 moved it into `dispatch_case` and deleted the per-file fixture.

Evidence. Each file runs in its own process (`pytest <file> -n 4 --storage-lease-guard`), because the registry is cached per process. Base is a detached plain-dev worktree.

| File | Base | Head |
|---|---|---|
| Tests/Agents/test_code_review_boundary_ledger.py | 42 passed, 4 errors | 42 passed |
| Tests/Agents/test_code_review_dispatch.py | 43 passed, 4 errors | 43 passed |
| Tests/Agents/test_agent_service_review_containment.py | 28 passed, 4 errors | 28 passed |
| Tests/Agents/test_code_review_bound_identity_runtime.py | 3 passed, 3 errors | 3 passed |
| Tests/Agents/test_code_review_completion_recovery.py | 9 passed, 2 errors | 9 passed |
| Tests/Agents/test_code_review_context.py | 10 passed, 1 error | 10 passed |
| Tests/Agents/test_code_review_deepseek_boundary.py | 4 passed, 4 errors | 4 passed |
| Tests/Agents/test_code_review_history.py | 10 passed, 3 errors | 10 passed |
| Tests/Agents/test_code_review_isolation.py | 21 passed, 4 errors | 21 passed |
| Tests/Agents/test_code_review_reports.py | 56 passed, 4 errors | 56 passed |
| Tests/Agents/test_code_review_reviewer_completion.py | 7 passed, 3 errors | 7 passed |
| Tests/Chat/test_console_code_review_authority.py | 86 passed, 4 errors | 86 passed |
| Tests/Chat/test_console_code_review_checks.py | 47 passed, 4 errors | 47 passed |

- Every base error is the teardown failure "left 1 new live storage lease(s) open: ['SQLite .../tldw_chatbook_workspaces.db ...']". There is one per xdist worker that ran a node; no other node failed. At head, no file reports the lease.
- #2 at base: `pytest Tests/Agents/test_code_review_boundary_ledger.py Tests/Backup_Recovery/test_finite_db_retirement.py -p no:xdist` gave 18 failed, 90 passed, with "a backup's local pause could not drain". The retirement file alone passes 66/66 at base, so the 18 come from this lease.
- #2 at head, re-run with the shared fix and `--storage-lease-guard`: 108 passed.

AC #3 is a `.github/workflows/derived-artifacts.yml` edit: lane entry handed to the coordinator. It means moving `Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read` and `::test_review_admission_agent_runs_read_is_registered_and_fenced` from pr-fast-lane-admission to recovered-suites, beside the fleet-wake siblings. The task stays In Progress until that lands.

Files: `Tests/Agents/test_code_review_dispatch.py`. `Tests/Agents/test_code_review_boundary_ledger.py` is back to its dev content.
<!-- SECTION:NOTES:END -->
