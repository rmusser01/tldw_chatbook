---
id: TASK-45641
title: test_code_review_boundary_ledger.py leaves a WorkspaceDB lease open
status: To Do
assignee: []
created_date: '2026-12-10 05:41'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/Agents/test_code_review_boundary_ledger.py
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
- [ ] #1 Every node in Tests/Agents/test_code_review_boundary_ledger.py passes under --storage-lease-guard and leaves no storage lease open
- [ ] #2 Tests/Backup_Recovery/test_finite_db_retirement.py passes when it runs after this file in the same process
- [ ] #3 The file's review-admission nodes run in recovered-suites, beside their fleet-wake siblings, instead of pr-fast-lane-admission
<!-- AC:END -->
