---
id: TASK-43744
title: "Four prompt mix-in tests leave a SQLite storage lease open"
status: To Do
assignee: []
created_date: '2026-11-30 23:42'
updated_date: '2026-11-30 23:42'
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
- [ ] #1 The holder of each lease is found (test harness or product) with evidence
- [ ] #2 The four tests pass under --storage-lease-guard
<!-- AC:END -->
