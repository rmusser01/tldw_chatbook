---
id: TASK-62617
title: 'Three tests of a failed close leave locks behind and turn later test files red'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the tests.** The app does what it is meant to do.

**Evidence.** All nine cases of `Tests/Backup_Recovery/test_mobile_schema_matching.py` fail in their fixture with `RecoveryRequired: nested_preview_scope` when `test_mobile_safety_parent_groups.py` ran before them in the same process. Alone, the file passes (9 passed in 4 s). A watcher that looks at `storage_admission._local` and `_failed_capture_holds` after every test names two tests that leave a maintenance session set:
- `test_mobile_safety_parent_groups.py::test_local_parent_mechanics[close_error]`
- `test_mobile_capture_digest_workspace.py::test_workspace_clears_but_native_ambiguous_close_stays_quarantined`

The same happens with storage leases. Five cases of `test_participant_lifetimes.py` fail (`assert pause.drain(…)`) when `test_bootstrap.py` ran before them in the same process. Alone, the file passes (32 passed in 9 s). The test that leaves one live lease and one hold behind:
- `test_bootstrap.py::test_failed_explicit_factory_close_retains_admission_without_gc_retry`

**Cause.** All three make a native close fail. The app then keeps the session, the lease and their locks until the process ends, on purpose (see the comment above `_failed_capture_holds` in `storage_admission.py`). A test run goes on in the same process, and the next test that opens a preview scope is refused. This matters for every job that gives several files to one worker.

**Options:**
- **A:** the tests take what they left behind (session, entry in `_failed_capture_holds`, lease) out again when they are done.
- **B:** they run in a child process, as other close-failure tests here do.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `test_mobile_safety_parent_groups.py` followed by `test_mobile_schema_matching.py` passes in one process
- [ ] #2 `test_bootstrap.py` followed by `test_participant_lifetimes.py` passes in one process
- [ ] #3 All three tests still prove that a failed close keeps the session and its locks
- [ ] #4 After each of the three files, `_live_leases` is as long as before, `storage_admission._local` holds no maintenance session and `_failed_capture_holds` is as long as before
<!-- AC:END -->
