---
id: TASK-62618
title: 'Fixed time limits fail nine backup test cases on a busy machine'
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

**Side: the tests.** Nothing in the app is broken; every case passes when it gets the time or a calm machine.

**Evidence** (macOS, load between 23 and 50 when they failed):

| Case | Limit | Result |
|---|---|---|
| `test_mobile_owning_transactions.py::test_public_worker_faults_finish_receipt_first_in_fresh_process[runs]` | 180 s | failed once, then passed alone in 261 s with its set-up |
| the same, `[workspace-rollback]` | 180 s | failed twice, passed with five times the limit in 308 s |
| `test_mobile_public_operator.py::test_ordinary_canonical_startup_precedes_fresh_no_data_review[True]` | 120 s per child | failed once, then passed alone in 140 s |
| the same, `[cli]` | 120 s per child | failed twice, passed with five times the limit in 187 s |
| `test_mobile_public_enrollment.py::test_unbound_populated_start_prices_initial_and_held_source_reviews[False]` | 300 s | failed once, then passed alone in 132 s |
| `test_chatbook_reference_relocation.py::test_public_capture_restores_typed_reference_for_fresh_native_zip_reader`, both cases | 5 s for the app to pause | failed once, then passed alone (94 s for both) |
| `test_participants.py::test_requester_disappearance_removes_hint_without_retiring_writer[interrupt]` | 3 s for a child to end | failed once, then passed alone in 1 s |
| `test_participants.py::test_interrupting_pending_acquisition_retires_its_native_thread` | about 10 s for a child to answer | failed once, then passed alone in 1 s |

Nothing was measured on Linux. TASK-43110 covers the fixed watchdogs inside the capture scripts, for example the 20 s in `test_generated_media_capture.py`, which failed three times here and passed with 100 s. The limits here are of another kind: on a child process as a whole, or on one step of it.

**Direction:** first measure the cases on the runner that is to run them. For the long ones, take the child's limit from the time the test itself still has, as `Tests/private_profile.py` does, instead of a fixed number.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The nine cases pass three times in a row on the runner that is to run them, next to other tests
- [ ] #2 A child that hangs is still ended, and the failure says what it was doing
<!-- AC:END -->
