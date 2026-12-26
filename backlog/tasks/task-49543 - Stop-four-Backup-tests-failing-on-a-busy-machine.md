---
id: TASK-49543
title: Stop four Backup tests failing on a busy machine
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 02:15'
labels:
  - tests
  - flake
  - backup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four tests of the Backup & Restore screen fail now and then on a busy machine, on `dev` as well as on every branch. Each one reads a result before it is there, because the screen does that work on a worker thread. At least four sessions have spent time comparing these failures with `dev`.

In `Tests/UI/test_backup_restore_screen.py`:
- `test_replacement_omissions_require_explicit_review_after_untouched_abort` (seven cases)
- `test_later_rollback_reviews_native_plan_then_preserves_new_safety_copy`
- `test_actual_archive_inspection_survives_navigation`

In `Tests/ProductionApp/test_backup_restore_composition.py`, which the nightly runs:
- `test_mounted_isolated_restore_uses_reviewed_local_destination_slots`
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the start delayed, all nine cases that press Start fail before the change and pass after it
- [x] #2 All nine cases also pass when the operation starts on time but the screen is told about it late
- [x] #3 With the archive summary slowed down by 8 seconds, the archive inspection test fails before the change and passes after it
- [x] #4 With a pending record that stays empty for 0.3 seconds, the isolated restore test fails before the change and passes after it
- [x] #5 Ten repeats of all ten cases pass without a delay
- [x] #6 No assertion is removed or loosened, and the tests still fail when the product misbehaves
- [x] #7 It is measured how long the whole screen test file takes, so the owner can decide whether a CI job should run it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Delay each start from a scratch pytest plugin, record which thread makes the call, and see which cases fail and where.
2. Wait for the started operation at the places that read too early.
3. Repeat with the delay on both sides of the start, then without a delay, then with the product broken on purpose.
4. Do the same for the archive inspection and isolated restore tests, which the user added to this task.
5. Time the whole screen test file.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only tests changed; the product code did not.

**What changed**
- **Reading the operation too early.** Both Starts in the omissions test, and the Start in the later rollback test, now wait up to 15 s for the new operation before reading it. PR 4078 already had this fix as two commits. They are cherry-picked here unchanged, so either PR can land first without a conflict. The isolated restore test had the same race and now waits within its existing 35 s limit.
- **Credential review not shown yet (omissions test).** The worker also tells the screen which restore it started, and the credential review appears only after that. When this came later than the end of the restore, the test failed at `assert len(boxes) == 1` with `0 == 1`, also with PR 4078's fix. The test now waits up to 10 s for the review.
- **Half-written record (isolated restore test).** The test polled `service.status()`, which reads the pending records on disk. The restore writes a record in place, on purpose: an incomplete one blocks the next start. In 1 of 18 runs the poll met an empty record and failed with `JSONDecodeError`. The test now polls `service.current()`, as the screen does, and reads `status()` once at the end. If the start is refused, it fails at once and prints the screen's reason.
- **Slow first summary (archive inspection test).** The test looked for the archive summary 100 times, 10 ms apart. The first summary in a process imports about 100 modules on its worker thread, which took 2 s at load 36 and 7 to 12 s at load 70 to 108 (ten processes). The test now looks up to 3000 times. The screen cannot lose the summary: it already counts as mounted when that thread starts.

**What did not need a change**
- The abort press. The screen calls `start_recovery` straight from the button handler, on the UI thread (the recorded thread was the main thread), so no worker thread can lag behind the test there.
- The two other places in the screen test file that read `service.current()` for an operation id. The archive inspection test reads it only after the operation has reported in, and deleting a recovery copy also starts straight from the button handler.
- The other tests that press one of these Start buttons. Each waits for the worker to end or for the new operation.

**Evidence** (Mac at load 25 to 108)

| Check | Before | After |
| --- | --- | --- |
| Start 1 s late, 8 screen cases | 8 failed | 8 passed |
| Start 5 s late, isolated restore | failed | passed |
| Screen told 6 s late, 9 cases | omissions test failed (`none`; with only PR 4078's commits `none` and `source`) | 9 passed |
| Summary 8 s slower, archive inspection | failed | passed |
| Pending record empty for 0.3 s, isolated restore | failed | passed |
| Ten repeats without a delay, 10 cases | | 100 of 100 passed |

With the product broken on purpose in nine ways (for example: the restore never starts, starts as another kind, or ends without validation; the review or the summary never shows), the tests failed each time.

**Whole screen test file:** 25 tests in 94 to 111 s at load 25 to 40, using 50 to 54 s of CPU time, and in 151 s at load 70. A `dev` PR runs it when it changes this test file or, in some cases, a test helper it imports, but not when it changes the Backup screen or the recovery code. No nightly runs it at the moment: Nightly Deep would, but it is switched off (last run 2026-09-27). The comprehensive workflow `test.yml` (releases and manual runs) runs all of `Tests/UI`, this file included, and stops a shard at its first failure.

**Still unreliable, not changed here:** `test_later_credential_omissions_remain_visible_during_keyboard_review` in the same file can read a position before Textual has scrolled. PR 4078 fixes that one.
<!-- SECTION:NOTES:END -->
