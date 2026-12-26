---
id: TASK-49543
title: Wait for the started operation in two Backup screen tests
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
Two tests in `Tests/UI/test_backup_restore_screen.py` fail now and then on a busy machine, on `dev` as well as on every branch. They press Start and read `service.current()` straight away. The screen starts the operation from a worker thread, so they sometimes get the previous operation and check that one instead. At least four sessions have spent time comparing these failures with `dev`.

The tests are `test_replacement_omissions_require_explicit_review_after_untouched_abort` (seven cases) and `test_later_rollback_reviews_native_plan_then_preserves_new_safety_copy`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the start delayed by one second, all eight cases fail before the change and pass after it
- [x] #2 All eight cases also pass when the operation starts on time but the screen is told about it late
- [x] #3 Ten repeats of all eight cases pass without a delay
- [x] #4 No assertion is removed or loosened, and the tests still fail when the product misbehaves
- [x] #5 It is measured how long the whole test file takes, so the owner can decide whether a CI job should run it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Delay each start from a scratch pytest plugin, record which thread makes the call, and see which cases fail and where.
2. Wait for the started operation at the places that read too early.
3. Repeat with the delay on both sides of the start, then without a delay, then with the product broken on purpose.
4. Time the whole file.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only the test file changed; the product code did not.

**What changed**
- Both Starts in the omissions test, and the Start in the later rollback test, now wait up to 15 s for the new operation before reading it. PR 4078 already had this fix as two commits. They are cherry-picked here unchanged, so either PR can land first without a conflict.
- The omissions test had a second race with the same cause. The worker also tells the screen which restore it started, and the credential review appears only after that. When this came later than the end of the restore, the test failed at `assert len(boxes) == 1` with `0 == 1`, also with PR 4078's fix. The test now waits up to 10 s for the review.

**What did not need a change**
- The abort press. The screen calls `start_recovery` straight from the button handler, on the UI thread (the recorded thread was the main thread), so no worker thread can lag behind the test there.
- The two other places that read `service.current()` for an operation id. The archive inspection test reads it only after the operation has reported in, and deleting a recovery copy also starts straight from the button handler.

**Evidence** (Mac at load 25 to 60)
- Start delayed by 1 s: 8 of 8 cases failed on `dev`, at `'preview_rollback' == 'later_rollback'` and `() == ('credential_format_unreadable',)`. 8 of 8 pass now.
- Screen told 6 s late: the omissions test failed on `dev` (`none` case), and also with only PR 4078's two commits (`none` and `source` cases). 8 of 8 cases pass now.
- Ten repeats without a delay: 80 of 80 passed.
- Product broken in four ways (the restore never starts, the rollback starts as another kind, the review never shows, the review shows an extra box): the tests failed each time.

**Whole file:** 25 tests in 94 to 111 s at load 25 to 40, using 50 to 54 s of CPU time. No dev PR job and no nightly runs it. The comprehensive workflow `test.yml` (releases and manual runs) runs all of `Tests/UI`, this file included, and stops a shard at its first failure.

**Still unreliable, not changed here**
- `test_actual_archive_inspection_survives_navigation` waits about 1 s for the archive summary. The first summary in a process imports 107 modules, which took 1.9 s at load 36. It failed in one of two whole-file runs.
- `test_later_credential_omissions_remain_visible_during_keyboard_review` can read a position before Textual has scrolled. PR 4078 fixes that one.
- `Tests/ProductionApp/test_backup_restore_composition.py::test_mounted_isolated_restore_uses_reviewed_local_destination_slots`, which the nightly runs, reads `service.current()` too early in the same way. With the start delayed by 1 s it fails with `KeyError: 'restoration_validated'`.
<!-- SECTION:NOTES:END -->
