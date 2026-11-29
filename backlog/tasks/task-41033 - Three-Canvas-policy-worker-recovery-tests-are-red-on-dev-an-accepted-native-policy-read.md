---
id: TASK-41033
title: "Three Canvas policy-worker recovery tests are red on dev: an accepted native policy read is not retained through backup or disposal"
status: In Progress
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 08:52
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- backup-recovery
- canvas
priority: medium
references:
- Tests/Backup_Recovery/test_canvas_policy_worker.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev ecad404bd4 (2026-11-15), run serially and at `-n 4`, three tests in `Tests/Backup_Recovery/test_canvas_policy_worker.py` fail:
- `test_backup_and_disposal_retain_accepted_native_policy_read[watcher_cancel]`: "accepted native read was not retained". The maintenance drain succeeds while the accepted read is still running.
- `test_backup_and_disposal_retain_accepted_native_policy_read[dispose_cancel]`: "dispose abandoned an accepted native read".
- `test_cancelled_watcher_reuses_pending_native_read_when_restarted`.

The `[maintenance]` and `[drain_cancel]` params pass. The 2026-11-12 verification of the Phase 3 merge chain saw the same three red on dev 4b90eb860b.

If the product is wrong rather than the tests, a backup can start while a Canvas policy read that it should wait for is still running. Only three other nodes of this file run on a PR lane (`derived-artifacts.yml`), so CI does not see these.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The task notes say whether the product or the tests are wrong, and name the commit that changed the behaviour
- [ ] #2 All four params of test_backup_and_disposal_retain_accepted_native_policy_read and test_cancelled_watcher_reuses_pending_native_read_when_restarted pass on dev, and a fixed product defect is shown red first
- [ ] #3 These nodes run on a PR lane (through TASK-40307's Backup_Recovery lane work), or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the three reds at the base and find why "accepted native read was not retained": see whether the read still waits while the test's config writer holds the write lock, and which commit stopped it (the warm-read fast paths in `config.py` are the first suspects; check on a tree at that commit and its parent).
2. Decide: if an accepted read that really is in flight is retained by drain, dispose and restart, the product is right and the test's hold is wrong; otherwise fix the product and show it red first.
3. Make the test hold a read that is really in flight (the same way for all params, so the passing two stop passing for another reason), and show each assertion red with the retention code temporarily disabled.
4. Run the file serially and at `-n 4`, and the other Canvas policy suites. AC #3: no workflow edit; list the nodes if no lane file fits.
<!-- SECTION:PLAN:END -->
