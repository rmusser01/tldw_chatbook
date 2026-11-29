---
id: TASK-41033
title: "Three Canvas policy-worker recovery tests are red on dev: an accepted native policy read is not retained through backup or disposal"
status: Done
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 10:24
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
- [x] #1 The task notes say whether the product or the tests are wrong, and name the commit that changed the behaviour
- [x] #2 All four params of test_backup_and_disposal_retain_accepted_native_policy_read and test_cancelled_watcher_reuses_pending_native_read_when_restarted pass on dev, and a fixed product defect is shown red first
- [x] #3 These nodes run on a PR lane (through TASK-40307's Backup_Recovery lane work), or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the three reds at the base and find why "accepted native read was not retained": see whether the read still waits while the test's config writer holds the write lock, and which commit stopped it (the warm-read fast paths in `config.py` are the first suspects; check on a tree at that commit and its parent).
2. Decide: if an accepted read that really is in flight is retained by drain, dispose and restart, the product is right and the test's hold is wrong; otherwise fix the product and show it red first.
3. Make the test hold a read that is really in flight (the same way for all params, so the passing two stop passing for another reason), and show each assertion red with the retention code temporarily disabled.
4. Run the file serially and at `-n 4`, and the other Canvas policy suites. AC #3: no workflow edit; list the nodes if no lane file fits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The tests are wrong, not the product.** They hold an accepted policy read by keeping the config write lock in another thread. Since 5e56aac410 (2026-09-19, TASK-32804.1), three days after the tests were written (b5251e9a6e, 2026-09-16), a warm config read is served from the cache without the admission handshake, so it takes no lock and is over at once. Nothing was in flight, so drain, dispose and the restart had nothing to retain. `[maintenance]` and `[drain_cancel]` passed only because the watcher itself was still asleep between polls, and the UI-responsiveness test passed with nothing held.

**Evidence.** With only that bypass disabled (`_warm_config_cache_hit` returning None), all 10 nodes pass on the unchanged tests. A backup therefore does not start over a read in flight: a warm read has finished, and a read that does wait is retained (below).

**Fix.** The test's writer now also drops the config caches inside the held lock, as a real write does between its file replace and its republish. Reads then miss and wait for the lock, so every case holds a real read in flight. One change, in the script the three test functions share. No product change.

**Each assertion can fail** (one product edit at a time, reverted after):
- drain ignoring the read: `[watcher_cancel]` and `[dispose_cancel]` red, "accepted native read was not retained";
- dispose not waiting for the read: `[dispose_cancel]` and the responsiveness test red;
- resume ignoring the read: `[watcher_cancel]` and `[dispose_cancel]` red, "backup resumed before native policy read completed";
- a restarted watcher always starting a new read: the restart test red;
- the poll run on the event loop: the responsiveness test and all four params red.

**Result.** 10 passed serially and 10 passed at `-n 4`. `test_canvas_policy_maintenance.py`, whose setup script this file shares, has five reds that are dev's (the same five with this change reverted). They have the same cause: with the bypass disabled they pass too. They pin a different property, that a read made *while storage is paused* is refused, which TASK-32562 had recorded as intended and 5e56aac410 ended without a recorded decision. TASK-43102 holds that question, so this task's verdict covers these nodes only.

**AC #3.** The five nodes are on no PR lane. TASK-40307's Backup_Recovery lane (push to dev) does not list this file, and `derived-artifacts.yml` lists three other nodes of it by id, so a lane needs a workflow edit, which this batch does not make. The coordinator has the node ids.

**Files:** `Tests/Backup_Recovery/test_canvas_policy_worker.py`.
<!-- SECTION:NOTES:END -->
