---
id: TASK-63419
title: Repair six backup inventory tests and run them every night
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:20'
labels:
  - tests
  - backup
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six backup tests have failed on `dev` since PR 3345 was merged on 2026-12-24. No pull request check and no nightly job runs their two files, so nobody saw it.

- `Tests/Backup_Recovery/test_workflow_census.py::test_workflow_inventory_refuses_unsupported_locations_without_opening_them`, all five cases, stops with `StopIteration` in the prepare step of its child script.
- `Tests/Backup_Recovery/test_recovery_control_inventory.py::test_public_inventory_recognizes_only_intact_fixed_control[capture]` stops at the check that a backup lists exactly two `recovery.control` rows.

Both files check what a backup leaves out, so either failure could mean that the app now misses data. The cause has to be known before anything is changed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the two files it is recorded whether the test or the app was wrong, and why
- [x] #2 Each of the six cases fails on `dev` before the change and passes after it
- [x] #3 The eight other cases of the control file still pass
- [x] #4 The control test still fails when a backup leaves out anything else as a control file, or does not list the control folder twice
- [x] #5 A job that runs regularly runs both files whole
- [x] #6 Both files pass with four tests running at once, as in that job
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run both files on unchanged `dev`, and print what the failing steps see right before PR 3345, right after it and on `dev`.
2. Decide from that, and from the design of the new control rows, which side is wrong.
3. Repair the wrong side and run all 14 cases before and after the change.
4. Break the app on purpose in a scratch copy to see that the repaired checks still notice it.
5. Add both files to the nightly job for the other backup files, and to the test that pins its list.
6. Added on the way: the scripts' own 30 s limits stop healthy runs when four run at once, as they do in that job. Remove them; the shared runner already stops a hang.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both tests were outdated and the app is right. Only tests changed, plus the file list of one nightly job.

**Workflow inventory, five cases.** The prepare step opens four stores that the first preview lists as `missing_required`. Three of them are listed like that only while the user's data folder exists; without it they are `unavailable`. The script never made that folder. It used to be there by accident: importing the test helpers loaded `tldw_chatbook.config`, which creates it. PR 3345 made `tldw_chatbook/Chunking/__init__.py` lazy on purpose, so nothing loads config any more. The script now creates the folder itself. PR 4603 repairs two other tests with the same cause.

**Control files, `[capture]`.** The test expected exactly two `recovery.control` rows. PR 3345 added more on purpose: one for the agent run lock, and a `.lock` and a `.json` claim for each folder above the old mobile history folder. `test_capture.py` and `test_mobile_consolidation_preview.py` pin them, but of the regular jobs only the release run starts those two files. Right before that PR the backup listed 2 rows, right after it 29: the control folder twice, a lock of 0 bytes and 26 claim files that do not exist. The test now checks that every control row is excluded, that the control folder is listed exactly twice, and that every other row is the agent run lock or a mobile claim file.

**Broken on purpose.** Each of these changes to a scratch copy of the app fails the check meant for it: the control folder listed once, a user's file or a store that does not exist yet listed as a control file, claim rows that block the backup, and a custom or a default workflow database that is no longer reported.

**Time limits.** With four runs at once, as in the nightly job, the script's own 30 s limit stopped the `[capture]` case while it was still working. These limits are gone from both files: `_run` already stops a script whose processes use no CPU for 90 s, or after 360 s in all. The control file had half of that and now has the same.

**Where they run.** Both files are now in the nightly job "Backup_Recovery owner suites". That job used 43 of its 85 minutes on 2026-12-29, and the two files take 4 to 8 minutes of test time in all on a busy Mac. `test_ci_queue_pressure_contract.py` pins the list. Pull requests do not run files that are on a nightly list, so a break shows up in the night after the merge. The job is still red for other reasons, so a new failure is easy to miss there: 30 tests, which PR 4604 (27), PR 4603 (2) and PR 4390 (1) repair.

Files: `Tests/Backup_Recovery/test_workflow_census.py`, `Tests/Backup_Recovery/test_recovery_control_inventory.py`, `Tests/CI/test_ci_queue_pressure_contract.py`, `.github/workflows/derived-artifacts.yml`.
<!-- SECTION:NOTES:END -->
