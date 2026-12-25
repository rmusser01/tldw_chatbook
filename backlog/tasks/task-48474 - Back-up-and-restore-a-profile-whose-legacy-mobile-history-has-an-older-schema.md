---
id: TASK-48474
title: Back up and restore a profile whose legacy mobile history has an older schema
status: Done
assignee: []
created_date: 2026-12-24 08:20
updated_date: 2026-12-24 08:20
labels:
- backup
- mobile
priority: high
references:
- tldw_chatbook/Backup_Recovery/capture.py
- tldw_chatbook/Backup_Recovery/replacement.py
- tldw_chatbook/Backup_Recovery/staging.py
- Tests/Backup_Recovery/test_capture_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A normal backup stops with `mixed_owner_schema_versions` when the profile still holds legacy `--serve` history in `<user_data_dir>/mobile` and that history has another schema version than the profile's own databases. Legacy history is always older (chat v81-v92, workspaces v8-v10, runs v24-v25; current heads v101, v16, v33), so such a profile cannot be backed up until its history is consolidated. `Docs/Backup-and-Recovery.md` promises the opposite: "Normal backups include recognized legacy stores".

The cause is one version per owner. An archive manifest records a single `schema_version` for each owner, and `capture.py` refuses a second one. The safety copy made before a replace restore has the same rule (`rollback_mixed_owner_versions` in `replacement.py`).

Removing the refusal alone is not safe. Restore upgrades every database it stages (`validate_candidate(..., migrate=True)` in `staging.py`), so the legacy files would come back at the current version, and the consolidation recognizes only v81-v92, v8-v10 and v24-v25. The history would then no longer be accepted for consolidation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A normal backup of a profile with recognized legacy mobile history succeeds and contains the three legacy databases and their run artifacts
- [x] #2 Restoring that archive brings the legacy databases back at their own schema version, and the consolidation preview accepts them
- [x] #3 The safety copy made before a replace restore also accepts such a profile
- [x] #4 Two current databases of one owner with different versions are still refused
- [x] #5 `test_public_capture_includes_legacy_mobile_and_referenced_artifact` passes without its expected-failure branch
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a round-trip test over the real service: seed a profile and legacy history, back up, restore as an isolated profile and as a replacement, then ask the consolidation preview.
2. Recognize the exact legacy declarations (`profile:<id>:<owner>:legacy-mobile`) in one helper beside `LEGACY_STORES`.
3. Capture and safety copy: compare versions only between an owner's current databases. The manifest keeps one version per owner, so the archive format does not change.
4. Restore: send the legacy files to the restored profile's `mobile` folder and validate them without an upgrade.
5. Test that two current databases with different versions are still refused, and remove the expected-failure branch.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A backup, the safety copy and both restore modes now keep the legacy databases at their own schema version. The archive format is unchanged, so there is no ADR.

- **Which files:** `mobile_consolidation.legacy_mobile_leaf` recognizes only the exact id `profile:<id>:<owner>:legacy-mobile` of the three legacy stores.
- **Backup and safety copy:** `capture._owner_versions` compares versions between an owner's current databases only, so two different current versions are still refused. The manifest keeps one version per owner, that of the current database. A legacy file carries its version inside itself. The safety copy checks every file against the version it was captured with.
- **Restore:** `staging.py` sent the legacy files to the paths of the current databases. They now go to the restored profile's `mobile` folder, without the upgrade and without the rule quarantine that comes with it. Consolidation disables imported rules itself.
- **Dependency check:** `core_adapters.py` demanded a file-notes payload for a legacy note that only records an old file location. A legacy store declares no file owners, so the check does not apply to it.

**Tests**

- `test_legacy_mobile_backup_restore.py` is new: backup and isolated restore, backup and replacement, and the refusal of two different current versions.
- `test_public_capture_includes_legacy_mobile_and_referenced_artifact` passes unchanged. PR 4384 no longer adds the expected-failure branch, so there was nothing to remove.
- On a busy machine many nearby tests stop at `sqlite_resource_limit` (30 seconds, PR 4355) or at a child time limit. They were checked with that PR applied and longer limits in a scratch copy. 27 tests in `test_restore_plan.py` (`_custody`) fail the same way without this change.

**Known limits, all of them refusals without data loss**

- Files of legacy runs are restored to an `inert-…` folder, as for every profile. `runs.db` holds the original absolute path, so the preview accepts the restored history only while those folders exist. On another computer it reports `mobile_missing_file_dependency`.
- A later rollback refuses (`local_snapshot_absence_unclassified`) a replacement that created that `inert-…` folder or the `mobile` folder. The first case also affects profiles without legacy history. With that one folder left out of the check in a scratch run, the undo succeeded: the legacy chat database came back at v81 with its later edit, and the preview accepted all three databases.
- A replacement of selected groups is refused (`selected_absence_mapping_required`) when only the target has legacy history. Found by reading the code, not run.
<!-- SECTION:NOTES:END -->
