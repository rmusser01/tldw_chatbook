---
id: TASK-48474
title: Back up and restore a profile whose legacy mobile history has an older schema
status: To Do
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
- [ ] #1 A normal backup of a profile with recognized legacy mobile history succeeds and contains the three legacy databases and their run artifacts
- [ ] #2 Restoring that archive brings the legacy databases back at their own schema version, and the consolidation preview accepts them
- [ ] #3 The safety copy made before a replace restore also accepts such a profile
- [ ] #4 Two current databases of one owner with different versions are still refused
- [ ] #5 `test_public_capture_includes_legacy_mobile_and_referenced_artifact` passes without its expected-failure branch
<!-- AC:END -->
