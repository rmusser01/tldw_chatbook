---
id: TASK-50823
title: A backup fails once the citation records question is answered
status: Done
assignee: []
created_date: '2026-12-26 13:26'
updated_date: '2026-12-26 13:26'
labels:
  - backup
  - bug
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user who has answered the Console question "Keep a record of which sources replies cite?" can no longer back up. The answer is kept in `citation_records_choice.json` beside `config.toml`, and every backup that includes that file ends with `backup_operation_failed`.

The cause is a disagreement between two places that state how large an owner's file may be. The answer file's adapter keeps the general 256 GiB default, while the capture boundary allows that owner 16 MiB and refuses a larger limit (`invalid_capture_byte_limit`). Nothing compares the two, so the mistake shows only when a user backs up a real answer file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A profile that holds a saved citation records answer backs up successfully
- [x] #2 Restoring that backup brings the answer file back with the same contents
- [x] #3 A test compares every installed owner's file limit with the capture boundary's limit and names any owner that disagrees
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a test that backs up and restores a profile holding the answer file, and one that compares every installed owner's limit with the boundary's table; see both fail.
2. Give each owner the comparison names the limit the table already states for it.
3. Run the backup tests that cover those owners, then the preflight checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The answer file's adapter now states 16 MiB, the limit the capture boundary (`_RAW_RECOVERY_LIMITS`) already gave that owner. Before, it kept the 256 GiB default and `_recovery_file_limit` refused every capture with `invalid_capture_byte_limit`.

The comparison found two more owners above their limit: `research.paste_staging` (64 KiB) and `collections.archives` (1 byte). Neither could fail a backup today, because their files are never captured; their adapters now state the table's limits too, and their own bounded reads use the same value. Owners missing from the table are all left out of backups, or copy their database themselves; the test names them, so a new one has to be considered.

- `test_a_saved_citation_records_answer_backs_up_and_restores` runs the recovery service's own backup, inspection and isolated restore. It failed before with `backup_operation_failed`.
- `test_every_owner_limit_fits_the_capture_boundary` covers every installed owner. It failed before, naming the three owners.

Not changed: a later rollback still refuses an answer file that a Replace created. PR 4512 lists this owner in `_NOT_CREATED_OWNERS` with the reason "a backup that holds it fails", which stops being true with this change.

`test_public_capture_includes_legacy_mobile_and_referenced_artifact` fails the same way on `dev` without this change (`mixed_owner_schema_versions`, TASK-48474).

Files: `tldw_chatbook/Backup_Recovery/config_adapter.py`, `Tests/Backup_Recovery/test_capture_service.py`, `Tests/Backup_Recovery/test_operational_owners.py`.
<!-- SECTION:NOTES:END -->
