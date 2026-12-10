---
id: TASK-45611
title: Re-pin the config companion bootstrap source hash after #3972
status: Done
updated_date: '2026-12-10 05:29'
created_date: 2026-12-10 01:09
labels:
- backup-recovery
- nightly
- tests
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/Backup_Recovery/test_config_companion_missing_record_evidence.py pins the sha256 of Backup_Recovery/bootstrap.py before it trusts the body of bootstrap._records. #3972 (c99e271b77) moved startup_permission's record checks into a new _startup_permission_from_records in that file without re-pinning, so all six tests in the file failed in the 12-09 nightly (run 48270950218) and locally on dev bc2e80aa78.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The pin matches the current bootstrap.py only after the test's code-object comparison confirms _records itself is unchanged
- [x] #2 The pin comment records why it moved
- [x] #3 All six tests in the file pass on this branch, rebased onto dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
(Written after the work; the steps it followed.)
1. Confirm the failures are only the sha256 pin (all six fail at the same assertion).
2. Read c99e271b77's diff of bootstrap.py and check that _records is not in it.
3. Re-pin, with a comment naming the commit and what moved, and let the test's own code-object comparison of _records confirm the body is unchanged.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Re-pinned the bootstrap.py sha256 in `Tests/Backup_Recovery/test_config_companion_missing_record_evidence.py` to `98d9f71c40786d9f231d02684b62b4c485a543b2a516d6cc86c2e01ebf3c18db`.

- c99e271b77 (#3972) only moved `startup_permission`'s record checks into `_startup_permission_from_records`; its diff leaves `_records` alone.
- The test's own code-object comparison of `_records` still passes at the new pin.
- The pin comment names the commit and what moved.
- All six tests pass on this branch rebased onto dev 0e27112fa0 (the full Tests/Backup_Recovery run, where none of the file's tests failed or was skipped).
<!-- SECTION:NOTES:END -->
