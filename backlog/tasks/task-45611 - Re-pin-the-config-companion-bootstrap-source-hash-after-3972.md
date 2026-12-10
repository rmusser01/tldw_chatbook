---
id: TASK-45611
title: Re-pin the config companion bootstrap source hash after #3972
status: In Progress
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
- [ ] #1 The pin matches the current bootstrap.py only after the test's code-object comparison confirms _records itself is unchanged
- [ ] #2 The pin comment records why it moved
- [ ] #3 All six tests in the file pass on this branch, rebased onto dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
(Written after the work; the steps it followed.)
1. Confirm the failures are only the sha256 pin (all six fail at the same assertion).
2. Read c99e271b77's diff of bootstrap.py and check that _records is not in it.
3. Re-pin, with a comment naming the commit and what moved, and let the test's own code-object comparison of _records confirm the body is unchanged.
<!-- SECTION:PLAN:END -->
