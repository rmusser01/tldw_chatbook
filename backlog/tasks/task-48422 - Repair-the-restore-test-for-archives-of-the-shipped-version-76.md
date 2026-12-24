---
id: TASK-48422
title: Repair the restore test for archives of the shipped version 76
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
priority: medium
references:
- Tests/Backup_Recovery/test_restore_plan.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both cases of `test_shipped76_archive_stages_installed_schema_without_changing_source` fail on an import: 15616628ee moved the helper `_assert_legacy_queue_quarantine`. Behind it, the test compares whole message rows and does not know the column `attachment_display_name` that the same commit added. On a busy machine the validation can also reach its fixed 30 seconds (`sqlite_resource_limit`), which TASK-48412 (PR 4355) solves. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both cases import their helper from the place where it is defined
- [x] #2 The test accepts a column added after version 76 only if it is empty for every old message
- [x] #3 All other values of the restored messages are still compared
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Import the helper from its own module
2. Treat added message columns like the added conversation columns
3. Run with and without PR 4355
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The helper comes from `Tests/DB/test_chachanotes_v77_agent_chat_starts_migration.py`. Columns added to `messages` are removed from the comparison after a check that they are NULL, as the test already does for conversations.

**Open limit.** The 30 s limit of the product counts wall time, so both cases can still fail with `sqlite_resource_limit` on a very busy machine until PR 4355 is merged. `sqlite_validation.py` was left alone here because that PR changes it.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Both cases pass with the limits of PR 4355. Without that PR they stop at `sqlite_resource_limit` at load 60-90: the upgrade step needs 4.4 s of CPU time and took 42 to 44 s on the clock, against a limit of 30 s. The other 114 tests of the file pass.
<!-- SECTION:NOTES:END -->
