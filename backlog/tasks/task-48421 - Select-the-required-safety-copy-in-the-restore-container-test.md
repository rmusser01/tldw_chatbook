---
id: TASK-48421
title: Select the required safety copy in the restore container test
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
priority: low
references:
- Tests/Backup_Recovery/test_restore_container_topology.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_existing_synthetic_parent_keeps_required_missing_local_container` stages a Replace restore without the safety copy that the plan asks for. Staging has refused that since the check was added in b5251e9a6e (`rollback_dependency_selection_required`). The restore screen selects the copy and plans again; the test skipped this step. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test proves which safety copy the plan asks for, and then stages with it
- [x] #2 The original statement of the test, that the missing local folder is kept, is still checked
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Follow the restore screen through the same step
2. Do the same in the test
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test asserts `required_rollback_dependencies(plan) == ("root",)` and plans again with that scope, as the screen does.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file passes.
<!-- SECTION:NOTES:END -->
