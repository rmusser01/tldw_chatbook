---
id: TASK-48425
title: Compare the workspace upgrade test with the current schema version
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- workspaces
- tests
priority: low
references:
- Tests/Workspaces/test_research_quick_note_sync.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_native_and_detached_v12_upgrade_preserves_existing_memberships` expects schema version 13 after the upgrade. The workspace database is at version 15 now, so the test fails with every new version although the upgrade works. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test expects the current version of the workspace database
- [x] #2 It still checks that the memberships survive the upgrade
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Use the version constant of the database class
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test uses `WorkspaceDB._CURRENT_SCHEMA_VERSION`.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file passes.
<!-- SECTION:NOTES:END -->
