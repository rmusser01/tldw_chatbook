---
id: TASK-48419
title: Expect Library collections to back up without the items they refer to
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
- Tests/Backup_Recovery/test_inventory_unused_owners.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_inventory_unused_owners.py` (graph_referenced) still expects a Library collection to depend on the Notes database. Since ADR-380 (d545cdc255) memberships are kept as references and survive without their targets, so the test contradicts the decision. ADR required: no. Reason: the test follows an existing decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test states the rule of ADR-380: a collection depends only on the config, and a missing target is not reported
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the change in ADR-380
2. Update the two expectations
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The two expectations now follow ADR-380. The check that file-synced notes still depend on the Notes database is unchanged.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file passes.
<!-- SECTION:NOTES:END -->
