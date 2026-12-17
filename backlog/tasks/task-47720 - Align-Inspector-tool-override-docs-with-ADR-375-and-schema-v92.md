---
id: TASK-47720
title: Align Inspector tool override docs with ADR-375 and schema v92
status: Done
created_date: 2026-12-17 22:11
assignee:
- '@codex'
labels:
- docs
- console
updated_date: 2026-12-17 22:17
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make the Inspector spec and implementation plan point to the shipped decision and database migration so contributors can follow the correct upgrade path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Inspector references resolve to ADR-375 throughout the spec and plan.
- [x] #2 Schema descriptions, migration paths, test examples and commands agree with the v91 to v92 migration.
- [x] #3 Verify the referenced files and migration behavior without changing runtime code.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check the published decision, SQL migration, database entry point and tests.
2. Correct the Inspector spec and plan, including sample commands.
3. Check paths, SQL examples, migration tests and the diff.
ADR required: no
ADR path: backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md
Reason: This corrects documentation for an existing decision and migration.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Aligned the Inspector design and plan with [ADR-375](../decisions/375-console-session-tool-overrides-and-inspector-review.md) and the shipped v91 to v92 migration. Replaced stale recovery instructions and fixed the Console guide link to the tool catalog. No runtime or architecture changes. All 9 focused migration tests passed with --noconftest, along with 11 documentation checks, link verification and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Inspector documents now identify the decision, migration and tests used by the implementation.
<!-- SECTION:FINAL_SUMMARY:END -->
## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
