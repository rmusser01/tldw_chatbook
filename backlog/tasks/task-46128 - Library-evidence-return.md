---
id: TASK-46128
title: Return from evidence without repeating a query
status: In Progress
assignee: [codex]
created_date: 2026-12-11 22:00
labels: [library, ux]
dependencies: []
---

## Description

Address the December 11 Library review so users can verify what happened and continue their work.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer an explicit return to search from evidence and restore context without a new query or provider call.
- [x] #2 Respect guard and scope boundaries. Validate sequential source comparison with an agent.
<!-- AC:END -->

## Implementation Plan

ADR required: yes
ADR path: backlog/decisions/376-library-entry-and-evidence-return.md
Reason: Cross-route return and optional entry affect durable interaction conventions.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

Implemented the ADR-376 return origin in library_evidence_return, LibraryScreen and the search controller. Guards retain the existing save and authority checks. The two-source Media test verifies the same search, focused result and scroll position after keyboard and mouse return. Long passages and human comparison accuracy need further evaluation.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for limitations and outstanding validation.
