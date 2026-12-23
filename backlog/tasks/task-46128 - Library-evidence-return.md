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
ADR path: backlog/decisions/432-library-entry-and-evidence-return.md
Reason: Cross-route return and optional entry affect durable interaction conventions.

1. Compare the review with the latest dev behavior and existing regression coverage.
2. Exercise the acceptance criteria using isolated fixtures, then adjust the affected Library surfaces and tests.
3. Verify focused paths, review the diff and record validation evidence and outstanding limits.

## Implementation Notes

`library_evidence_return.py` owns the return: it opens the source, remembers one origin (owner identity, result id, card index, scroll offset, navigation generation) and offers **Return to results** at the top of Library. The return goes through the normal rail switch and never runs a query. Choosing another section, leaving Library or a changed owner ends it. A dialog that only covers the screen does not.

`Tests/UI/test_library_evidence_return.py` compares two media sources by keyboard and mouse with one recorded search, and covers the dialog, the ended visit and the changed owner. ADR-432 records the decision. Long passages and human comparison accuracy need further evaluation.

See Docs/QA/library-ux-agent-validation-2026-12-11.md for the agent validation and its limits.
