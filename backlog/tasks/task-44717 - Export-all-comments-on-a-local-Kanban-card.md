---
id: TASK-44717
title: Export all comments on a local Kanban card
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:39'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:1411'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:2200'
  - Tests/Kanban/test_local_kanban_service.py
  - 'Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:248'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit kanban-comments (P2).

LocalKanbanService.export_board calls one default list_comments page. The export of a single card with C=105 comments returned its first 100 while reporting success.

Consume the full comment set in stable order. For page size B the owner can visit O(ceil(C/B)) pages and serialize each comment once.

Related work and boundaries

ADR-237 and TASK-18934. Distinct from field restoration in the importer.

Evidence locations

- tldw_chatbook/Kanban_Interop/local_kanban_service.py:1411
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:2200
- Tests/Kanban/test_local_kanban_service.py
- Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:248
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Export with 0, 100 and more than 100 comments yields all comments in order exactly once, including the last comment.
- [x] #2 A round trip retains the comment contents and binds them to the imported card. Verify the export performs at most a bounded number of reads per comment page.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Kanban_Interop/local_kanban_service.py and add or run the focused regression before modifying production code.
2. Consume the full comment set in stable order. For page size B the owner can visit O(ceil(C/B)) pages and serialize each comment once.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A round trip retains the comment contents and binds them to the imported card. Verify the export performs at most a bounded number of reads per comment page.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 19 archive and service tests passed. Real databases retain ordered comments, dates, completion, linked content and full rollback after late validation failure. [Implementation PR #3939](https://github.com/rmusser01/tldw_chatbook/pull/3939).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Kanban/test_local_kanban_archives.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
