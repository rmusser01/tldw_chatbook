---
id: TASK-44716
title: Roll back a failed local Kanban board import before retry
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:38'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:1432'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:1466'
  - 'Tests/Kanban/test_local_kanban_service.py:332'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit kanban-import (P2).

The public import creates a board and commits child writes separately. A malformed second-list card raised after two lists and one card committed. Retrying produced two partial boards with the same title.

Perform the local import as one owner transaction, with validation before mutation where practical.

Related work and boundaries

ADR-237. PR #3883 changes scoped ID handling. The existing round-trip test covers success.

Evidence locations

- tldw_chatbook/Kanban_Interop/local_kanban_service.py:1432
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:1466
- Tests/Kanban/test_local_kanban_service.py:332
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An invalid late card leaves no new board, lists, cards or links after reopening the database.
- [x] #2 A corrected retry imports the board exactly once. Existing boards survive both paths, verified against a real SQLite store.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Kanban_Interop/local_kanban_service.py and add or run the focused regression before modifying production code.
2. Perform the local import as one owner transaction, with validation before mutation where practical.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A corrected retry imports the board exactly once. Existing boards survive both paths, verified against a real SQLite store.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 19 archive and service tests passed. Real databases retain ordered comments, dates, completion, linked content and full rollback after late validation failure. [Implementation PR #3939](https://github.com/rmusser01/tldw_chatbook/pull/3939).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Kanban/test_local_kanban_archives.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
