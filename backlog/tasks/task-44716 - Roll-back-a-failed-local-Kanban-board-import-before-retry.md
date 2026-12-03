---
id: TASK-44716
title: Roll back a failed local Kanban board import before retry
status: To Do
assignee: []
created_date: '2026-12-03 01:38'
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
- [ ] #1 An invalid late card leaves no new board, lists, cards or links after reopening the database.
- [ ] #2 A corrected retry imports the board exactly once. Existing boards survive both paths, verified against a real SQLite store.
<!-- AC:END -->
