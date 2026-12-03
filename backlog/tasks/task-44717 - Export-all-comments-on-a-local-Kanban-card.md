---
id: TASK-44717
title: Export all comments on a local Kanban card
status: To Do
assignee: []
created_date: '2026-12-03 01:39'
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
- [ ] #1 Export with 0, 100 and more than 100 comments yields all comments in order exactly once, including the last comment.
- [ ] #2 A round trip retains the comment contents and binds them to the imported card. Verify the export performs at most a bounded number of reads per comment page.
<!-- AC:END -->
