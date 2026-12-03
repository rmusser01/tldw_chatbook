---
id: TASK-44715
title: >-
  Restore exported dates, completion and content links when importing local
  Kanban cards
status: To Do
assignee: []
created_date: '2026-12-03 01:38'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:280'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:1404'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:1475'
  - 'Tests/Kanban/test_local_kanban_service.py:332'
  - 'Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:238'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit kanban-fields (P2).

A successful public Local Kanban export/import over SQLite changed populated start/due dates and due_complete=true to null/null/false and discarded the included note link. The existing round-trip test creates a source link but checks only destination names/counts.

Restore the exported fields and remap link ownership to the imported card. Use an already-valid external target for the link test.

Related work and boundaries

ADR-237 and TASK-18934 describe the local owner. PRs #3860 and #3883 do not change this import.

Evidence locations

- tldw_chatbook/Kanban_Interop/local_kanban_service.py:280
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:1404
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:1475
- Tests/Kanban/test_local_kanban_service.py:332
- Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:238
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Public export/import preserves both card dates and due_complete, including null/false and populated/true cases.
- [ ] #2 An exported note or media association to a valid destination item is attached to the newly allocated card and re-exported. The import does not invent a destination item.
<!-- AC:END -->
