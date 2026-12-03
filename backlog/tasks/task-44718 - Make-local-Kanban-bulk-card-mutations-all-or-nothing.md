---
id: TASK-44718
title: Make local Kanban bulk card mutations all-or-nothing
status: To Do
assignee: []
created_date: '2026-12-03 01:40'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:2332'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:2351'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:2361'
  - Tests/Kanban/test_local_kanban_service.py
  - 'Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:184'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit kanban-bulk (P2).

Bulk archive of an existing card followed by a missing ID raised but left the first card archived. The bulk move/archive/unarchive paths delegate to individual committing mutations; callers cannot retry the batch as a unit.

Use one transaction for each bulk operation under the documented local Kanban contract.

Related work and boundaries

ADR-237. PRs #3860/#3883 concern other local Kanban operations.

Evidence locations

- tldw_chatbook/Kanban_Interop/local_kanban_service.py:2332
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:2351
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:2361
- Tests/Kanban/test_local_kanban_service.py
- Docs/superpowers/specs/2026-05-01-local-skills-kanban-parity-design.md:184
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A late missing or invalid ID leaves all cards' previous positions/archive states and related activity records intact for each supported bulk mutation.
- [ ] #2 A valid multi-card batch persists all requested changes once, as verified on a freshly opened SQLite connection.
<!-- AC:END -->
