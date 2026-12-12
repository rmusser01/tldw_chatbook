---
id: TASK-44718
title: Make local Kanban bulk card mutations all-or-nothing
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:40'
updated_date: '2026-12-12 23:52'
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
- [x] #1 A late missing or invalid ID leaves all cards' previous positions/archive states and related activity records intact for each supported bulk mutation.
- [x] #2 A valid multi-card batch persists all requested changes once, as verified on a freshly opened SQLite connection.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Kanban_Interop/local_kanban_service.py and add or run the focused regression before modifying production code.
2. Use one transaction for each bulk operation under the documented local Kanban contract.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A valid multi-card batch persists all requested changes once, as verified on a freshly opened SQLite connection.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 19 local Kanban tests passed. Each of five bulk mutation families rolled back after a late failure. Independent SQLite readers confirmed card, label and activity state. [Implementation PR #3943](https://github.com/rmusser01/tldw_chatbook/pull/3943).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Kanban/test_local_kanban_bulk_transactions.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
