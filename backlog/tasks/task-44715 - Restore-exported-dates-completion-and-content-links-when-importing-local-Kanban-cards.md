---
id: TASK-44715
title: >-
  Restore exported dates, completion and content links when importing local
  Kanban cards
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:38'
updated_date: '2026-12-12 23:52'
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
- [x] #1 Public export/import preserves both card dates and due_complete, including null/false and populated/true cases.
- [x] #2 An exported note or media association to a valid destination item is attached to the newly allocated card and re-exported. The import does not invent a destination item.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Kanban_Interop/local_kanban_service.py and add or run the focused regression before modifying production code.
2. Restore the exported fields and remap link ownership to the imported card. Use an already-valid external target for the link test.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: An exported note or media association to a valid destination item is attached to the newly allocated card and re-exported. The import does not invent a destination item.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 19 archive and service tests passed. Real databases retain ordered comments, dates, completion, linked content and full rollback after late validation failure. [Implementation PR #3939](https://github.com/rmusser01/tldw_chatbook/pull/3939).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Kanban/test_local_kanban_archives.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
