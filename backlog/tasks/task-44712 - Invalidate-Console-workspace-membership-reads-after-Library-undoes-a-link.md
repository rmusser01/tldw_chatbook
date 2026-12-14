---
id: TASK-44712
title: Invalidate Console workspace membership reads after Library undoes a link
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:36'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Workspaces/registry_service.py:1494'
  - 'tldw_chatbook/Workspaces/registry_service.py:1519'
  - 'tldw_chatbook/UI/Screens/library_screen.py:14124'
  - 'tldw_chatbook/UI/Console_Modules/workspace.py:7708'
  - 'tldw_chatbook/Workspaces/display_state.py:848'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit unlink-cache (P2).

Library Undo removes the membership from SQLite through unlink_membership. A warmed Console registry reader continued returning conversation c1 after a successful unlink. Its generation remained 3 and a direct registry read returned no rows.

Publish the membership generation after the successful unlink commits, using the same owner that invalidates link reads.

Related work and boundaries

TASK-22201 covers link invalidation. TASK-32107 added Undo. PRs #3771 and #3610 leave this inverse path intact.

Evidence locations

- tldw_chatbook/Workspaces/registry_service.py:1494
- tldw_chatbook/Workspaces/registry_service.py:1519
- tldw_chatbook/UI/Screens/library_screen.py:14124
- tldw_chatbook/UI/Console_Modules/workspace.py:7708
- tldw_chatbook/Workspaces/display_state.py:848
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A warmed Console handoff list drops a conversation after a successful Library Undo without restarting or making another workspace mutation.
- [x] #2 A failed/rolled-back unlink preserves the existing membership and the cache remains consistent. Exercise the real registry and a warmed reader.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/166-agent-assisted-archive-recovery.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Workspaces/registry_service.py and add or run the focused regression before modifying production code.
2. Publish the membership generation after the successful unlink commits, using the same owner that invalidates link reads.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A failed/rolled-back unlink preserves the existing membership and the cache remains consistent. Exercise the real registry and a warmed reader.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 102 registry and Research adapter tests passed. Two database owners exercised both remove/select orders. A warmed Console reader observed committed membership changes and preserved prior state on rollback. [Implementation PR #3944](https://github.com/rmusser01/tldw_chatbook/pull/3944).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research_Workspace/test_source_adapters.py`, `Tests/Workspaces/test_workspace_registry_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
