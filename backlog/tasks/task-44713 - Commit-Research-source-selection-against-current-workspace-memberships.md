---
id: TASK-44713
title: Commit Research source selection against current workspace memberships
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:37'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:1159'
  - 'tldw_chatbook/Research_Workspace/local_adapter.py:1174'
  - 'tldw_chatbook/Workspaces/registry_service.py:1534'
  - 'tldw_chatbook/Workspaces/registry_service.py:3693'
  - 'tldw_chatbook/UI/Screens/research_workspace_screen.py:1280'
  - Tests/Research_Workspace/test_source_adapters.py
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit scope-race (P2).

Research Select and Remove run under different worker groups. Pausing selection of sources 1 and 2 just before its write, then removing 2, let both calls succeed. Real SQLite contained membership 1 alone and the shared RAG scope still contained 1 and 2.

Let the registry validate membership and commit the selected scope atomically, or reject a stale revision and refresh the selection.

Related work and boundaries

TASK-21508 introduced selection. PR #3771 leaves these two operations separate.

Evidence locations

- tldw_chatbook/Research_Workspace/local_adapter.py:1159
- tldw_chatbook/Research_Workspace/local_adapter.py:1174
- tldw_chatbook/Workspaces/registry_service.py:1534
- tldw_chatbook/Workspaces/registry_service.py:3693
- tldw_chatbook/UI/Screens/research_workspace_screen.py:1280
- Tests/Research_Workspace/test_source_adapters.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After both orderings of a concurrent remove/select finish, every explicit local source ID in persisted scope remains a member.
- [x] #2 A deterministic two-owner SQLite test verifies the result returned to the caller and the persisted scope, including a valid selection that commits unchanged.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Research_Workspace/local_adapter.py and add or run the focused regression before modifying production code.
2. Let the registry validate membership and commit the selected scope atomically, or reject a stale revision and refresh the selection.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A deterministic two-owner SQLite test verifies the result returned to the caller and the persisted scope, including a valid selection that commits unchanged.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 102 registry and Research adapter tests passed. Two database owners exercised both remove/select orders. A warmed Console reader observed committed membership changes and preserved prior state on rollback. [Implementation PR #3944](https://github.com/rmusser01/tldw_chatbook/pull/3944).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Research_Workspace/test_source_adapters.py`, `Tests/Workspaces/test_workspace_registry_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
