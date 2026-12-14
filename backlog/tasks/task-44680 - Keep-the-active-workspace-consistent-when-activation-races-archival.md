---
id: TASK-44680
title: Keep the active workspace consistent when activation races archival
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - workspaces
dependencies: []
references:
  - 'tldw_chatbook/Workspaces/registry_service.py:1017-1038'
  - 'tldw_chatbook/Workspaces/registry_service.py:1328-1344'
  - 'tldw_chatbook/UI/Screens/settings_screen.py:27228-27242'
  - 'tldw_chatbook/UI/Screens/settings_screen.py:27299-27381'
  - 'tldw_chatbook/UI/Console_Modules/workspace.py:2202-2216'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-26 (P2) on dev f6f6e6c5a4.

Activation checks that the target is unarchived before its write transaction. Archival from another path can commit in between, after which activation clears the previous active workspace and marks the archived row active. A deterministic real WorkspaceDB test showed an error was returned after committing an archived active row and leaving no active workspace visible.

Source evidence

- tldw_chatbook/Workspaces/registry_service.py:1017-1038,1328-1344
- tldw_chatbook/UI/Screens/settings_screen.py:27228-27242,27299-27381
- tldw_chatbook/UI/Console_Modules/workspace.py:2202-2216

Existing work checked

Searched activation/archival collisions and the exact error text in existing tasks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Activation checks archive state and changes active rows as one consistent database operation.
- [x] #2 When archive wins, activation fails without clearing a valid previous active workspace.
- [x] #3 A real database race test covers operation order and verifies persisted state and visible active selection.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/166-agent-assisted-archive-recovery.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Workspaces/registry_service.py and add or run the focused regression before modifying production code.
2. Activation checks archive state and changes active rows as one consistent database operation.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A real database race test covers operation order and verifies persisted state and visible active selection.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 64 workspace registry tests passed. Two SQLite owners archive the target during activation and verify that the previous active selection survives. [Implementation PR #3930](https://github.com/rmusser01/tldw_chatbook/pull/3930).

On December 12, 2026, verified the fix delivered by [#4000](https://github.com/rmusser01/tldw_chatbook/pull/4000) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Workspaces/test_workspace_registry_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
