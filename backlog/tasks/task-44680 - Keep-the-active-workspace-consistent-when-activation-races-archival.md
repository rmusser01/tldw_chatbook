---
id: TASK-44680
title: Keep the active workspace consistent when activation races archival
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 Activation checks archive state and changes active rows as one consistent database operation.
- [ ] #2 When archive wins, activation fails without clearing a valid previous active workspace.
- [ ] #3 A real database race test covers operation order and verifies persisted state and visible active selection.
<!-- AC:END -->
