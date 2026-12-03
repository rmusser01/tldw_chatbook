---
id: TASK-44712
title: Invalidate Console workspace membership reads after Library undoes a link
status: To Do
assignee: []
created_date: '2026-12-03 01:36'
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
- [ ] #1 A warmed Console handoff list drops a conversation after a successful Library Undo without restarting or making another workspace mutation.
- [ ] #2 A failed/rolled-back unlink preserves the existing membership and the cache remains consistent. Exercise the real registry and a warmed reader.
<!-- AC:END -->
