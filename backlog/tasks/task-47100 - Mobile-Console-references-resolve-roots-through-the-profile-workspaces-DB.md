---
id: TASK-47100
title: Mobile Console references resolve roots through the profile workspaces DB
status: To Do
assignee: []
created_date: '2026-12-13 22:20'
updated_date: '2026-12-13 22:42'
labels:
  - web-server
  - console
  - workspaces
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Noticed during TASK-46524, read from code and not checked at runtime. On the mobile service, a Console @-reference goes through `ReferenceAuthority`, which takes its registry from the default factory (`roots_api._registry_factory()`), over the profile's `tldw_chatbook_workspaces.db`, not the mobile engine's own `workspaces.db`. No Chat module binds `run_workspace`, so `_run_scope()[0]` is None for a reference read and `ReferenceAuthority._capture` falls back to that registry's `get_active_workspace()` (`Chat/console_reference_preparation.py:89-92`). A phone @-reference therefore resolves against the desktop's active workspace and its bound folders, whatever workspace the phone's session is in.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes record, with a test or probe, which workspaces DB a mobile-service @-reference resolves roots against
- [ ] #2 If it differs from the mobile engine's workspace source, references use the mobile engine's roots (or the mismatch is recorded as intended, with the reason)
<!-- AC:END -->
