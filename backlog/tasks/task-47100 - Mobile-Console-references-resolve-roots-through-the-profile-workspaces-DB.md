---
id: TASK-47100
title: Mobile Console references resolve roots through the profile workspaces DB
status: To Do
assignee: []
created_date: '2026-12-13 22:20'
labels:
  - web-server
  - console
  - workspaces
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Noticed during TASK-46524, not checked at runtime. On the mobile service, a Console @-reference goes through `ReferenceAuthority`, which resolves workspace roots through the default registry factory. That factory uses the profile's `tldw_chatbook_workspaces.db`, not the mobile engine's own `workspaces.db`. A phone reference could therefore resolve against different roots than the phone's own workspace list shows.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes record, with a test or probe, which workspaces DB a mobile-service @-reference resolves roots against
- [ ] #2 If it differs from the mobile engine's workspace source, references use the mobile engine's roots (or the mismatch is recorded as intended, with the reason)
<!-- AC:END -->
