---
id: TASK-50463
title: 'Console: voice turns do not carry always-on plugin rules'
status: To Do
assignee: []
created_date: '2026-12-26 18:30'
labels:
  - console
  - plugins
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A voice turn builds its request without the skill step, so an always-on plugin rule applies to typed messages but not to spoken ones, and nothing tells the user. Either voice turns carry the rules or the difference is deliberate and documented.
Found by reading in the review of PR 4485; not reproduced yet, and older than that change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 It is decided whether voice turns carry always-on plugin rules
- [ ] #2 The app does what was decided, and the User Guide says so
<!-- AC:END -->
