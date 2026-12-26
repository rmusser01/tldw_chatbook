---
id: TASK-49397
title: 'Check whether a prompt mix-in drops a plugin skill''s tool limit'
status: To Do
assignee: []
created_date: '2026-12-26 00:35'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading while reviewing TASK-49393, not measured. When a prompt mix-in is active, `compose_mixin_content` joins the message into a plain string, so a plugin skill's text loses the attribution that carries its `allowed_tools` limit and its size budget. The limit may then not apply to that message.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 It is established by a test whether a plugin skill's `allowed_tools` limit and size budget still apply when a prompt mix-in is active
- [ ] #2 If they do not, they apply after the fix
<!-- AC:END -->
