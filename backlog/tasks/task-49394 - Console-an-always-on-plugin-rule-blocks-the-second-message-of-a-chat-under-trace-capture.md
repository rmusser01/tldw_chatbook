---
id: TASK-49394
title: 'Console: an always-on plugin rule blocks the second message of a chat under trace capture'
status: To Do
assignee: []
created_date: '2026-12-26 00:23'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default) and a plugin whose rule is always on, the first message of a chat is answered and the second stops at the "Trace capture blocked" card with `unsupported_surface_change`. Measured in the real app on `dev` 03ada2ae09 with plain messages. The rule is sent as its own message each time and is not saved, so the second request no longer holds the first one's copy. Prompt hook context had the same problem until TASK-33620.1.18.1.9 gave it its own trace component.
Found while working on TASK-49393.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With capture on and an always-on plugin rule enabled, several messages in one chat are answered and captured
- [ ] #2 A test drives at least two messages with the real plugin service and trace factory, and fails on the old code
<!-- AC:END -->
