---
id: TASK-49396
title: 'Console: changing PII redaction after a skill message blocks the next message'
status: To Do
assignee: []
created_date: '2026-12-26 00:23'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on, a message that names a skill and is sent with PII redaction on is answered. If redaction is then off for the next message, that message is refused with `completed_tool_turn_policy`. Two plain messages survive the same change. Measured on `dev` 03ada2ae09 in the controller harness, with the user's own skill and with a plugin skill; not tried in the app or in the other direction.
Found while working on TASK-49393.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With capture on, the message after a skill message is answered and captured when PII redaction changed in between, in both directions
- [ ] #2 A test covers it and fails on the old code
<!-- AC:END -->
