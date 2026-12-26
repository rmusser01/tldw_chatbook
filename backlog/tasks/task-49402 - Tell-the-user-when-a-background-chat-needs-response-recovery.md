---
id: TASK-49402
title: Tell the user when a background chat needs response recovery
status: To Do
assignee: []
created_date: '2026-12-26 02:42'
labels:
  - console
  - bug
dependencies:
  - TASK-49400
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a turn cannot be closed after a failure, its chat waits for the user to choose Retry response or Discard. If that chat is not the open one, nothing says so: failure notices are published only for turns that completed or failed, and a chat in recovery is blocked. Its queue stops and the user finds out only on opening the chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a turn in a chat that is not open goes to response recovery, the user gets a notice that names the chat
- [ ] #2 A chat that is open gets no extra notice
- [ ] #3 A turn that completed or failed still produces exactly one notice
<!-- AC:END -->
