---
id: TASK-49400
title: Close a queued turn in the database when its trace record cannot be saved
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-26 00:55'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With request capture on, a send is saved first and its trace record second. When the trace record of a queued message cannot be saved, the chat shows that turn as failed, but the database still lists it as the chat's unfinished turn. Every later send in that chat is then refused with "Couldn't save the prepared turn. Retry or cancel.", and nothing on screen lets the user clear it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a queued message fails this way, the next send in the same chat is accepted and stays in the same conversation
- [ ] #2 The failed reply is saved and shown as failed
- [ ] #3 If the failed turn cannot be closed either, the chat offers response recovery, and discarding it lets the next send through
- [ ] #4 A chat whose first saved turn fails this way keeps the conversation that was saved for it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that queue a message through the real queue and fail its trace record, and watch them fail on `dev`.
2. On that exit, close the turn with the settlement already used for turns cancelled before the provider, instead of marking the reply failed only in memory.
3. If that write fails too, hand the turn to response recovery.
4. Compare neighbouring queue, recovery and trace tests with `dev`.
<!-- SECTION:PLAN:END -->
