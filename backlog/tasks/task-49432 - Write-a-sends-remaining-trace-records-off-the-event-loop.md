---
id: TASK-49432
title: Write a send's remaining trace records off the event loop
status: To Do
assignee: []
created_date: '2026-12-26 04:20'
labels:
  - console
  - bug
dependencies:
  - TASK-49401
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-49401 moved a new send's trace record, and the closing of a turn whose record failed, off the event loop. The same kind of write still runs on it in seven places: Retry on a turn paused by a lost trace record, Cancel on that turn (which records the user's message and then discards the turn), the records of message actions (Continue, Regenerate, Edit & resend) and of provider retries, the trajectory record of the user's own message, which every send writes when its turn is shown in the chat, the message holding the context a `UserPromptSubmit` hook added to a send, and a capture or privacy choice made for a chat before its first message, which is saved when that first turn is shown (`publish_durable_turn_identity`). While another connection holds the database's write lock, each of them stops the whole UI until the lock clears or the connection timeout (15 s) runs out. The trajectory record tries again after a refused write, so it can wait several times over.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While another connection holds the write lock, sending a message does not stall the event loop at any point between the saved turn and the provider call
- [ ] #2 While another connection holds the write lock, Retry or Cancel on a turn paused by a lost trace record does not stall the event loop
- [ ] #3 While another connection holds the write lock, the trace records of Continue, Regenerate, Edit & resend and of a provider retry do not stall the event loop
- [ ] #4 Stopping, closing the chat or quitting during any of these writes leaves the turn closed or offered for recovery, never both and never neither
<!-- AC:END -->
