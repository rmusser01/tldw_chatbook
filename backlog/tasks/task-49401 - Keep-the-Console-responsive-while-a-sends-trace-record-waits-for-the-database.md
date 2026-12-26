---
id: TASK-49401
title: Keep the Console responsive while a send's trace record waits for the database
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
With request capture on, the trace record of every send is written on the event loop. While another connection holds the database's write lock, the whole UI stops until the lock clears or the connection timeout (15 s) runs out. If the write then fails for a queued or agent-started turn, closing that turn (TASK-49400) waits on the event loop the same way. In a test with the lock held for 4 s, the close alone stalled the loop for 4.06 s.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While another connection holds the write lock, writing a send's trace record does not stall the event loop
- [ ] #2 Closing a queued or agent-started turn whose trace record failed does not stall the event loop
- [ ] #3 Stopping, closing the chat or quitting during either write leaves the turn closed or offered for recovery, never both and never neither
<!-- AC:END -->
