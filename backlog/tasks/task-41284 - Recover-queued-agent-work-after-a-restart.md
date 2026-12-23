---
id: TASK-41284
title: Recover queued agent work after a restart
status: To Do
created_date: 2026-12-23 02:50
dependencies:
- TASK-41283
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The app can close between an agent starting, its request being written and its result arriving. After a restart the user must still find the result, and nothing may run twice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a restart a finished result with its transcript row is delivered once.
- [ ] #2 If the row is missing or does not match, the result stays visible with the notice "Delegated request could not be restored", and nothing is delivered or overwritten.
- [ ] #3 Work that was cut off, or that has no confirmed end, is shown for review and starts nothing.
- [ ] #4 A saved queued agent can be continued only by the work it belongs to. Any other attempt is refused before its text is read or a model is called.
<!-- AC:END -->
