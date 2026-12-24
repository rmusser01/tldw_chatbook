---
id: TASK-48481
title: Let the user send a held agent result to Main
status: To Do
created_date: 2026-12-24 12:00
dependencies:
- TASK-48450
assignee: []
labels:
- console
- agents
priority: medium
references:
- backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A wake that was blocked, or cut off by a restart, holds its results for review. The Paused notice asks the user to review View all runs, but nothing they do there delivers the results or ends the notice. A user who has fixed the cause, for example by approving a skill, has no way on. Found in the review of TASK-48450.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The user can send a held result to Main with one explicit action, and it is delivered at most once per action.
- [ ] #2 The user can end the notice without sending the result.
- [ ] #3 Nothing is sent again without such an action, also after a restart.
- [ ] #4 If the earlier wake may have reached the model, the action says so first.
<!-- AC:END -->
