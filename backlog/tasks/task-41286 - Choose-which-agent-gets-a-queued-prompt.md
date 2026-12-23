---
id: TASK-41286
title: Choose which agent gets a queued prompt
status: To Do
created_date: 2026-12-23 02:50
dependencies:
- TASK-41285
assignee: []
labels:
- console
- agents
priority: medium
references:
- backlog/decisions/137-queued-console-agent-delegation.md
- Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Everything needed to send a queued prompt to a named agent exists, but the Console has no way to choose one. Let the user pick the agent before queueing and change it in the queue, and show what the queue and the agent are doing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The user can choose Main or an enabled named agent before queueing, by keyboard or mouse, and change it for a waiting prompt. Main is the default and automatic prompts offer no choice.
- [ ] #2 The choice belongs to that chat's draft. It survives a chat switch and a refusal, and resets only when that prompt is accepted.
- [ ] #3 The queue says when it is waiting for a free agent and when results are ready but queued prompts go first. Resume and Clear stay available for a request that could not be saved, even with nothing left in the queue.
- [ ] #4 A running, waiting or failed agent stays visible when the queue is empty.
- [ ] #5 The whole path is checked in the running app on a disposable profile, including stop, leave and return, and restart. The Console user guide describes it.
<!-- AC:END -->
