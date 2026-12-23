---
id: TASK-41283
title: Bring a queued agent result back only to the branch that asked
status: To Do
created_date: 2026-12-23 02:50
dependencies:
- TASK-41282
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
A finished background agent wakes the main model with its result. For a queued request that must happen once, only after the result is confirmed, and only while the chat still shows the branch the request belongs to.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A confirmed result wakes its chat once. An agent that is known never to have started reports that once. An unconfirmed end wakes nothing.
- [ ] #2 On another branch the result stays visible and undelivered, without repeated attempts and without holding up newer results. Returning to its branch allows one delivery.
- [ ] #3 A branch change, rewind or delete during a wake either prevents the wake before it is charged, or leaves it for review with its charge kept and no model call.
- [ ] #4 Results and progress from agents that a queued wake starts follow the same branch rule. A wake can read only the reports it was accepted for.
- [ ] #5 Work that began with a queued request cannot start a new chat by itself. Drafting one with the usual confirmation still works.
- [ ] #6 Ordinary agent results behave as before.
<!-- AC:END -->
