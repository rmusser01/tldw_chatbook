---
id: TASK-64937
title: Console a Retry can send a request without its question
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-29 18:05'
labels:
- bug
- console
priority: high
dependencies:
- TASK-58147
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A paused send can be refused when the user presses **Retry send**, for example by the emergency stop or a failing hook. The question is then taken back. When it cannot be removed because the database is locked, the send returns to its card. The next Retry is accepted, but the request leaves the question out, so the model answers something the user did not ask. TASK-58147 (PR 4633) already fixed the other half: a refused Retry no longer blocks the chat's later messages.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a refused question cannot be removed, its send is back on its card and the next Retry sends the question
- [ ] #2 This holds for a send paused by a Library search and for one paused by a changed provider, and for a queued message
- [ ] #3 A first send whose question cannot be removed is still marked as not sent
- [ ] #4 A Retry refused by a blocking hook, a skill, a failed request build or a busy workspace leaves the chat usable, and so does a refused agent chat start
<!-- AC:END -->

## Implementation Plan

1. Reproduce it on PR 4633 with a question that cannot be removed.
2. End the send first at every refusal before the acceptance, and mark its question afterwards, unless the send is back on its card.
3. Pin the refusals that the tests of TASK-58147 do not cover.
