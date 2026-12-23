---
id: TASK-41285
title: Keep queued agent work inside a Temporary Chat private
status: To Do
created_date: 2026-12-23 02:50
dependencies:
- TASK-41284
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
A Temporary Chat can use a queued agent too. Its results and progress must stay in memory, and saving the chat must not race with an agent that is still working.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The agent, its result, its wake and any agents they start exist only in memory. Nothing about them reaches the saved databases.
- [ ] #2 Save and Save-and-send are refused with a reason while such work is running or a wake is being accepted, and work again when it ends.
- [ ] #3 After Save the transcript keeps the request text and its delegated mark. Private results, progress and allowances are not copied, and late results never reach the saved chat. A failed Save loses nothing.
- [ ] #4 A finished result can be read from the chat's agent history until the chat is saved or closed, and never through another chat.
- [ ] #5 A result whose completion signal was lost is still found and delivered once.
<!-- AC:END -->
