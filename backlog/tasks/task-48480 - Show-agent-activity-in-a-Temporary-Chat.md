---
id: TASK-48480
title: Show agent activity in a Temporary Chat
status: To Do
created_date: 2026-12-24 12:00
dependencies:
- TASK-41285
assignee: []
labels:
- console
- agents
priority: medium
references:
- backlog/decisions/137-queued-console-agent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console's Agent section finds its chat by the saved conversation id. A Temporary Chat has none, so the section stays empty there: no agent rows, no Paused notice and no View all runs, although agents do run in such chats. Found in the review of TASK-48452.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 In a Temporary Chat the Agent section shows its agents, with cancel, steering and drill-in.
- [ ] #2 A Paused notice of a Temporary Chat is shown there, and View all runs opens that chat's runs and closes the notice as in a saved chat.
- [ ] #3 Nothing about a Temporary Chat's agents is written to disk by looking at them.
- [ ] #4 After Save, the section keeps showing the chat's agents that were saved with it.
<!-- AC:END -->
