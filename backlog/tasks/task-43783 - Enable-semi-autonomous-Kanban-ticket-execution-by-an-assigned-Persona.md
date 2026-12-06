---
id: TASK-43783
title: "Enable semi-autonomous Kanban ticket execution by an assigned Persona"
status: To Do
assignee: []
created_date: '2026-12-01 09:20'
updated_date: '2026-12-01 14:40'
labels:
- kanban
- personas
- agents
priority: medium
references:
- tldw_chatbook/UI/Kanban/kanban_board_screen.py
- tldw_chatbook/Agents/automatic_work_runtime.py
- backlog/decisions/237-kanban-board-port-and-data-ownership.md
dependencies:
- TASK-43781
- TASK-43782
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With TASK-43781 and TASK-43782 an agent can move cards and a user can assign a card to a persona, but nothing starts the work. Connect the board to the Console so a user can send a card to its assigned persona, the persona works on it under its own tool policy, and the card moves to reflect the run.

Scope agreed with the owner (2026-12-01): the per-run, human-present model. The user starts each ticket's run; the session's normal approval flow governs every tool call; nothing runs unattended. An unattended queue over a board of assigned cards is a later, separate task, because "what may an agent do with a card while nobody is at the screen" is its own decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 From `KanbanBoardScreen`, a user can start a run for the selected card that opens a Console session as the card's assigned persona, with the card as the first prompt.
- [ ] #2 When the run starts, the card moves to `Doing` (or the board's in-progress column) and records the run's id in its metadata.
- [ ] #3 The persona runs with its own system prompt, the workspace's assistant defaults and narrowing `policy_rules`, and the local Kanban tools; every mutating call still goes through the session's approval flow.
- [ ] #4 When the run ends, the card moves to `Review` (or is left where it is on failure) and receives a comment summarising what was done and what was verified.
- [ ] #5 A card without an assigned persona cannot be run, and the board says why.
- [ ] #6 End-to-end tests cover a full `To Do` -> `Doing` -> `Review` lifecycle with a local persona.
<!-- AC:END -->
