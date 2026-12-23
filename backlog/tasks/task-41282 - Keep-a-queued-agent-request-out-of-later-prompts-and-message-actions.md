---
id: TASK-41282
title: Keep a queued agent request out of later prompts and message actions
status: To Do
created_date: 2026-12-23 02:50
dependencies:
- TASK-41281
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
A request sent to a named agent is saved in the transcript as a user message. The main model must not read it as something the user asked it, and it must not be edited or sent again as an ordinary prompt. Copies of the chat must still know what it is.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Later prompts, Continue, retries and summaries for the main model never include a delegated request. Copy and export still show it.
- [ ] #2 Edit, Resend, Continue and Edit and Resend are not offered on a delegated request. Calling them directly changes nothing, calls no model and starts no agent.
- [ ] #3 When a delegated request follows a broken turn, Resend does not pick the older turn or delete anything.
- [ ] #4 A forked, saved or reopened chat keeps the request's text and its delegated mark. A copy gets a new message ID, no link to the original run and no result to deliver.
- [ ] #5 Chat Sync never sends a delegated request, live or during catch-up. The messages around it keep their order and parents.
<!-- AC:END -->
