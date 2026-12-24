---
id: TASK-48451
title: Capture the message after a background agent's result
status: Done
created_date: 2026-12-23 17:50
dependencies:
- TASK-41282
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/337-console-reference-backed-semantic-trace-ledger.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In a chat that uses AGENTS.md or prompt mix-ins, trace capture refused the user's next message after a background agent's result had reached Main. It also refused Continue on that reply, in every chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The user's next message, and the one after it, are sent and captured after a wake, with AGENTS.md, with prompt mix-ins and without either.
- [x] #2 Continue on a wake reply, and the messages after it, are sent and captured.
- [x] #3 A row of any other kind between two history rows still refuses the capture.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real controller, agent bridge and trace factory.
2. Let the saved-branch proof pass over an automatic turn's notice, by role and origin.
3. Extend the unit table of passed-over rows and amend ADR-337.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
One cause behind both symptoms. A wake saves its notice as a `system` row between the previous reply and its own, and no later request carries that row. The branch proof walks saved parents and passed over only run hooks' rows and requests to a named agent.

It now also passes over the notices of automatic turns (`agent_wake`, and `goal_iteration`, which the same code writes). A unit test had pinned the wake row as refused; that expectation changed.

Files: `Chat/console_trace_rewritten_tail.py`, ADR-337 (amendment 2026-12-23).

Checked: `Tests/Chat/test_console_trace_action_calls.py::test_the_next_message_is_traced_past_a_wake` (12 cases). Before the change, the message after a wake was refused with AGENTS.md and with mix-ins, after two wakes and after Regenerate with AGENTS.md, and Continue was refused in all three kinds of chat. All 12 pass now. `test_only_a_run_hooks_row_between_history_rows_is_passed_over` has the new rows, and the query keeps its pinned plan with no scan.
<!-- SECTION:NOTES:END -->
