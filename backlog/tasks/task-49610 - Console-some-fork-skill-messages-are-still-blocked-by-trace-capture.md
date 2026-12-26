---
id: TASK-49610
title: 'Console: some fork-skill messages are still blocked by trace capture'
status: To Do
assignee: []
created_date: '2026-12-26 04:00'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on, two kinds of fork-skill message (a skill with `context: fork`) are still refused with `unsupported_surface_change` in a chat that has earlier messages. Both were refused before TASK-49395 too, with `trace_owner_unavailable`.

1. An ordinary send from an agent chat whose project folder has an `AGENTS.md`. Measured in the controller harness with the user's own fork skill. The message after it is not sent either, because the chat stays paused on the refusal. The direct lane is not affected by the `AGENTS.md`. A prompt hook that adds context has the same effect, measured in the direct lane. By reading, so may a history of more than 256 rows.
2. Regenerate, Edit & resend and Resend. Measured with a plugin fork skill, both lanes. Continue works, and so does the message after a failed fork-skill turn.

The user sees "Not sent: trace capture could not start"; Capture Off for that send works around it.

A fork skill leaves the history out on purpose. The planner accepts that only when exactly one new row replaces the history. A project or hook row is a second one, and the replay actions always go through the rewritten-tail proof (`Chat/console_trace_rewritten_tail.py`), which needs the user's message to follow the saved history. Accepting either changes what ADR-337 proves, so it needs the owner's approval.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner has decided how a request that leaves the history out on purpose is proven, and ADR-337 records it
- [ ] #2 With capture on, in a chat with earlier messages, a fork-skill message and the one after it are answered and captured when the project folder has an AGENTS.md or a prompt hook adds context (`test_an_own_fork_skill_is_sent_and_captured` loses its expected failure)
- [ ] #3 The same holds for Regenerate, Edit & resend and Resend of a fork-skill message, in both lanes
- [ ] #4 A request that lost its history for any other reason is still refused
<!-- AC:END -->
