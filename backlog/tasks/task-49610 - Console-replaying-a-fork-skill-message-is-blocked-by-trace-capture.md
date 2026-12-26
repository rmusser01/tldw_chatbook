---
id: TASK-49610
title: 'Console: replaying a fork-skill message is blocked by trace capture'
status: To Do
assignee: []
created_date: '2026-12-26 04:00'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on, Regenerate, Edit & resend and Resend of a message that names a skill with `context: fork` are refused with `unsupported_surface_change` when the chat has earlier messages. Measured with a plugin fork skill in the controller harness, both lanes, after TASK-49395 made the first send work. The user sees "Not sent: trace capture could not start"; Capture Off for that send works around it. Continue, the next message, and a message after a failed fork-skill turn are answered and captured.

These actions record their turn again through the rewritten-tail proof (`Chat/console_trace_rewritten_tail.py`), which needs the user's message to follow the saved history in the request. A fork skill leaves that history out on purpose. Accepting it changes what ADR-337 proves, so it needs the owner's approval.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner has decided how a request that leaves the history out on purpose is proven, and ADR-337 records it
- [ ] #2 With capture on, Regenerate, Edit & resend and Resend of a fork-skill message are answered and captured in a chat with earlier messages, in both lanes
- [ ] #3 A request that lost its history for any other reason is still refused
<!-- AC:END -->
