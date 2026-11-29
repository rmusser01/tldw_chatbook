---
id: TASK-42658
title: "Send without capture after a blocked capture-on Send, then a captured message, is blocked with prompt mix-ins (completed_tool_turn_revision) or AGENTS.md (completed_tool_turn_unavailable)"
status: To Do
assignee: []
created_date: 2026-11-28 23:25
updated_date: 2026-11-28 23:25
labels:
- follow-up
- console
- trace
priority: medium
references:
- tldw_chatbook/Chat/console_trace_continuation.py
- tldw_chatbook/Chat/console_trace_service.py
- backlog/decisions/337-console-reference-backed-semantic-trace-ledger.md
- backlog/tasks/task-33621.6 - Console-trace-blocked-recovery-dead-ends-Cancel-send-refuses-and-Retry-capture-or-Send-without-capture-raise-a-false-delivery-status-is-unknown-on-the-source-device-warning.md
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the review of PR #3717 (2026-11-28) and checked on both trees. It is on dev.

With Capture on, a Console send's first call gets HTTP 429, the agent's in-place retry reserves nothing, and the send pauses on the trace card. The user picks **Send without capture** and the turn is answered. The next captured message is then blocked with "Trace capture could not start. Retry, Send without capture, or Cancel." when the chat has prompt mix-ins or project instructions (AGENTS.md). Nothing is sent.

Measured on 2026-11-28 with the real controller, bridge, gateway and trace factory (`Tests/Chat/test_console_project_instruction_traces.py::_project_console`, hosted, faked HTTP 429 then 200, the second reservation refused as `trace_tool_chain_unavailable`, then `send_without_capture`, then a captured message). Dev 9ab5622f3d and the PR #3717 branch (fu/r29-p3717) gave the same results:

| Chat | The turn after Send without capture | Reservation refusal |
|---|---|---|
| no AGENTS.md, no mix-ins | sent and traced, and so is the next | none |
| mix-ins | blocked, 2 requests in all | `completed_tool_turn_revision` |
| AGENTS.md | blocked, 2 requests in all | `completed_tool_turn_unavailable` |
| AGENTS.md and mix-ins | blocked, 2 requests in all | `completed_tool_turn_revision` |

The turn's trace ends at the failed first call, and the reply it answered was sent untraced, so the completed-turn transition finds no verified response for it. The blocked message waits on the trace card. Not fixed in PR #3717.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After Send without capture answers a turn whose captured first call failed, the next captured message is sent and traced in a chat with prompt mix-ins, with AGENTS.md, and with both
- [ ] #2 The rule that admits it is recorded in ADR-337 with the owner's approval, and every other earlier call state of that turn is still refused
- [ ] #3 Tests for the three shapes are red before the fix and green after, with negative controls
<!-- AC:END -->
