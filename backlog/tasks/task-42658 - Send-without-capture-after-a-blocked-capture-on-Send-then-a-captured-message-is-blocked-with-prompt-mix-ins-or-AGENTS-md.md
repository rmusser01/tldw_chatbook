---
id: TASK-42658
title: "Send without capture after a blocked capture-on Send, then a captured message, is blocked with prompt mix-ins (completed_tool_turn_revision) or AGENTS.md (completed_tool_turn_unavailable)"
status: Done
assignee:
  - '@claude'
created_date: 2026-11-28 23:25
updated_date: '2026-11-30 22:06'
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
- [x] #1 After Send without capture answers a turn whose captured first call failed, the next captured message is sent and traced in a chat with prompt mix-ins, with AGENTS.md, and with both
- [x] #2 The rule that admits it is recorded in ADR-337 with the owner's approval, and every other earlier call state of that turn is still refused
- [x] #3 Tests for the three shapes are red before the fix and green after, with negative controls
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Round 30, trace stream (design note: scratchpad r30-trace-design.md):
1. Measure each shape on dev with the real controller, bridge, gateway, store and trace factory.
2. ADR-337 amendment 2026-11-30 records the owner's decision ("Re-record the turn (Recommended)") verbatim and the rule.
3. Build it on the after-action proof: `after_action_call(rerecord=True)`, `_untraced_replies`, the runtime's fallback after the existing proofs refuse, the witness flag rechecked at binding, the widened skipped reply.
4. Real-controller tests red on dev, ledger tests for the states that stay refused, mutations.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Built 2026-11-30** (owner decision 2026-11-30, "Re-record the turn (Recommended)"; ADR-337 amendment 2026-11-30).

*Root cause.* The next request replaces the turn's recorded rows (its mix-in row, or its AGENTS.md rows on the agent path) with its clean user row, its saved reply if any, and the new message. Only the completed-turn proof (a verified response of the turn's last call) or the after-action proof (an action's settled run) could replace them; a turn of unknown delivery, or one answered without capture, has neither.

*Rule.* After the existing proofs refuse the next send's first call (`_REFUSALS_A_RERECORD_MAY_LIFT` in `Chat/console_trace_runtime.py`), the latest sent call of an earlier turn that bore no response, `dispatch_unknown`/`dispatch_started`, or `error` with a reply answered without capture, lets the call re-record that turn as the send after an action's run does (`after_action_call(..., rerecord=True)` in `Chat/console_trace_action_calls.py`: a send's first call's appended user row counts too; `_untraced_replies` in `Chat/console_trace_rewritten_tail.py`: only replies no call of the turn bore). The witness carries `after_rerecord`, and binding re-reads the same evidence. `unanswered_reply` now also skips a reply that holds nothing in any state (a Stop before any response, a crash during a Regenerate), as the request builder does. Calls keep their states.

*Measured on dev a1e85a8fc9 (refused) and after (captured):* Send without capture after a failed captured first call, then two messages (agent): mix-ins and AGENTS.md+mix-ins `completed_tool_turn_revision`, AGENTS.md `completed_tool_turn_unavailable` on dev; captured after. The failed call stays `error`. AC #2: the other earlier call states stay refused (`test_which_last_calls...`: a reservation, a call that bore a response, a stopped call; `test_a_re_recorded_turn_carries_only_its_untraced_replies`: a failed turn with no reply answered outside the trace, a reply a call of the turn bore, a user row).

*Tests* (`Tests/Chat/test_console_trace_action_calls.py`, P0 restore): `test_the_message_after_a_stop_before_any_response_is_captured` (5: a send, a Regenerate, a Retry; AGENTS.md, mix-ins, both; agent and plain), `test_the_message_after_a_crash_during_a_retry_or_regenerate_is_captured` (4: database copied while the provider holds the request, reopened before or after startup recovery), `test_the_message_after_send_without_capture_is_captured` (3), `test_which_last_calls_of_a_turn_the_next_send_may_re_record` (6 ledger states: killed, unknown, failed qualify; a call that bore a response, a reservation, a stopped call do not), `test_a_re_recorded_turn_carries_only_its_untraced_replies`, and the two reads' plans in `test_the_undo_and_the_turn_boundary_reads_use_their_indexes` (sqlite_stat1 absent). All red on dev a1e85a8fc9 (the three shapes on their assertions; negative controls as above), green here. *Mutations:* each red, then restored: the killed state, the failed state, a send's own first call on the plain path, the appended user row, a run that bore a response, the unknown/failed kinds swapped, the proof's untraced-reply branch, a failed turn with no untraced reply, the reply's role, a reply a call of the turn bore, binding read as an action's run, the witness flag, the empty reply not skipped, no fallback, the lifted refusal codes (three), the plan of the untraced-reply read. An own-turn guard was dropped: its mutation survived, and it cannot be reached (point 8 refuses a send's first call over its own turn's unresolved call before planning, and a failed own call leaves no reply to carry).
<!-- SECTION:NOTES:END -->
