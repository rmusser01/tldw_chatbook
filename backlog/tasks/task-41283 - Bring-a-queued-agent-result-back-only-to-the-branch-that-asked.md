---
id: TASK-41283
title: Bring a queued agent result back only to the branch that asked
status: Done
assignee:
  - '@claude'
created_date: '2026-12-23 02:50'
updated_date: '2026-12-23 12:41'
labels:
  - console
  - agents
dependencies:
  - TASK-41282
priority: high
references:
  - backlog/decisions/137-queued-console-agent-delegation.md
  - Docs/superpowers/plans/2026-11-07-queued-subagent-delegation.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A finished background agent wakes the main model with its result. For a queued request that must happen once, only after the result is confirmed, and only while the chat still shows the branch the request belongs to.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A confirmed result wakes its chat once. An agent that is known never to have started reports that once. An unconfirmed end wakes nothing.
- [x] #2 On another branch the result stays visible and undelivered, without repeated attempts and without holding up newer results. Returning to its branch allows one delivery.
- [x] #3 A branch change, rewind or delete during a wake either prevents the wake before it is charged, or leaves it for review with its charge kept and no model call.
- [x] #4 Results and progress from agents that a queued wake starts follow the same branch rule. A wake can read only the reports it was accepted for.
- [x] #5 Work that began with a queued request cannot start a new chat by itself. Drafting one with the usual confirmation still works.
- [x] #6 Ordinary agent results behave as before.
<!-- AC:END -->

## Implementation Plan

1. Let a settled queued run count as a deliverable result in the pending reads and the wake claim; an unconfirmed end stays out.
2. Read, per result or report, which messages must be on screen: the queued request, plus the reply of any wake that started the agent.
3. Hold off-branch results without retrying them, and check again when the chat's active path changes.
4. Give each queued wake one branch guard: checked before the claim, before and after acceptance, before its rows are written and at its first model call. A change before acceptance refunds; after it, the attempt goes to review with its charge.
5. Limit the wake's report reader to the reports it was accepted for.
6. Cover each with tests, including one real run from the queue to the wake; confirm new_chat start is refused and draft still works.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A finished queued agent now wakes its chat like any other background agent, but only on the branch that asked.

- **What counts as finished.** The pending reads and the wake claim accept a queued run once its end is confirmed (`queued_settled_at`). An unconfirmed end stays out. An agent known never to have started reports that once.
- **Which branch.** `AgentRunsDB.queued_wake_sources` names the messages a result belongs under: the queued request, plus the reply of every wake between it and the agent. If they are not all on screen, `console_fleet_wake` sets the result aside without a retry or a charge and goes on with newer ones. The store reports active-path changes, and that is what brings a held result back.
- **A change during a wake.** `QueuedWakeSource` is a one-way guard shared by the wake, the controller and the provider call. Leaving before acceptance frees the claim. Leaving after it, up to the first model call, moves the attempt and its chain to `review_required` with the charge kept, no model call and no row on the branch now shown. Once the model has been called, the reply belongs to the branch it began on and counts as delivered.
- **Reports.** A queued wake's message reader sees only the reports it was accepted for.
- **New chats.** Starting one from queued work was already refused; `test_queued_lineage_refuses_new_chat_start_before_approval` covers it.

Deviation from the plan: no commit token inside the acceptance transaction. The guard remembers that the branch was left, so the checks around the transaction and at the model call give the result the criterion asks for with less machinery.

Fixed after an independent review:
- A wake that failed kept its attempt open, so the chat's next result was refused and its own chain paused. The attempt now goes to review with its chain, and a busy chat only delays a claim. Both apply to ordinary agents too.
- A compaction summary counted as the reply's model call, so leaving the branch during it marked the result delivered unread. Only the reply's own call counts now.
- A refused rewind ended a running wake, because the chat was briefly shown empty. The rewind is saved before it is shown.
- An error raised by the agent loop could be written on the branch now shown.
- A result whose branch cannot be named was held silently. It now shows the "could not be restored" notice.

Not in this change: finding results after a restart (TASK-41284) and private results in a Temporary Chat (TASK-41285).

Checks (2026-12-23, `feat/queued-delegation`, merge base ea7c6ad61f):
- 33 tests in `Tests/Chat/test_console_queued_wake.py`, both reply paths on the real gateway, and one run from the queue to the wake in `test_console_queued_dispatch_controls.py`. 20 of the first 21 were seen failing first; the other is the ordinary-result control.
- The wake, wake budget, progress, code-review and ledger suites pass, except three `test_console_fleet_wake_safety.py` tests that fail the same way on unmodified code (gated tool card, deferral behind a card, second wake during an approval).
- In the running app, on a sandboxed scratch profile with a stand-in model: a result that arrived on another branch was held for 8 seconds with no attempt, was delivered once on return, and used one generation and one model call. A stand-in that reports no token usage stops the chain for review (`usage_unknown`), as for any automatic wake.

Second independent review (2026-12-23), fixed:
- A wake that failed before it was accepted kept its attempt open, which refused every other result in the chat once a second. Such an attempt is now aborted, and an attempt no delivery could settle is settled by the chat's next delivery (`release_leftover_wakes`). Four failing cases in `test_console_queued_wake.py`, and the same failure forced in the running app: the next result arrived on its first claim.

Known, and the same on unmodified `dev`: a wake accepted and then blocked before any model call marks its result delivered, and trace capture refuses the message after some wakes.
<!-- SECTION:NOTES:END -->
