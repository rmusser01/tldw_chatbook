---
id: TASK-48450
title: Keep a blocked wake's results undelivered
status: Done
created_date: 2026-12-23 17:50
dependencies:
- TASK-41283
assignee: []
labels:
- console
- agents
priority: high
references:
- backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a background agent finishes, an automatic turn takes its result to Main. That turn can be stopped after it was accepted but before any model call. Its results were still marked delivered, so Main never saw them and nothing tried again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A wake stopped between its acceptance and its own model call leaves its results undelivered and holds them for review, with its charge kept.
- [x] #2 The Console says why: "Paused: reply was blocked. Results saved."
- [x] #3 Results of the chat's other requests still arrive.
- [x] #4 A wake whose reply reached the model is still delivered exactly once.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a real gateway: a refused skill, a failed hook and an unsaved reply row, on the plain and the agent path.
2. Record on the attempt's context that the reply's own model call was admitted.
3. Settle an accepted attempt as delivered only with that record; otherwise use the existing review path with its own reason.
4. Make the fake gateways of the wake tests admit their call, as the real one does.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Settlement took "the submission returned" as proof of delivery. A blocked turn returns too, and its result value cannot tell the two apart: a context preflight stop reports `accepted=True`.

- `AutomaticWorkContext` now records the reply's own admitted call. `may_answer` marks the next call as the reply's, after the memory preflight, so a compaction summary does not count. `begin_call` is the one gate every physical call of an automatic turn passes.
- `_finish_attempt` completes the attempt only with that record. Otherwise it uses `review_wake` with the new reason `reply_not_started`.
- There is no way yet to send a held result to Main once the cause is gone (TASK-48481).
- A held chain is not retried by itself, as for the other review reasons. A call that was admitted and then failed at the provider still counts as delivered, as before.

Files: `Agents/automatic_work_runtime.py`, `Chat/console_queued_wake.py`, `Chat/console_fleet_wake.py`, `UI/Console_Modules/agent.py`, `Docs/User_Guide/console/agent-runs-and-tools.md`.

Checked: `Tests/Chat/test_automatic_wake_dispatch.py::test_a_wake_blocked_before_its_reply_keeps_its_results` (6 cases, now 8) failed before the change, each with `wake_delivered_at` set and no model call, and passes now. The wake suites pass apart from tests that fail the same way without this change (see the commit message). Fake gateways that answered a wake without the call gate now call `admit_model_call`.
<!-- SECTION:NOTES:END -->
