---
id: TASK-48481
title: Let the user send a held agent result to Main
status: Done
created_date: 2026-12-24 12:00
dependencies:
- TASK-48450
assignee:
- '@claude'
labels:
- console
- agents
priority: medium
references:
- backlog/decisions/135-fleet-completion-delivery-and-crash-recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A wake that was blocked, or cut off by a restart, holds its results for review. The Paused notice asks the user to review View all runs, but nothing they do there delivers the results or ends the notice. A user who has fixed the cause, for example by approving a skill, has no way on. Found in the review of TASK-48450.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The user can send a held result to Main with one explicit action, and it is delivered at most once per action.
- [x] #2 The user can end the notice without sending the result.
- [x] #3 Nothing is sent again without such an action, also after a restart.
- [x] #4 If the earlier wake may have reached the model, the action says so first.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Design (approved by the user on 2026-12-24): `Docs/superpowers/specs/2026-12-24-send-held-agent-result-design.md`. Plan: `Docs/superpowers/plans/2026-12-24-send-held-agent-result.md`.

1. Ledger: list held results, prepare a user's send as a new attempt on a new chain, move the claims at acceptance, dismiss through the delivery stamp.
2. Wake coordinator: run that attempt through the existing delivery as the user's own action.
3. View all runs: mark held runs, warn, Send to Main and Dismiss; the notice points there.
4. Guide, ADR-135 amendment, tests and gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**View all runs** marks held results and offers **Send to Main** (or **Send again**, with a warning line, when an earlier try may have reached Main) and **Dismiss**. The Paused notice points there.

- A send is a new attempt on a new chain with its own allowance; the old attempt stays in review. The results' claims move to it only when it is accepted, so a send that never began frees nothing for automatic delivery.
- It runs through the existing wake delivery as the user's own action: the automatic-wake switch, the composer draft and the slot kept for manual work do not hold it back.
- "May have reached" is read from the attempt history and warns when unsure.
- Dismiss sets the delivery stamp. No schema change.
- Work a send starts keeps the origin of the results it carried: branch, recovery check and the ADR-137 chat-start ban.
- If the end of an accepted wake cannot be saved, the attempt now goes to review at once, not only at the next start.
- The two buttons have a row of their own instead of sharing the page buttons' row (design sketch), so none is cut off in a narrow window.

- A limit that cuts off a wake which had begun ("call limit", "reply limit") leaves its result held, so its notice now says "Open View all runs to send or dismiss". "Send a message to continue" freed nothing there. Limits that stop a wake before it starts keep the old notice.

Limits: goal and workflow results are left to their own controls; Temporary Chats are not covered; there is no choosing between results. With a provider that reports no token use, a sent result is held again as "usage unclear" although Main answered, as for every automatic wake (ADR-134).

Verified on `feat/send-held-agent-result` (base `fix/wake-delivery-gaps` at 1867340a14), 2026-12-24, in the real app with a scratch profile and a fake local model server: Send, Send again after its warning, nothing sent by itself after a restart, and Dismiss.

Tests: the new and touched tests, 472 architecture checks and preflight pass. These also fail on the base commit and were left alone: `test_automatic_runtime_owner.py` v17 to v18 migration (2), `test_console_chat_start.py` (5: shared allowance x2, generic provider stop, v2 initialization x2), `test_console_modal_dismissal.py` for the queue-agent modal (3), and `test_run_history_and_manual_send_leave_old_paused_chain_unchanged`. Under load, `test_a_settlement_past_the_grace_...` and `test_elapsed_limit_...` miss their short time limits on both.

New files: `DB/held_results.py`, `Chat/console_held_results.py`, `Tests/DB/test_held_results.py`, `Tests/Chat/test_console_held_results.py`. Changed: `Chat/console_fleet_wake.py`, `DB/automatic_work.py`, `DB/queued_run_storage.py`, `Agents/automatic_work_runtime.py`, `UI/Console_Modules/agent.py`, `Widgets/Console/console_agent_history_modal.py`, the Console styles, the user guide and ADR-135.
<!-- SECTION:NOTES:END -->
