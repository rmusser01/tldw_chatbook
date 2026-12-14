---
id: TASK-46522
title: After a relaunch, a turn stopped at the compaction threshold tells the user to "send again"
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-13 15:03'
updated_date: '2026-12-14 04:10'
labels:
  - console
  - compaction
  - recovery
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-45922 round-3 review found this on 2026-12-13, on the plain path. A send answered "Send without compacting" at the Ask hold and then paused by trace capture (for example TASK-45922's trimmed-history card) loses that answer when the app restarts. The pause and the answer live in controller memory, and the relaunch rehydrates the turn as an accepted dispatch recovery. Its Retry response then stops at "Conversation context reached its compaction threshold. Run /compact or Compact now in Chat settings ▸ Context and memory (Ctrl+O), then send again."

That copy is wrong here in two ways:
- The step that works after compacting is Retry response. A new message is refused while the recovery is pending.
- A user who had declined compaction is not offered "Send without compacting" again, so compacting is the only way through.

This in-stream copy (`console_context_compaction.py`) is reached by turns that cannot show the hold card before commit: machine turns, a failed probe, and this recovery Retry. Composer sends get the hold card. Action resumes (Continue, Regenerate, Retry, Edit & resend, queued, Buddy) stop before commit through `refuse_turn_action` and get `ask_trigger_refusal_copy` ("Not {action}: …").
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a relaunch, a recovery Retry stopped at the compaction threshold names the step that works (compact, then Retry response) instead of "send again"
- [x] #2 The user can send that turn without compacting, as the Ask hold offers, or the notes record why not
- [x] #3 A test kills the app during the pause, rehydrates, and presses Retry response; it pins the copy and each offered action, and the other in-stream callers (machine turns, a failed probe) keep accurate copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce red first through the real controller, gateway and trace factory (only llama.cpp HTTP faked): the TASK-45922 plain-path chat answers each Ask hold "Send without compacting" until the trimmed-history pause; the database is copied there (what a kill leaves) and reopened through `hydrate_console_session`; Retry response is pressed through the Console's recovery handler. Also the live card (no relaunch) whose answer was spent by a start that failed. Base: both stop with "... then send again."
2. Measure the other in-stream callers on the base before deciding the copy: a composer send whose Ask probe failed, and an agent wake whose probe failed. Measured: the composer send is a durable accepted turn, so the stop fails closed and leaves a recovery card ("Finish or discard the pending response" refuses the next message), so its "send again" is wrong too; the wake's reply is marked Failed, no card, and the next message reaches the hold card, so "send again" is right there.
3. Root cause: the in-stream Ask copy is one string for every turn, but whether the stop leaves a recovery card depends on the turn's dispatch owner. Decide the copy where every in-stream block goes through, `_block_context_preflight`: a turn whose owner keeps its card (every owner except a live, unclaimed temporary turn, which the store retires) gets "Not sent: ... then <the card's Retry label>, or choose Send without compacting"; any other turn keeps "then send again". Share the store's "retires instead of keeping the card" condition with that decision (one predicate in `console_predispatch_block`). **Deviation:** not done. A temporary chat never reaches this stop (it has no durable history, so the preflight returns before deciding), so the decision uses "the turn has a dispatch owner" and a test pins the temporary-chat premise instead; the store is unchanged.
4. Offer the hold's answer on the card (AC #2; ADR-052: Ask offers a decision before a summary call): a card whose turn stopped at the threshold presents "Send without compacting" beside its Retry, enabled exactly as the Retry is. Pressing it claims the card's Retry and sends with the hold's one-shot answer: the held request's resume through `_compaction_hold_answered`, a rebuilt Retry through `compaction_ask_bypassed`. No checkpoint edge changes (ADR-079).
5. Route the new action id in the Console's recovery handler. Keep the controller within its size budget.
6. Tests: the relaunch journey (compact then Retry response; Send without compacting, which a trimmed captured request needs Capture off for; Discard), the live card, the failed-probe composer send (card), a temporary chat's failed probe (no card, "send again"), and the agent wake (no card, "send again"). Negative controls for each. Update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Open: ADR-079 action-set amendment pending owner decision.** ADR-079 lists an accepted card's actions as Retry response or Discard (Retry anyway or Discard once dispatch started); this task adds **Send without compacting** (**Send anyway without compacting** on a delivery-unknown card). Past changes to that list were owner-decision amendments, so the PR is a draft until the owner rules, and the task stays In Progress. The button is the card's own Retry press carrying the Ask hold's answer (ADR-052: Ask offers a decision before a summary call); no checkpoint edge changes.

**Cause.** The Ask stop after commit (`ConsoleCompactionPreflight._apply_conversation_memory_preflight`, the `CompactionDecision.ASK` branch) said "… then send again" for every turn. A turn with a dispatch owner keeps its recovery card (a card's own Retry raises to keep it; the store fails any other durable owner closed), and a new message is refused while that card is pending. The hold's "Send without compacting" lives only in controller memory, so a relaunch (or a first attempt that spends it and then fails to start) loses it, and the card offered no way to give it again.

Measured on the base before deciding: a relaunch at the trimmed-history pause, and a held request whose answer a failed dispatch start spent, both stopped with "send again"; a composer send whose hold probe failed (fails open) did too, and kept a card that refused the next message; an agent wake's reply was marked Failed with no card, and the next message reached the hold card, so "send again" is right for it; a temporary chat never reaches this stop.

**Fix.**
- The stop copy is `THRESHOLD_STOP_COPY` (`console_context_budget_copy`, same words). `console_predispatch_block.block_copy` returns `threshold_card_copy(retry, send)` for a turn whose session's dispatch owner is that reply: "Not sent: … then Retry response, or choose Send without compacting." (Retry anyway / Send anyway without compacting on a delivery-unknown card). `_block_context_preflight`'s body moved into that module (`block_context_preflight`); the controller forwards to it.
- The card a threshold stop restored offers the hold's answer after its Retry, enabled exactly as the Retry is. A press of that Retry ends the offer (shown disabled while in flight); only another threshold stop brings it back, so a card restored for any other reason (a trace refusal, a hook refusal, a press cancelled after its start) does not offer it. `claim_offered_action` refuses it when it is not offered and otherwise claims the card's Retry.
- The answer is one press's: a rebuilt Retry passes `compaction_ask_bypassed`; a held request's press marks its continuation (`held_without_compacting`), reset in the press's `finally`, so a press that ends before the resume reads it leaves nothing for the next press. The TASK-46520 put-back for a trace-call pause's resend is unchanged.
- The Console's recovery handler routes `send_uncompacted`. User Guide: `chat-basics.md`, `context-and-rag.md`, `semantic-trace-capture.md`.
- Size: controller 29,243 -> 29,246 (row 29,247); `console_context_compaction.py` 4,216 -> 4,215, row set to it.

**Tests** (real controller, gateway and trace factory; only provider HTTP or the hosted handler faked; card actions pressed by id through the Console's recovery handler):
- `Tests/Chat/test_console_trace_history_trim.py`:
  - the main journey (7 cases: relaunch at the trim pause × compact / send without compacting / discard; agent-path relaunch at a failed start; a held request × compact / send without compacting, on the plain and agent paths), pinning the copy, the run line, the System row, the card's actions before and after the stop, and what each action then does;
  - the offer refused before a stop (relaunch, held);
  - a press refused by hook admission leaves no answer behind;
  - Retry anyway with the warned label;
  - a failed composer probe (saved: card; temporary: never stops), patched at the probe's own reader.
- The wake keeps "send again" (`test_console_automatic_turn_compaction_hold.py`, patched at the wake probe's seam).
- UI (`test_console_dispatch_recovery_reason_inline.py`, in the PR gate census): the offer is disabled with the Retry's reason (unreconstructable, not sent, in flight), and the three buttons are painted whole at 80x24 on accepted and delivery-unknown cards, the transcript keeping two rows.

**Evidence** (2026-12-14, branch at ea8dce0014 on dev 5c38da67ab; no counted run had "Operation not permitted"):
- New and changed tests: 27 passed at head; on dev's product code 17 fail and 10 pass (the old trim tests, the temporary and wake guards).
- Negative controls, each alone, product restored and checked by hash: offer kept after a press (relaunch send and hook cases fail); the old per-turn answer at the press (hook case fails, 11 sent vs 10); unwarned label (Retry anyway and the delivery-unknown paint fail); offer gate on the Retry only (both refused cases fail); offer always enabled (the 3 disabled cases fail); no card copy (15 fail); card copy without the owner check (wake and Retry anyway fail); held press without the answer (held send cases and the failed probe fail); rebuilt press without it (relaunch send, agent relaunch and Retry anyway fail); the handler drops it (8 fail); the probe skips its reader (both probe cases fail at `probes`); `min-width: 30` in `css/widget_defaults_self.tcss` (both paint cases fail); a temporary chat forced to stop (the temporary case fails).
- Suites at `-n 4`: the changed test files, the reviewer's recovery and compaction suites (`Tests/UI/test_console_dispatch_recovery.py`, `Tests/Chat/test_console_dispatch_recovery.py`, `test_console_dispatch_queue_recovery.py`, `test_console_capacity_refusal_copy.py`, `test_console_compaction_ask_hold.py`, `test_console_compaction_hold_cardless_sends.py`, `test_console_automatic_turn_compaction_hold.py`, `Tests/UI/test_console_prompt_queue.py`), plus the dispatch-recovery relaunch and fix-round files, the compaction gate, hold turn actions and plain-path memory files: 433 passed, 0 failed.
- Size ratchets (serial): 293 passed. `ruff check --select F` passes on every changed Python file; `ruff_gate` exits 0; `ruff format --check` is clean on the new code. Preflight passes.
- Lanes: the wake test is in `test_console_automatic_turn_compaction_hold.py` (admission lane 3; its timing comment was not edited, workflows being out of scope); the trim file runs as the PR's changed file and nightly; the UI tests are in the PR gate census.

Files: `tldw_chatbook/Chat/console_context_budget_copy.py`, `console_context_compaction.py`, `console_predispatch_block.py`, `console_chat_controller.py`, `console_chat_models.py`, `tldw_chatbook/UI/Console_Modules/prompt_queue.py`, `Tests/Chat/test_console_trace_history_trim.py`, `Tests/Chat/test_console_automatic_turn_compaction_hold.py`, `Tests/UI/test_console_dispatch_recovery_reason_inline.py`, `Tests/Architecture/test_module_size_ratchet.py`, `scripts/ui_pr_gate_census.txt`, three User Guide pages, two lessons files.
<!-- SECTION:NOTES:END -->
