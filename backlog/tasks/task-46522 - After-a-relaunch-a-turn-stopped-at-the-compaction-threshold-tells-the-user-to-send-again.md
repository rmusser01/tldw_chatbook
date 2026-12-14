---
id: TASK-46522
title: After a relaunch, a turn stopped at the compaction threshold tells the user to "send again"
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 15:03'
updated_date: '2026-12-14 03:00'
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
3. Root cause: the in-stream Ask copy is one string for every turn, but whether the stop leaves a recovery card depends on the turn's dispatch owner. Decide the copy where every in-stream block goes through, `_block_context_preflight`: a turn whose owner keeps its card (every owner except a live, unclaimed temporary turn, which the store retires) gets "Not sent: ... then <the card's Retry label>, or choose Send without compacting"; any other turn keeps "then send again". Share the store's "retires instead of keeping the card" condition with that decision (one predicate in `console_predispatch_block`).
4. Offer the hold's answer on the card (AC #2; ADR-052: Ask offers a decision before a summary call): a card whose turn stopped at the threshold presents "Send without compacting" beside its Retry, enabled exactly as the Retry is. Pressing it claims the card's Retry and sends with the hold's one-shot answer: the held request's resume through `_compaction_hold_answered`, a rebuilt Retry through `compaction_ask_bypassed`. No checkpoint edge changes (ADR-079).
5. Route the new action id in the Console's recovery handler. Keep the controller within its size budget.
6. Tests: the relaunch journey (compact then Retry response; Send without compacting, which a trimmed captured request needs Capture off for; Discard), the live card, the failed-probe composer send (card), a temporary chat's failed probe (no card, "send again"), and the agent wake (no card, "send again"). Negative controls for each. Update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The in-stream Ask stop (`ConsoleCompactionPreflight._apply_conversation_memory_preflight`, `console_context_compaction.py`, the `CompactionDecision.ASK` branch) had one copy for every turn that reaches it: "… then send again." Whether "send again" works depends on what the stop leaves behind, which the preflight cannot see. Every in-stream block goes through `ConsoleChatController._block_context_preflight`. There, a turn with a dispatch owner keeps its recovery card: a card's own Retry raises `ConsoleDispatchSettlementError` (TASK-33621.224), and on a first attempt the store fails a durable accepted turn closed (`_settle_owned_dispatch_terminal`), so the card follows. While a card is pending a new message is refused ("Finish or discard the pending response …"). The Ask hold's "Send without compacting" lives in controller memory (`_compaction_hold_answered`), so a relaunch, or a first attempt that spends it and then stops before dispatch, loses it, and the card offered no way to give it again.

**Measured on the base (1f43e1a5a6), before deciding the copy.**
- Relaunch (AC #1): the TASK-45922 plain-path chat answers each hold "Send without compacting" and stops at the trimmed-history card; the database is copied there (what a kill leaves) and reopened through `hydrate_console_session`. The card reads "Response accepted; waiting for dispatch." with Retry response / Discard. Retry response stops with "… then send again." and nothing goes out.
- The same on a live card (no relaunch): an answered send whose dispatch checkpoint cannot start (`_hold` pattern) spends the answer; its card's Retry response stops the same way.
- A composer send whose Ask probe failed (it fails open): accepted over the trigger, stopped in the stream, retained for recovery (blocker `dispatch_settlement`), a card, and the next message refused. Its "send again" was wrong too.
- An agent wake whose probe failed: its reply is marked Failed, no card, and the next message is held at the hold card. "Send again" is right there.
- A temporary chat never reaches this stop: it has no durable history, so the preflight returns before deciding.

**Fix.**
- `console_context_budget_copy`: the stop copy is a constant, `THRESHOLD_STOP_COPY` (unchanged words), and `threshold_card_copy(retry_label)` is the copy for a turn that keeps its card: "Not sent: this chat reached its compaction threshold. Run /compact or Compact now in Chat settings ▸ Context and memory (Ctrl+O), then Retry response, or choose Send without compacting." It names the card's own Retry label (Retry anyway on a delivery-unknown card). The preflight imports the constant lazily (the copy module is not in the UI-ready census).
- `console_predispatch_block.block_copy` (called where `_block_context_preflight` used to call `note_if_overflow_alert`): for the stop copy and a turn whose session's dispatch owner is this reply, it returns the card copy and notes the reply in a bounded in-memory record (`_HELD`, like the not-sent record). Any other turn keeps "send again".
- `presented_owner` adds **Send without compacting** after the card's Retry for a noted reply, enabled and disabled exactly as the Retry is (it is that Retry with the hold's answer). `claim_offered_action(..., without_compacting=True)` claims the card's Retry only when that action is offered, so no checkpoint edge changes (ADR-079: rotation at the press, `dispatch_started` at provider entry).
- `retry_dispatch_recovery(session_id, without_compacting=False)`: a held request's resume gets the answer through `_compaction_hold_answered` (the seam `resume_durable_postcommit` already reads once); a rebuilt Retry passes `compaction_ask_bypassed` to the stream. The Console's recovery handler routes the card's `send_uncompacted` action.
- AC #2 decision: offered rather than recorded as "why not". ADR-052 says Ask "offers a decision before a cost-bearing summary call", and the TASK-34350 owner ruling has the hold offer Send without compacting; this only puts that choice back where the hold card can no longer be shown. ADR-079's accepted card still offers Retry response and Discard with the same semantics; the added button is a Retry response (or Retry anyway) press carrying the hold's one-shot answer. Persisting the answer with the durable turn would need a storage field and would not help a send whose probe failed (it was never asked), so it was not done.
- Not changed: the result copy of a first-attempt stop is still "Accepted turn is retained for recovery." (the store's fail-closed error does not match the block copy); its run line and System row carry the new copy. A live (held-request) Retry's result is accepted with `BLOCKED`, so it raises no notice; its run line and System row carry the copy. Both as before.
- Size: the controller grows 3 lines, 29,243 -> 29,246 (row 29,247, unchanged). `console_context_compaction.py` shrinks 4,216 -> 4,215; its row is set to that measurement. No new module; the store is untouched.

**Tests** (real controller, gateway, request preparation and trace factory; only llama.cpp HTTP or the hosted handler is faked; card actions are pressed by their presented ids through `ConsolePromptQueueUIController.handle_primary_intent`):
- `Tests/Chat/test_console_trace_history_trim.py::test_a_recovery_retry_held_at_the_threshold_names_retry_and_offers_the_holds_answer`, 4 cases. Each asserts the card before the press (Retry response, Discard), then Retry response: the notice (relaunch), run line and System row are the card copy, nothing went out (no summary either), and the card offers Retry response, Send without compacting, Discard, all enabled. Then:
  - relaunch, compact: Compact now, then Retry response sends with the memory and is captured;
  - relaunch, send_uncompacted: the trimmed captured request is refused by the trace ("Not sent: trace capture could not start. …") and the card keeps its three actions; with Capture off for the next send, Send without compacting sends it with no summary and no memory, and the card settles;
  - relaunch, discard: nothing sent; the next message meets the hold card;
  - live, send_uncompacted: sent with no summary, captured, settled.
- `test_a_retry_anyway_held_at_the_threshold_names_retry_anyway`: hosted plain path under a 9,000-token budget, killed while the provider held the answered send (`dispatch_started`); Retry anyway stops with "… then Retry anyway, or choose Send without compacting."; Send without compacting sends once, captured.
- `test_a_send_whose_hold_probe_failed_stops_with_the_step_that_works[saved|temporary]`: the probe fails inside (`_provider_continuation_history_for_resolution` raises only for `_assess_context_compaction`). Saved: card copy, three actions, Send without compacting sends with no summary, captured. Temporary: 16 long sends trim past the window and never stop at the threshold (the premise `block_copy` relies on).
- `Tests/Chat/test_console_automatic_turn_compaction_hold.py::test_a_wake_stopped_in_the_stream_says_send_again_and_the_next_send_is_held`: the wake keeps "… then send again.", no card, and the next message is held.
- `Tests/UI/test_console_dispatch_recovery_reason_inline.py::test_send_without_compacting_is_painted_whole_beside_retry_at_80_columns` (added to `scripts/ui_pr_gate_census.txt`): on the real Console at 80x24 the three buttons are painted whole, every row and column, and the panel stays within 8 rows.

**Red first and negative controls** (each applied alone, run, product files restored from a saved patch and checked by hash; no run counted had "Operation not permitted"):
- Base product code (1f43e1a5a6), new tests only: 5 failed (the 4 journeys at "… then send again.", the saved failed-probe case), 10 passed (the wake and temporary guards, the 8 existing trim tests); the Retry anyway test fails at "… then send again."; the 80-column test cannot import the new copy (`ImportError`), so its button list is pinned red by NC10 below.
- NC1, no card copy chosen: the 4 journeys and the saved failed-probe case fail; the wake and temporary cases pass.
- NC2, card copy chosen without checking the owner: only the wake guard fails.
- NC3, Send without compacting not presented: the 4 journeys and the saved failed-probe case fail; NC10 (same) fails the 80-column test.
- NC4, the held request's answer not given: live and the saved failed-probe case fail. NC5, a rebuilt Retry's answer not given: the relaunch Send without compacting case and the Retry anyway test fail.
- NC6, the handler routes `send_uncompacted` without the answer: the three Send without compacting cases fail.
- NC7, a temporary chat made to stop at the threshold: the temporary case fails.
- NC8, the card's label hard-coded to Retry response: the Retry anyway test fails.
- NC9, button `min-width` 30 in the generated `css/widget_defaults_self.tcss`: the 80-column test fails (Discard painted 12 of 30 columns). The same edit in the class's `BUNDLED_CSS` changed nothing (lesson added).

**Verification (base 1f43e1a5a6, 2026-12-14; no counted run had "Operation not permitted").**
- The four changed test files at `-n 4`: 43 passed. The trim file's new tests repeated three times in one run (`--keep-duplicates`): all passed.
- Covering run at `-n 4`, 63 files that name the changed functions, action ids or copy (dispatch recovery and its relaunch and fix rounds, predispatch, compaction gate, hold and budget copy, prompt queue, retry capture, trace action calls, the recovery UI files): 3,233 passed, 36 failed, 2 skipped, 1 xfailed. The 5 files holding the 36 rerun on the base's product code: the same 36 fail (208 passed). They are 27 `RecoveryRequired: raw_source_selection_changed` (the scratch-profile config redirect) and timeouts or native-initialization failures in `test_console_chat_start.py`, `test_console_continuation_review_fixes.py`, `test_console_library_control_integration.py`, `test_console_composer_blink_wrap.py` and `test_console_send_diagnostic_flow.py`; none is attributable to this change.
- Size ratchets (`test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `test_library_modules_size_ratchet.py`, serial): 291 passed. `ruff check --select F` passes on every changed Python file; `Tests/lint/ruff_gate.py` exits 0; `ruff format --check` is clean on the trim file, the wake file and the new UI test (the UI file's other format findings are on dev too). `scripts/preflight.sh`: all derived-artifact checks pass.
- Lanes: the wake test joins `test_console_automatic_turn_compaction_hold.py` (admission lane 3, about 7.5 s more; the workflow's timing comment was not edited, workflows being out of scope). The trim file is in no named lane; it runs as the PR's own changed file and nightly. The UI test is in the PR gate census.
- Not done: `/verify` live (it needs the real profile and real sends). The mounted 80-column test pins the card.

**Lessons:** `lessons-testing-evidence.md` (measure what each caller's stop leaves before splitting copy) and an update to the first entry of `lessons-textual-ui-verification.md` (a CSS negative control must edit the sheet the app loads).

Files: `tldw_chatbook/Chat/console_context_budget_copy.py`, `tldw_chatbook/Chat/console_context_compaction.py`, `tldw_chatbook/Chat/console_predispatch_block.py`, `tldw_chatbook/Chat/console_chat_controller.py`, `tldw_chatbook/Chat/console_chat_models.py`, `tldw_chatbook/UI/Console_Modules/prompt_queue.py`, `Tests/Chat/test_console_trace_history_trim.py`, `Tests/Chat/test_console_automatic_turn_compaction_hold.py`, `Tests/UI/test_console_dispatch_recovery_reason_inline.py`, `Tests/Architecture/test_module_size_ratchet.py`, `scripts/ui_pr_gate_census.txt`, `Docs/User_Guide/console/chat-basics.md`, `Docs/User_Guide/console/context-and-rag.md`, `Docs/User_Guide/console/semantic-trace-capture.md`, `backlog/docs/lessons-testing-evidence.md`, `backlog/docs/lessons-textual-ui-verification.md`.
<!-- SECTION:NOTES:END -->
