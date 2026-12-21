---
id: TASK-46522
title: After a relaunch, a turn stopped at the compaction threshold tells the user to "send again"
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 15:03'
updated_date: '2026-12-17 20:45'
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
**ADR-079: owner decision 2026-12-17, yes.** An accepted dispatch-recovery card whose turn stopped at the compaction threshold offers **Send without compacting** beside Retry response; on a delivery-unknown card the button is **Send anyway without compacting**. This amends ADR-079's action set (Retry response or Discard; Retry anyway or Discard once dispatch started): see its "Amended 2026-12-17 (owner decision, TASK-46522)" paragraph, indexed in `backlog/decisions/README.md`. The button is the card's own Retry press carrying the Ask hold's one-shot answer (ADR-052: Ask offers a decision before a summary call); no checkpoint edge changes.

**Cause.** The Ask stop after commit (`ConsoleCompactionPreflight._apply_conversation_memory_preflight`, the `CompactionDecision.ASK` branch) said "… then send again" for every turn. A turn with a dispatch owner keeps its recovery card, and a new message is refused while that card is pending. The hold's "Send without compacting" lives only in controller memory, so a relaunch (or a first attempt that spends it and then fails to start) loses it, and the card offered no way to give it again. Measured on the base: the relaunch, a held request whose start failed, and a saved composer send whose hold probe failed all stopped with "send again" and a card; an agent wake keeps no card, so "send again" is right for it; a temporary chat never reaches this stop.

**Fix.**
- `block_copy` (`console_predispatch_block`, where `_block_context_preflight`'s body now lives) gives a turn whose dispatch owner is that reply "Not sent: … then Retry response, or choose Send without compacting." ("… Retry anyway, or choose Send anyway without compacting." on a delivery-unknown card); any other turn keeps `THRESHOLD_STOP_COPY`.
- That card offers the hold's answer after its Retry, enabled exactly as the Retry is, until the turn's request reaches provider entry. Every recovery press goes out through a `ProviderEntryGate` (`reply=`), which ends the offer as its start begins and restores it if that start fails with an ordinary error (nothing went out; such a card can read delivery unknown and offer the warned button). A held continuation's own provider entry (`enter_provider_dispatch`) ends it too, which covers the trace card's ungated Retry capture and Send without capture: chosen over gating that start, which would add the gate's press fencing to an ordinary send's resume. A press refused before provider entry (trace, hook, rebuild, thinking or capture refusal) keeps the offer, so one press with Capture off sends a trimmed captured turn; a card that comes back after a request may have gone out does not offer it. Conservative cases where the offer ends though nothing went out: a gate's `then` (the Library record's arm) raising after its start, an ungated resend whose own write fails, an ungated agent-path resend whose agent run fails before its first provider call (its start runs before the agent worker exists, `console_agent_reply.py:621-626`), and a cancel landing before a held write commits (near-unreachable: the held drain absorbs a write cancel, and the rebuilt starts have no await).
- Display: a press of an offering card shows the offer disabled while the press waits; once the request reaches provider entry the button leaves the card while the reply streams (4a7cc36a69 (pre-rebase; now 378eb83593)'s message said it shows while in flight). Accepted as is: the card is about to settle, and the button's absence says the answer was used.
- The answer is one press's: a rebuilt Retry passes `compaction_ask_bypassed`; a held request's press marks its continuation (`held_without_compacting`), reset in the press's `finally`. The TASK-46520 put-back (a trace-call pause's Send without capture keeps the answer) is unchanged and now pinned.
- The Console's recovery handler routes `send_uncompacted`. User Guide: `chat-basics.md`, `context-and-rag.md`, `semantic-trace-capture.md`. Size: the held gate's closure moved to `console_retry_capture.held_entry_gate`, so the controller is 29,253 on dev 4b2bd65944 and on 8d2946c638 (dev's row 29,253, unchanged); `console_context_compaction.py` 4,214 (row lowered from dev's 4,217).

**Tests** (real controller, gateway and trace factory; only provider HTTP or the hosted handler faked; card actions pressed by id through the Console's recovery handler):
- `Tests/Chat/test_console_trace_history_trim.py`: the main journey (7 cases across relaunch at the trim pause, an agent-path relaunch, and a held request on both paths: compact then Retry, Send without compacting, Discard); the offer refused before a stop; a hook-refused press keeps the offer, resets its mark and leaves no answer; a press cancelled after its start committed ends the offer; a press whose start fails keeps it; Send without capture after a trace-refused Send without compacting sends uncompacted and ends the offer; Retry anyway with the warned label; a rebuilt press cancelled while the provider holds it leaves a delivery-unknown card without the offer; a failed composer probe (saved: card; temporary: never stops).
- `test_console_automatic_turn_compaction_hold.py`: the wake keeps "send again".
- `Tests/UI/test_console_dispatch_recovery_reason_inline.py` (PR gate census): the offer disabled with the Retry's reason; a Discard press shows it only on a card that offered it; three buttons painted whole at 80x24 on accepted and delivery-unknown cards.

**Evidence** (2026-12-14, code at 333ddec34a (pre-rebase; now c76271f859) on dev 5c38da67ab; no counted run had "Operation not permitted"):
- New and changed tests: 33 passed. On dev's product code (measured at 4a7cc36a69 (pre-rebase; now 378eb83593)'s test set) 22 fail and 10 pass (the old trim tests, the temporary and wake guards).
- Negative controls, each alone, product restored and checked by hash. Round 3: offer ended at the claim (4 fail: relaunch send, hook, start-fails, in-flight disabled); no end at provider entry (the cancelled-start case fails); no restore on a failed start (the start-fails case); no reset in the press's `finally` (the hook case, at `held_without_compacting`); no TASK-46520 put-back (the put-back case and the trim-pause setups); offer shown for any press in flight (the Discard not-offering case). Round 4: no end at a held continuation's provider entry (the trace-card delivery case, at `reply_id not in _HELD`); the gate does not end it (the rebuilt-cancel and start-fails cases); neither ends it (the held-cancel, trace-card and rebuilt-cancel cases); no restore on a failed start (the start-fails case). Earlier rounds' controls (copy decision, owner check, gate, warned label, disabled state, answer plumbing, probe seams, 80-column CSS in `css/widget_defaults_self.tcss`, temporary chat) each fail their tests and are unchanged.
- Suites at `-n 4`: the changed test files, the reviewer's recovery and compaction suites (`Tests/UI/test_console_dispatch_recovery.py`, `Tests/Chat/test_console_dispatch_recovery.py`, `test_console_dispatch_queue_recovery.py`, `test_console_capacity_refusal_copy.py`, `test_console_compaction_ask_hold.py`, `test_console_compaction_hold_cardless_sends.py`, `test_console_automatic_turn_compaction_hold.py`, `Tests/UI/test_console_prompt_queue.py`), `test_console_trace_action_calls.py`, the dispatch-recovery relaunch and fix-round files, the compaction gate, hold turn actions and plain-path memory files: 884 passed, 0 failed. Size ratchets (serial): 293 passed. `ruff check --select F` clean on every changed Python file; `ruff_gate` exits 0; preflight passes.
- Lanes: the wake test is in admission lane 3 (its timing comment was not edited, workflows being out of scope); the trim file runs as the PR's changed file and nightly; the UI tests are in the PR gate census.

**Rebase (2026-12-17)** onto dev 4b2bd65944 from 5c38da67ab (710 dev commits), by `git rebase`; nothing merged in. One conflict, in `console_chat_controller.py` while replaying 2203d2e727 (pre-rebase; now 4fda1cc4e3) (the held press's `held_without_compacting`): dev had added a fresh dispatch attempt for a retried reasoning prefill (`context`, `retry`, `_execution_context_with_attempt`) just above the `answered` line. Both kept: dev's lines first, then this branch's `answered = ... or continuation.held_without_compacting`. Everything else merged clean. `_block_context_preflight`'s body, the held start and `retry_dispatch_recovery` are unchanged on dev since 5c38da67ab, so the moved body and the moved gate lose none of dev's code. Fixed after the rebase: the three census node ids moved to the census tail under a TASK-46522 note, and `MINIMUM_FILES` goes from dev's 3,230 to 3,233 (dev's floor plus these three; without it Tests/CI's `test_removing_an_older_noncritical_member_fails_current_floor` fails, because the floor must equal the entry count). `console_context_compaction.py` measures 4,214 (dev 4,215), so its row goes from 4,217 to 4,214. The controller measures 29,253, which is dev's row.

**Re-verified after the rebase** (2026-12-17, on dev 4b2bd65944; every run through the scratch-profile runner with `RUN_NO_CONFIG_PATH=1`; other sessions kept the machine at load 60-150; no run had "Operation not permitted"):
- The suite set above at `-n 4`: 906 passed, 0 failed (JUnit: 906 tests). That is 22 files: both `test_console_prompt_queue.py` files, and the Chat and UI dispatch-recovery fix-round files. The 884 above cannot be rebuilt from the names given, and dev added no test function to any of these files.
- Negative control for the one product line the conflict touched: with `or continuation.held_without_compacting` removed, in a scratch worktree, the trim and reason-inline files give 6 failed and 35 passed. The six are the held-plain and held-agent Send without compacting journeys, the cancelled-after-start case, the start-fails case, Send without capture after a refused Send without compacting, and the saved failed-probe send. The file was restored with `git checkout --` (hash matched), and the worktree was clean and then removed.
- Tests/CI at `-n 4`: 2,493 passed, 3 skipped, and 1 failed (the floor test above). After the floor change, the census checker and lane-duration files gave 177 passed, and the six other Tests/CI files that read the floor gave 867 passed.
- Tests/Architecture, serially: 1,609 passed, 5 skipped, 11 failed. One is dev's `studio_pending` owner-inventory red (`test_every_persistence_source_symbol_has_reviewed_owner_row`, fixed by PR #4263). The other ten are `test_persistent_diagnostic_inventory.py` tests that hit the 300 s timeout under the load. Run again alone with `--timeout=1800`, they gave 10 passed; the slowest took 624 s and 469 s.
- `ruff check --select F` is clean on the 12 changed Python files (the census checker included); `Tests/lint/ruff_gate.py` exits 0; preflight (`PYTHON=python3.12`) passes all derived-artifact checks, among them the census at 3,233 entries against a floor of 3,233.

**Second and third rebases (2026-12-17/18)**, onto dev 8d2946c638 and then 55bb23c284, by `git rebase`. Nothing was merged in. The only conflicts were the UI census list and its floor:
- the three node ids stay at the census tail;
- the floor is dev's plus 3: 3,252 + 3 = 3,255 on 8d2946c638, and 3,253 + 3 = 3,256 on 55bb23c284.

Dev did not touch `console_chat_controller.py`, `console_context_compaction.py`, `console_retry_capture.py` or `console_predispatch_block.py` in either range. `git range-diff` shows every product and test commit as identical (review round 5). The size rows still match: the controller 29,253 and compaction 4,214.

**Re-verified on 8d2946c638** (head b7bcd20d7f; scratch-profile runner, `RUN_NO_CONFIG_PATH=1`; machine load 50-100):
- Preflight passes, and the census is 3,255 against a floor of 3,255.
- The PR's light targets: 16 passed.
- The three changed test files plus the dispatch-recovery and prompt-queue files at `-n 4`: 408 passed and 1 failed. The failure was `test_retry_cancel_settlement_failure_retains_exact_preterminal_owner`, whose 1 s `wait_for` timed out under load.
- Tests/CI: 2,496 passed.
- `ruff_gate.py`: RATCHET OK.
- Serial Tests/Architecture: 1,611 passed, with 8 failures and 2 errors, all 300 s pytest-timeouts in a 2 h 40 min run. The files were the framework-armed-clock inventory, the console-controller self-attributes test, the container-clear guard and the persistent diagnostic inventory.
- Run again with `--timeout=1800`, those four Architecture files and the settlement test gave 141 passed and 2 skipped.
- Review round 5 also ran the census checker (OK at 3,255) and the negative control again: with `or continuation.held_without_compacting` removed, exactly the six named tests fail.

**Re-verified on 55bb23c284** (head 2d6b25dad8; same runner, `--timeout=1800`):
- Preflight passes, and the census is 3,256 against a floor of 3,256.
- The changed test files plus the size ratchet and census checker tests, at `-n 4` under machine load ~40: 353 passed and 8 failed. Five failures were in the compaction-hold file (TASK-47544). The other three were `held-*` rows of `test_a_recovery_retry_held_at_the_threshold_names_retry_and_offers_the_holds_answer`, two of them `send_uncompacted`. The errors were a 1 s wait, a helper cleanup and "Couldn't save the prepared turn".
- Those 8 run serially: 8 passed.

**Fourth and fifth rebases (2026-12-18)**, onto dev 8be92076be and then 9408f19d0d. Only the census floor conflicted; the branch's own patch is unchanged (same patch-id), and the census is dev's plus these three nodes: 3,327 + 3 = 3,330.
- On 8be92076be: preflight passes, `Tests/CI` gives 2,496 passed, and the changed test files plus the size ratchet give 270 passed with 1 failure. That failure was dev's `local_tool_provider.py` ratchet red, fixed by #4277 (TASK-47547).
- On 9408f19d0d: the size ratchet file gives 217 passed.

**Sixth rebase (2026-12-20)**, onto dev 242c0515a8 (past #4151's Lab change and #4261), by `git rebase`; nothing merged in. Only the census floor conflicted; the census is dev's plus these three nodes: 3,334 + 3 = 3,337.
- Preflight and `ruff --select F` pass; `Tests/CI` gives 2,510 passed.
- The changed test files plus the size ratchet give 269 passed, 2 failed. Both failures are dev's own red rows (`Model_Artifacts/service.py` and `llm_screen.py`, grown on #4151), fixed by #4302 (TASK-47951).
- The perf ratchets pass; the pre-import payload measures 547 modules and 422,894 LOC, the same as dev, so no re-pin.

**Seventh and eighth rebases (2026-12-20)**, onto dev d926f130a7 (#4140) and then e01a0c4de7 (#4303), by `git rebase`; nothing merged in. Only the census floor conflicted, on the first: #4140 raised dev's floor to 3,335, so this branch's is 3,335 + 3 = 3,338.
- Verified on d926f130a7: preflight and `ruff --select F` pass; `Tests/CI` gives 2,510 passed; the changed test files plus the size ratchet give 275 passed. #4140 raised the two size rows that were red, so nothing in that set fails now.
- The perf ratchets pass, with the pre-import payload at 545 modules and 422,578 LOC (limit 559 / 428,555).
- #4303 changed no file this branch touches; the census checker passes on e01a0c4de7.

**Review round 5** (on b7bcd20d7f) found the conflict fix and the census clean. It raised 2 Minors and 5 Nits, all fixed in the fix commits (aff6522041, f473d6fa78):
- this record of the later rebases;
- ADR-079 scopes the offer coming back to a card press's gated start, and names the conservative early ends;
- the TASK-46520 trace put-back;
- the size-row comment;
- the pre-rebase hashes are labelled;
- the ADR index row lists all of ADR-079's amendments;
- the compaction-hold test file's sensitivity to load is filed as TASK-47544. It predates this task: dev alone failed 3 of 12 serial runs.

Files: `tldw_chatbook/Chat/console_context_budget_copy.py`, `console_context_compaction.py`, `console_predispatch_block.py`, `console_retry_capture.py`, `console_chat_controller.py`, `console_chat_models.py`, `tldw_chatbook/UI/Console_Modules/prompt_queue.py`, the three test files above, `Tests/Architecture/test_module_size_ratchet.py`, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`, three User Guide pages, two lessons files, ADR-079 and `backlog/decisions/README.md`.
<!-- SECTION:NOTES:END -->
