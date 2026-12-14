---
id: TASK-45922
title: Check whether a traced Console send that drops its oldest message is refused
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 13:24'
updated_date: '2026-12-13 12:40'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - console
dependencies:
  - TASK-45920
priority: medium
references:
  - Tests/Benchmarks/test_console_trace_growth.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45920 (2026-12-11), not yet verified. Since 0077b872f1 (2026-09-16), request preparation budgets a model with no listed context window against the application fallback window (32,000 tokens since ee8d2b22f0). A long conversation then drops its oldest message from the prepared request. With trace capture on, the trace planner refuses that front drop as `unsupported_surface_change` (ADR-337 decision 17). That is how the trace growth gate went red at turn 104. If an ordinary user can reach this state outside compaction (a long chat with an unlisted model and tracing on), their send may be refused instead of going through with a trimmed history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The notes say, with a reproduction, whether a user can reach a refused send this way, and which product setting and conversation length do it
- [x] #2 If a user can reach it, the send is no longer refused for an ordinary history trim, or it explains to the user what to do; a test reproduces the old refusal and passes after the change
- [ ] #3 If a user cannot reach it, the notes name the guard that prevents it and a test pins that guard
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the path in code: capture default (`[console] exchange_capture`), which models resolve to a fallback window (`resolve_context_window`), the budget (`prepare_chat_request` -> `resolve_request_capacity`), the trim (`prepare_provider_request`'s safety window), the compaction preflight that can let an over-trigger send through (Off, Ask answered "Send without compacting"), the trace planner's refusal, and the card that renders it.
2. Reproduce through the real controller, agent bridge, gateway, request preparation and trace factory (only provider HTTP faked): a long chat with Capture On, on the plain provider path and in a character chat with the agent runtime on, under compaction Off and under Ask answered "Send without compacting"; record the turn it stops at, the copy, and what each card action and Compact now do.
3. If reachable, decide the fix against ADR-337. Admitting the front drop in the planner is a new admitted surface change (the 2026-11-26 amendment keeps "dropping a leading row that is not the rendered-system slot" refused), so it needs the owner. Without it: carry the trim (a content-free count) from the refused reservation to the paused send, and make the card and run copy name the cause and the remedy (Send without capture; /compact before the next message), with Send without capture as the primary action.
4. Test red first on dev: the controller journey asserts the named cause, the copy, that Retry stops again, that Send without capture sends, and that the message after /compact is captured; a mounted-card test asserts the rendered copy and the primary action. Negative controls: an untrimmed refusal keeps the generic copy; reverting the gateway line turns the journey red.
5. Update the User Guide (semantic-trace-capture.md), run changed tests and the touched directories at -n 4, ruff, ruff_gate, preflight; record findings and the owner question in the notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Verdict: reachable.** A long chat with Capture on (the default), on the plain provider path, stops at "Trace capture blocked" once it outgrows the model's context window. It needs compaction Off (Chat settings ▸ Context and memory), or the default Ask policy answered **Send without compacting** at the hold. On dev the plain path's captured request also ignored the compaction memory (TASK-46519), so a compacted chat reached the card too. In this branch it carries the memory: Automatic and Ask's Compact and send were measured keeping the chat under the window (`Tests/Chat/test_console_trace_plain_path_memory.py`). So only Off and Send without compacting still reach the card. The plain path is every character chat (`force_plain`, `assistant_kind == "character"`, even with the agent runtime on), a one-time `/prefill` send, and any chat with `[console] agent_runtime = false`. Per the review, a chat with a pinned prefill stops earlier, at its second message on `surface_prefix_mismatch` (TASK-42583), so it never reaches this card. With ~2,400-token messages and a 32,000-token window, the 13th message stops (its request dropped the 2 oldest messages). Every later message stops at the same card until the chat is compacted or Capture is turned off for it. Known gaps (TASK-46521): compaction does not yet reach a captured plain-path request whose memory has images (a visual memory), or that starts with several system rows or a saved-revision system row. Such a chat can still reach the card after compacting.

**The path, end to end (dev 4473443786).**
- Capture: `[console] exchange_capture = true` (default_config.toml), so saved chats capture by default.
- Window: `resolve_context_window` gives the 32,000-token "application fallback" (unverified) to any model with no catalog, table, or server window. That includes the shipped default `[chat_defaults]` model OpenAI `gpt-5.6-terra`, `gpt-5-mini`, `deepseek-chat` and `openrouter/openai/gpt-5.6-terra`. Unlisted Google models get 30,720 and unlisted Anthropic models get 200,000 (provider fallbacks). A listed window only moves the point: once any chat outgrows its window, the same thing happens.
- Budget: `prepare_chat_request` takes `resolution.context_window or resolve_context_window(...)`; `resolve_request_capacity` sets the input ceiling to the window minus the reply reservation (capped for an estimated window) and the safety margin.
- Trim: `prepare_provider_request` (with `apply_safety_window`, the default for dispatch) drops whole oldest compactable units. The plain path then appends the transcript note "Earlier messages were trimmed to fit the model's context window (N dropped)."
- Compaction preflight (`decide_compaction`): Off never compacts. Ask (default) holds a send at 80% of the budget; **Send without compacting** lets it through. Either way the request reaches the safety window.
- Planner: the rewritten tail is admitted only when the oldest kept row hangs off the last retained saved row, an active memory boundary, or the root (ADR-337, 2026-10-27 amendment). The 2026-11-26 amendment keeps "dropping a leading row that is not the rendered-system slot" refused. A front drop has no anchor, so it is refused as `count_or_span` (prefix 0, or 1 with a leading system row). The gateway turns `TraceSurfaceChangeRefused` into `TraceCallPersistenceError(not_established)`, and the controller pauses the send as `TRACE_CALL`.
- What the user saw: the run line "Trace capture could not start. Retry, Send without capture, or Cancel." and the card "Trace capture blocked / Problem: Trace capture could not be saved. / Impact: The provider was not contacted." Retry capture stops at the same card. Send without capture sends this message (compaction Off), and the next message stops again.
- Agent path (no character, runtime on): since TASK-34100.5.3 the first-request planner plans within the gateway's ceiling. `resolve_for_send` always attaches a window, so the run fails first with "Agent run failed: first request exceeds model context budget.", whether or not capture is on. In a probe (hosted OpenAI, 32,000 fallback, compaction Off and Ask), no trimmed request reached the trace. A harness that leaves `resolution.context_window` unset (as TASK-45920's did) skips that planner check and does reach the trace refusal.

**Fix (AC #2, the "tells the user" branch).** Admitting the front drop needs an ADR-337 amendment (owner decision, below), so the refusal stays. The card and run line now name the cause and what to do:
- `TraceCallPersistenceError.history_trimmed` is a content-free count. The gateway sets it from the prepared request's `dropped_messages` through `console_trace_errors.trimmed_history`, and only for a front drop. The planner's refusal kind and matched prefix now reach the gateway (`record_refusal` returns its error; the runtime passes `kind`/`prefix` to `TraceSurfaceChangeRefused`). The refusal must be `count_or_span`, with nothing matched past the request's leading system and memory rows on a `distinct_roles` wire (0 on a single-preamble wire). Any other refusal, even of a trimmed request, keeps the generic card.
- `provider_contact_for_pause(..., failure=exc)` keeps it on the paused send's `TraceCallProviderContact`. A Retry re-raises with the first failure as its boundary, so the count is read there too.
- `trace_call_pause_copy` gives the run line "Trace capture cannot record a chat trimmed to fit the model's context window. Send without capture; to keep capturing, run /compact before your next message." It no longer offers the Capture toggle for this send: the paused send's capture mode is frozen, so the toggle would not release it. The generic run line is one constant, `TRACE_CALL_PAUSE_COPY`, shared with the ephemeral pause site.
- The card's Problem is "Earlier messages were left out to fit the model's context window (N dropped), and trace capture cannot record a request that drops history it already recorded." Its Impact is "The provider was not contacted. Later messages stop here too until the chat is compacted. Choose Send without capture for this one. To keep capturing, run /compact (or Compact now in Chat settings ▸ Context and memory, Ctrl+O) before your next message; to keep sending without a trace, turn Capture off for this chat." This copy now sits in the UI module (`_trace_call_copy`) with the rest of the card's copy; the run line stays in `Chat/console_trace_call_recovery.py`, because the controller writes it. **Send without capture** is the primary action, since Retry cannot succeed.
- `/compact` is offered because TASK-46519 (this branch) makes the next captured message carry the memory. This is pinned for the plain path, and the Capture-off route for later messages is pinned for a character chat.
- The controller's line count is unchanged (29,247), and the trace service stays at its 7,191 budget. The gateway grows by 2 lines (the attribution moved to `console_trace_errors`), and its size-ratchet row is set to the exact count, 8,471 -> 8,473; the first commit had raised it to 8,476.

**Tests.**
- `Tests/Chat/test_console_trace_history_trim.py` runs the real controller, agent bridge, gateway, request preparation and trace factory; only provider HTTP is faked. It pins the 32,000 fallback premise. Its params are: plain path with compaction Off; character chat with the agent runtime on and compaction Off; character chat on Ask answered "Send without compacting". Each sends ~2,400-token messages until the refusal. It asserts the planner refusal (`unsupported_surface_change`), exactly one trim note, the `TRACE_CALL` pause, the run line, the recorded count, and the card's Problem and Impact. For Off it also asserts that Retry stops at the same card without contacting the provider, that Send without capture sends with no new trace call, that the next message stops again with the same copy, and that with Capture off for the chat the next message is sent.
- `Tests/UI/test_trace_call_card_provider_contact.py::test_a_trimmed_history_names_the_trim_and_leads_with_send_without_capture[0|3]` mounts the card. It asserts the title, Problem, Impact and button variants; `[0]` is the untrimmed control.
- Negative controls: (A) all five new tests, in their final form, fail on dev's product code: the three journeys at the run line ("Trace capture could not start..."), and the card params cannot construct the new field. (B) With only the gateway's `history_trimmed` line reverted, the three journeys fail at the run line and the card tests pass. (C) With only the card's trimmed branch reverted, `[3]` fails on the Problem line and `[0]` passes.

**Findings outside the first change (pre-existing on dev 4473443786), filed and fixed in this branch.**
- **F1 → TASK-46519 (Done).** A captured plain-path request ignored the compaction memory: `_run_direct_provider_reply` dispatched the request frozen at commit. After Compact now, capture on sent 7 -> 9 rows with no memory row; capture off sent 7 -> 4; the agent path sent 8 -> 4. The review measured Ask's Compact and send and Automatic doing the same (summary paid, no memory row, message 13 at the trim card). Fixed by `with_conversation_memory`; see TASK-46519.
- **F2 → TASK-46520 (Done).** After Ask's Send without compacting and a trace refusal, Send without capture stopped at the compaction threshold with "Accepted turn is retained for recovery." (blocker `dispatch_settlement`). The next message was refused with "Finish or discard the pending response…". The trace pause now keeps the hold's answer for the resend; see TASK-46520.

**Owner decision: should a captured send record a safety-window trim?**
- (a) Admit it with an ADR-337 amendment. Record the dropped leading history rows as a removal (the existing content-free removal marker, one contiguous range after the leading slot, chained past 256), proved by the prepared request's `dropped_units` with every kept row matching, and rechecked at binding. Then append the turn. Each send removes only what it drops, so decision 17's per-call bound holds. Captured trimmed chats keep capturing, and the trace shows what was sent. This reverses the 2026-11-26 amendment's "still refused: dropping a leading row that is not the rendered-system slot".
- (b) Keep the refusal and explain it (this change). Each later message costs a click until Capture is turned off for the chat.
- (c) Fix F1 first (done in this branch). Ask (the default) and Automatic now keep captured plain-path chats under the window. The refusal remains for Off and Send without compacting, and the card recommends `/compact`.
- Recommendation: with (c) done, decide whether (a) is still wanted. Only users who chose Off, or who declined compaction at the hold, still reach the card.

**AC #3** does not apply, because the state is reachable. It is left unticked, so the task stays In Progress for the coordinator to close.

**Verification (2026-12-13, base dev 4473443786, fix commit 9f136580f5).** macOS refused `~/Documents` access on and off all session. Every run that hit it was rerun, and failures caused by it (`PermissionError`) are not counted as results.
- New and changed tests at `-n 4`: `test_console_trace_history_trim.py`, `test_trace_call_card_provider_contact.py` and `Tests/Architecture/test_module_size_ratchet.py`, 230 passed.
- `ruff check --select F` on every changed file passes. Plain `ruff check` reports the same 11 findings on HEAD and on these files' dev versions, all on untouched lines. `Tests/lint/ruff_gate.py` exits 0; `ruff format --check` is clean on the new and edited test files and on the two small modules.
- `scripts/preflight.sh`: all derived-artifact checks pass (a clean run after 11 retries that hit access refusals).
- UI files that render or drive the trace card, at `-n 4`: 32 files, plus the Architecture files that name changed modules (`test_module_size_ratchet.py`, `test_persistent_diagnostic_inventory.py`). Result: 763 passed, 26 failed. The 26 rerun on dev product code and on head gave the same 25 failures and 1 pass on both, and the same again with `RUN_NO_CONFIG_PATH=1` (CI-style). The failures are `RecoveryRequired: raw_source_selection_changed`, "Durable continuation host target is unavailable" and timeouts.
- `Tests/Chat` at `-n 4` on head: 24,854 passed, 509 failed, 29 errors, 148 skipped (2 h 20 min). Most failures are `raw_source_selection_changed` (the scratch-profile config redirect), access refusals and 600 s timeouts. The 538 failing or erroring nodes, rerun on dev product code, gave 449 failed, 2 errors and 89 passed. The 101 nodes that failed on head but not in that dev rerun, rerun on head, gave 86 passed and 15 failed; those 15 also fail on dev when run as the same set. No failure is attributable to this change.
- Not run: the whole of `Tests/UI` (1,813 files). The covering set above is every UI file that names the card, its controls, its copy or the recovery module.
- Not done: `/verify` live. It launches the app on the real `~/.config/tldw_cli` profile, and reaching this card means sending chat messages; both are outside this task's rules. The mounted-card test pins the rendered copy instead.

**Labelling (owner-visible, unchanged).** The trace shows a captured plain-path chat's memory as part of the leading system row, a `RENDERED_SYSTEM` value, not as a `CONVERSATION_MEMORY` row. The agent path already does this for every captured compacted request. A separate memory row is what the planner refuses on a `distinct_roles` wire (TASK-46519). Showing the memory under its own label would need a planner or reader change; that is the owner's call.

**Review round 1 (2026-12-13; commits fcf0952672 and 13068f99cc).** An independent review of 83cb4ad7c1 found two Important issues, three Minor ones and some nits. All are fixed in this branch.
- **Important 1 → TASK-46519**: a compacted captured plain-path chat now carries its memory, including a range memory.
- **Important 2 → TASK-46520**: Send without capture after "Send without compacting" now sends.
- **Minor 3**: run line reworded, above.
- **Minor 4**: the refusal kind and prefix pass through, and only a front drop is attributed.
- **Minor 5**: the test turns Capture off through `controller.replace_conversation_trace_privacy`, the UI path.
- **Nits**: the User Guide now has per-provider fallback windows, `/prefill`, the pinned-prefill note and the post-fix behaviour. `request.dropped_messages` is read directly. There is one generic run-line constant, and the card copy is in the UI module. The interrupted run's `chatn_head.log`, `tt-chatn-head` temp folder and decoy HOME were removed.

Tests this round:
- `test_console_trace_history_trim.py` journeys:
  - plain path, Off: Retry stops; Send without capture sends; the next message stops; `/compact`, then the next message is captured.
  - character, Off: Retry stops; Send without capture sends; the next message stops; then Capture off for the chat (through `controller.replace_conversation_trace_privacy`), and the next message is sent with no call. Only this case turns Capture off; the plain-path case uses `/compact`.
  - character, Ask: Send without capture sends; the next message is held at compaction; Compact and send is captured.
- `test_only_a_front_drop_refusal_of_a_trimmed_request_names_the_trim` (5 cases): front drop, deeper change, `sequence_gap`, no kind, another refusal.
- The card test's expected Impact is updated.
- `test_console_trace_plain_path_memory.py`, 4 cases: llama.cpp with Ask's Compact and send; llama.cpp Automatic; hosted Automatic; Summarize from here (range).

Negative controls (each applied alone, run, restored from HEAD, tree verified clean; no run had "Operation not permitted"):
- C1, no memory projection: the 3 compaction cases and the 2 compacting journeys fail.
- C2, no answer put-back: the Ask journey fails with "Accepted turn is retained for recovery." (`dispatch_settlement`).
- C3, attribution by type only: deeper change, `sequence_gap` and no kind fail.
- C4, the runtime drops kind and prefix: all 3 journeys fail.
- C5, the card's trimmed branch off: card `[3]` and the 3 journeys fail; `[0]` passes.
- C6, run line changed: the 3 journeys fail.
- C7, generic constant changed: `test_console_dispatch_recovery_relaunch.py`'s 2 held-retry cases fail.
- C8, Capture inherited instead of off: the Capture-off journey fails (blocked).
- C9, wire-style bound ignored: both character journeys fail.
- C10, prefix-only memory match: the range case fails.

Verification this round:
- New and changed tests plus the size ratchet: 239 passed.
- Covering run at `-n 4`, 108 files: every `Tests/Chat/test_console_trace_*.py`, the compaction and context-policy files, the files that call `_reserve_trace_call` or pin the copy, the 32 UI card files, and the ratchet. Result: 3,792 passed, 30 failed, and no "Operation not permitted". The 30 fail identically on 83cb4ad7c1's product code. The 4 Chat ones also fail on dev 4473443786, and the 26 UI ones are round 1's base reds.
- `ruff check --select F` passes on all 12 Python files changed on the branch, and `ruff_gate` exits 0. `scripts/preflight.sh`: all derived-artifact checks pass (a clean run).
- Size: the controller is at 29,247 and the trace service at 7,191, both exactly at budget. The gateway row is set to its exact count, 8,473.


**Review round 2 (2026-12-13; commit 89a660f085).** The review found nothing Important; its minors and nits are fixed.
- **Minor 1:** the memory's units were picked by content: the oldest units equal to the kept rows were kept, then the removed run was searched for. In a chat that repeats an exchange word for word, the review measured message 12 removing units 1–10 instead of the replaced ones; the planner refused it, and every later message stopped at the generic card. The cut now runs right after the memory preflight, where rows still carry their saved message ids. It removes exactly the units whose messages the preflight left out, and checks that the remaining frozen rows equal the kept rows. Only the plain path's dispatch gets the result; the agent path is untouched. The controller stays at 29,247 lines.
  - Test: `test_repeated_identical_exchanges_lose_the_copies_the_memory_replaced` (Automatic, the same ~2,400-token text and the fixture's fixed reply on all 24 messages).
  - Red on 1fa178646b (the content selection, which is also its negative control): message 12 stops at "Trace capture could not start", `unsupported_surface_change`. It passes after the change.
- **Minor 2:** the image-memory and several-or-saved-system-row shapes are named as known gaps (TASK-46521) here, in TASK-46519 and in the User Guide.
- **Nits:**
  - `trimmed_history` checks the error type before reading the request.
  - The hosted case asserts that the rebuilt system message equals the wire's.
  - The Files line lists every changed file; the round-1 Tests wording is fixed.
  - The `RENDERED_SYSTEM` labelling is recorded above.
  - TASK-46520 records the restart limit and that the ephemeral pause site is unreachable with capture on.
- **Verification (commit 89a660f085).** No run counted here had "Operation not permitted".
  - The trim file, the memory file and the size ratchet: 228 passed.
  - `ruff check --select F` passes on all 12 changed Python files, and `ruff_gate` exits 0. Preflight passes on the committed tree.
  - The controller is at 29,247 and the trace service at 7,191, both exactly at budget.

**Review round 3 (2026-12-13; commit 0a31e0c654).** Clean apart from one minor and some nits, all fixed except the pre-existing restart copy, which is reported as a follow-up.
- **Minor:** TASK-46520's restart note now gives the review's plain-path measurement. A kill during the pause, then rehydrate, reconciles as `accepted`. Retry response then stops at the threshold copy, Compact now succeeds, Retry response sends with the memory and is captured, and the next message is captured. The agent path still reads as an unknown delivery (TASK-34100.3.1.3).
- **Layering:** `NATIVE_MESSAGE_ID_KEY` is defined once in `console_prepared_request` (beside `MEMORY_OWNER_KEY`) and imported by the controller, the compaction gate and the trace row sources. The literal is gone from `_serialize_messages` and its neighbours.
- **Runs on every resume:** the rows the preflight kept are held with their ids (`projected_rows`), and `with_memory` runs only in the plain path's direct call. The agent path neither pays for it nor can be stopped by it. Behaviour is unchanged, so no test was added; the memory, trim and action-call files pin both paths.
- **Formatting:** the round-1 heading's bold is closed.
- **Size:** the controller is at 29,243 lines, 4 under its 29,247 row; the row is left as it is.
- **Verification**, with no "Operation not permitted" in any counted run:
  - `-n 4` over the memory, trim, action-calls, card and ratchet files, plus `test_console_prepared_request.py`, `test_console_compaction_gate.py` and three files that import the moved key: 810 passed, 27 failed.
  - The 27 are in three of the extra files: 23 in `Tests/UI/test_console_resume_active_path.py` (`raw_source_selection_changed`), 3 in `Tests/integration/test_console_rewind_e2e.py`, and 1 in `test_console_trace_current_turn_transforms.py` (a known dev red). All 27 fail identically on c2b4bfb836's product code.
  - `ruff check --select F` passes on all 14 changed Python files, `ruff_gate` exits 0, and preflight passes on the final tree.

Files: `tldw_chatbook/Chat/console_trace_errors.py`, `tldw_chatbook/Chat/console_provider_gateway.py`, `tldw_chatbook/Chat/console_trace_call_recovery.py`, `tldw_chatbook/Chat/console_chat_controller.py`, `tldw_chatbook/Chat/console_trace_row_sources.py`, `tldw_chatbook/Chat/console_prepared_request.py`, `tldw_chatbook/Chat/console_compaction_gate.py`, `tldw_chatbook/Chat/console_trace_runtime.py`, `tldw_chatbook/Chat/console_trace_service.py`, `tldw_chatbook/UI/Console_Modules/provider_continuation_recovery.py`, `Tests/Chat/test_console_trace_history_trim.py` (new), `Tests/Chat/test_console_trace_plain_path_memory.py` (new), `Tests/UI/test_trace_call_card_provider_contact.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Docs/User_Guide/console/semantic-trace-capture.md`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
