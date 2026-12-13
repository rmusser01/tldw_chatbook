---
id: TASK-45922
title: Check whether a traced Console send that drops its oldest message is refused
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 13:24'
updated_date: '2026-12-13 07:30'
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
- [ ] #1 The notes say, with a reproduction, whether a user can reach a refused send this way, and which product setting and conversation length do it
- [ ] #2 If a user can reach it, the send is no longer refused for an ordinary history trim, or it explains to the user what to do; a test reproduces the old refusal and passes after the change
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
**Verdict: reachable.** A long chat with Capture on (the default), on the plain provider path, stops at "Trace capture blocked" once it outgrows the model's context window. It needs compaction Off (Chat settings ▸ Context and memory), or the default Ask policy answered **Send without compacting** at the hold. The plain path is every character chat (`force_plain`, `assistant_kind == "character"`, even with the agent runtime on), a `/prefill` send, and any chat with `[console] agent_runtime = false`. With ~2,400-token messages and a 32,000-token window, the 13th message stops (its request dropped the 2 oldest messages). Every later message stops at the same card while Capture is on.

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
- `TraceCallPersistenceError.history_trimmed` is a content-free count. The gateway sets it from the prepared request's `dropped_messages` when the planner refused (`TraceSurfaceChangeRefused`).
- `provider_contact_for_pause(..., failure=exc)` keeps it on the paused send's `TraceCallProviderContact`. A Retry re-raises with the first failure as its boundary, so the count is read there too.
- `trace_call_pause_copy` gives the run line "Trace capture cannot record a chat trimmed to fit the model's context window. Send without capture, or turn Capture off for this chat."
- The card's Problem is "Earlier messages were left out to fit the model's context window (N dropped), and trace capture cannot record a request that drops history it already recorded." Its Impact is "The provider was not contacted. While Capture is on, later messages in this chat stop here too. Choose Send without capture for this one, or turn Capture off for this chat." **Send without capture** becomes the primary action, since Retry cannot succeed.
- The copy does not offer `/compact`, because of finding F1 below.
- The controller's line count is unchanged (29,247). The gateway grows by 5 lines; its size-ratchet row is raised 8,471 -> 8,476 under the owner's raise-by-own-lines rule.

**Tests.**
- `Tests/Chat/test_console_trace_history_trim.py` runs the real controller, agent bridge, gateway, request preparation and trace factory; only provider HTTP is faked. It pins the 32,000 fallback premise. Its params are: plain path with compaction Off; character chat with the agent runtime on and compaction Off; character chat on Ask answered "Send without compacting". Each sends ~2,400-token messages until the refusal. It asserts the planner refusal (`unsupported_surface_change`), exactly one trim note, the `TRACE_CALL` pause, the run line, the recorded count, and the card's Problem and Impact. For Off it also asserts that Retry stops at the same card without contacting the provider, that Send without capture sends with no new trace call, that the next message stops again with the same copy, and that with Capture off for the chat the next message is sent.
- `Tests/UI/test_trace_call_card_provider_contact.py::test_a_trimmed_history_names_the_trim_and_leads_with_send_without_capture[0|3]` mounts the card. It asserts the title, Problem, Impact and button variants; `[0]` is the untrimmed control.
- Negative controls: (A) all five new tests on dev's product code fail: the three journeys at the run line ("Trace capture could not start..."), and the card params cannot construct the new field. (B) With only the gateway's `history_trimmed` line reverted, the three journeys fail at the run line and the card tests pass. (C) With only the card's trimmed branch reverted, `[3]` fails on the Problem line and `[0]` passes.

**Findings outside this change (pre-existing on dev 4473443786; each needs a task id).**
- **F1. A captured plain-path request ignores the compaction memory.** `_run_direct_provider_reply` dispatches the durable trace request frozen at commit (`_build_durable_trace_request`, full history), not the memory-projected `provider_messages`. Measured after Compact now on a 4-exchange chat: plain path with Capture On sent 7 -> 9 rows and no memory row; with Capture Off it sent 7 -> 4 rows with the memory row. The agent path sent 8 -> 4 rows either way. So on character chats with Capture On, Compact now, Automatic and Ask's Compact and send do not shorten the request, and the trimmed refusal is reached whatever the compaction policy. This contradicts ADR-052 ("Compaction runs before ordinary safety trimming") and what ADR-337's 2026-10-27 amendment expects of Compact now. Once fixed, the card can offer `/compact`.
- **F2. Ask hold plus trace pause.** When a send answered "Send without compacting" is refused by the trace, Send without capture re-runs the compaction preflight without that answer: the one-shot Capture Off re-admission has a new preparation id, and the answer was already consumed. It stops at "Conversation context reached its compaction threshold. Run /compact ..." and returns "Accepted turn is retained for recovery." (blocker `DISPATCH_SETTLEMENT`). The Ask param of the new test stops before that step for this reason.

**Owner decision: should a captured send record a safety-window trim?**
- (a) Admit it with an ADR-337 amendment. Record the dropped leading history rows as a removal (the existing content-free removal marker, one contiguous range after the leading slot, chained past 256), proved by the prepared request's `dropped_units` with every kept row matching, and rechecked at binding. Then append the turn. Each send removes only what it drops, so decision 17's per-call bound holds. Captured trimmed chats keep capturing, and the trace shows what was sent. This reverses the 2026-11-26 amendment's "still refused: dropping a leading row that is not the rendered-system slot".
- (b) Keep the refusal and explain it (this change). Each later message costs a click until Capture is turned off for the chat.
- (c) Fix F1 first. Then Ask (the default) and Automatic keep captured plain-path chats under the window. The refusal remains for Off and Send without compacting, and the card can recommend `/compact`.
- Recommendation: (c), then decide (a).

**AC #3** does not apply, because the state is reachable. It is left unticked, so the task stays In Progress for the coordinator to close.

**Verification.** Filled in below after the runs.

Files: `tldw_chatbook/Chat/console_trace_errors.py`, `tldw_chatbook/Chat/console_provider_gateway.py`, `tldw_chatbook/Chat/console_trace_call_recovery.py`, `tldw_chatbook/Chat/console_chat_controller.py`, `tldw_chatbook/UI/Console_Modules/provider_continuation_recovery.py`, `Tests/Chat/test_console_trace_history_trim.py` (new), `Tests/UI/test_trace_call_card_provider_contact.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Docs/User_Guide/console/semantic-trace-capture.md`, `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:NOTES:END -->
