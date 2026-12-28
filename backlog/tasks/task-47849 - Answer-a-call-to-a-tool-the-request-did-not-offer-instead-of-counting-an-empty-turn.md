---
id: TASK-47849
title: Answer a call to a tool the request did not offer instead of counting an empty
  turn
status: Done
created_date: 2026-12-19 21:09
labels:
- agents
- ux
priority: high
assignee:
- '@claude'
updated_date: 2026-12-22 04:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A model returned an fs_write tool call when the request offered no tools; the Console reported 'Agent run stuck: 2 consecutive empty responses' instead of telling the model the tool is unavailable. Real models hallucinate tool names. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A tool call naming a tool the request did not offer is answered to the model as unavailable (or reported to the user as such), not counted as an empty turn
- [x] #2 The user-facing message, if the run stops, names the tool and why it was unavailable
- [x] #3 Regression test covers an unoffered tool call
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the cause on the live shape (tool-less llama.cpp request, model returns an fs_write call) and record file:line.
2. Gateway: let the agent seam ask for tool calls even when the request offered none, on both llama.cpp paths and the generic route; plain callers keep the old shape.
3. Agent loop: record which tools each request offered; answer a call on a request that offered none as unavailable, and end the run on a second such turn with copy naming the tool and why.
4. Tests: gateway (generic + direct llama.cpp, streaming and not), the adapter seam, and AgentService (native + fenced, answered + stopped).
5. User guide line; raise size pins by the fix's lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Cause (traced at cea07dab0e).** A tool-less llama.cpp request takes the direct path: Chat/console_provider_gateway.py:6270-6272 routes llama.cpp there when `not prepared.tools`. That path built a tool-call accumulator only when the payload carried tools (:4988), so the streamed fs_write call was dropped. The stream delivered no content, so it retried without streaming (:5209), and complete_llamacpp_chat dropped `message.tool_calls` again (:5484, same condition). The generic route has the same gate (:7194) for other self-hosted servers. The loop then saw no text and no calls: Agents/agent_runtime.py:3036 counted an empty turn, and :3038 stopped the run at the second ('2 consecutive empty responses').

**Fix.**
- Gateway: `stream_chat(..., accept_tool_calls=False)` reaches both llama.cpp paths and the generic route. With it set, a call the request never offered is collected and yielded as ProviderToolCalls. Everything else about a tool-less request is unchanged: fallback copy, the no-content error, turn metadata. Callers that pass nothing keep the old shape (test_no_tools_requested_is_byte_identical and the raw-dict baseline test stay green).
- Agent seam: chat_call_impl (Chat/console_streaming_request.py) sets the flag only for the real ConsoleProviderGateway, following the emission_observer precedent, so pre-native test fakes keep working.
- Loop: ModelTurn.offered_tool_names records the names each request offered (agent_request_execution.call_model, both protocols; None for a restored batch). On a request that offered none, _phase_prepare answers each call with 'Tool not available: <name>. This request offered no tools, so nothing ran. Answer in plain text.', for both native and fenced calls. _phase_unoffered_tool_breaker ends the run on a second such turn, with 'Agent stopped: the model called <name> on 2 turns without answering in text, but this request offered no tools, so nothing ran.' (wording and counting as amended in review round 2) The 'Agent stopped:' copy is shown as is by _agent_failure_visible_copy.

**Decisions.**
- The check covered only a request that offered no tools. When some tools were offered, the existing refusals answered the model by name ('Tool not permitted', or 'schema not loaded, call load_tools'). Corrected in review round 1: that load_tools hint was wrong on a request that does not offer load_tools (the light set, full mode's light rung), so those requests now answer 'Tool not available' too (below).
- The second-turn stop reuses EMERGENCY_STOP_HELD_TURN_LIMIT (2), mirroring the emergency-stop breaker. The first refusal is the model's chance to answer in text, and the old behaviour also ended after two turns.
- Known ceiling (closed in review round 1, below): a fenced (native-off) run still ignored a structured tool call, because call_model read tool_calls only on the native protocol.

**Tests (red at cea07dab0e or by mutation).**
- Gateway: generic route; direct llama.cpp streaming and non-streaming (Tests/Chat/test_console_provider_gateway.py).
- Adapter seam: Tests/Chat/test_console_agent_bridge.py::test_a_tool_call_the_request_never_offered_reaches_the_agent.
- AgentService: answered and stopped, native and fenced (Tests/Agents/test_agent_service.py).
- One fixture updated deliberately: test_service_native_turn_reaches_batch_barrier_only_with_exact_raw_arguments built its call model with no schemas yet meant its calculator call to run, so its turn now names calculator as offered.

**Size and docs.** console_provider_gateway.py is +28 (8,380) and agent_runtime.py +37 (4,248); both pins were raised with dated comments. User guide: Docs/User_Guide/console/agent-runs-and-tools.md.
**Sweep fix (2026-12-21).** The importer sweep caught two new failures in Tests/Plugins/test_native_components.py: test_native_agent_empty_tools_survives_real_spawn_and_resume and test_actual_managed_agent_keeps_empty_tools_and_untrusted_instructions. A sub-agent with no tools called calculator. Before this change it heard 'Tool not permitted'; now it heard 'Tool not available ... offered no tools', because the new check ran before the permission refusal. Both tests pass at cea07dab0e.

The unoffered answer, and the second-turn stop, now cover only tools the run allows (`call.name in config.allowed_tools`). A tool the run never allowed keeps its 'Tool not permitted' refusal, and the existing breakers handle repeats of it.

- Regression test: Tests/Agents/test_agent_service.py::test_a_tool_the_run_never_allowed_keeps_its_not_permitted_refusal, native and fenced. It fails without the fix and passes with it.
- agent_runtime.py pin: 4,248 -> 4,257 (+9), dated.

**Review round 1 (2026-12-22).**
- Fenced runs (Major). A fenced request that offered no tools now turns a structured call into an id-less fence call (agent_request_execution.call_model), so the loop answers it and counts it toward the stop, as on the native path. The seam asks the gateway for such calls only when the request offered no tools: AgentService passes `accept_tool_calls` when its schemas are empty and its chat_call opts in (`answers_unoffered_calls`, set on the Console adapter's chat_call and on the plugin-checked wrapper, which the old isinstance check missed). A fenced request that offers tools never hears structured calls, so prose streamed beside one is no longer wiped for a call the loop drops. Prose beside an answered call was wiped with the call (corrected in review round 2: it is kept, below).
- Gateway. On the generic route, no fallback copy ('Provider returned no assistant content.' or the unsupported-shape copy) is yielded beside a collected call; the filter uses the synthetic flag, not string equality. The unoffered branch records the call for the Inspector. The direct llama.cpp completion decodes its body once; a non-JSON body is no reply for the agent seam. Corrected in review round 2: 'as before' holds only for callers with signals or a native prefill, which still raise. A plain caller whose thinking is displayable (or local structured thinking) raised JSONDecodeError at cea07dab0e and now gets no reply, like an ignored-thinking plain caller always did. A plain caller never sends tools on this path (its payload carries tools only through a native prefill), so the tool-carrying branch has no plain caller.
- Loop. The stop names every tool of the streak; an empty turn restarts the streak (reverted in review round 2); a turn the emergency stop held does not count. A request that offered some tools, but neither the one called nor load_tools, answers 'Tool not available: X. This request did not offer it, so nothing ran. Use only the tools this request offered.' (decided in the runtime's _phase_prepare, so agent_service.py does not grow); such turns do not count toward the stop, which stays specific to tool-less requests.
- Types and names: the Tools chip pipeline is typed ToolSurfaceSelection, and its names no longer say count (tool_surface, console_tool_surfaces, _publish_tool_surface, _console_tool_surface). chat_screen.py shrank by 3 lines.
- Tests (each red at d9f67084fe or by mutation, in a throwaway worktree): Tests/Agents/test_agent_service.py (fenced-structured shape for answered/stopped/never-allowed; streak union; empty-turn reset; mixed batch), Tests/Agents/test_emergency_stop_tool_hold.py::test_a_held_turn_does_not_count_toward_the_unoffered_tool_stop, Tests/Chat/test_console_provider_gateway.py (no fallback copy beside a call, Inspector record, non-JSON body), Tests/Chat/test_console_light_surface_context_meter.py (real-gateway fenced send, both shapes; fenced send with tools keeps its prose; the light send's left-out tool is not available).
- Pins: agent_runtime.py 4,257 -> 4,282 (+25), console_provider_gateway.py 8,380 -> 8,390 (+10), both dated.

**Review round 2 (2026-12-22).**
- Lost answer (Major, a regression against cea07dab0e, where "The answer is 42." beside a call was the reply). The seam still wipes streamed prose when calls arrive (Chat/console_streaming_request.py), so the loop keeps it: LoopState.kept_answer holds the visible prose of the latest turn whose calls were all answered "not available"; a turn in which a call went any other way (ran, refused, not permitted) clears it, and a held turn leaves it (narrowed in round 3: only a call that ran clears it). The unoffered stop and the empty-turn stop end with it as final_text, which the stuck copy shows after the "Agent stopped:" line. A run that ends on a reply that is only the gateway's fallback copy ends on the kept answer instead. The seam marks such a reply from the gateway's synthetic flag, not string equality (`synthetic_text` on the response, then on ModelTurn), and RunOutcome.console_replace_stream tells the Console to write the answer over the streamed copy (_complete_agent_message). Option (b), ending the run on prose beside a call, was not taken: it would end a run on a preamble like "I'll write the file:".
- Alternating turns (Minor). An empty reply no longer resets the unoffered streak, so call, empty, call stops at turn 3. The copy counts turns without a text answer: "the model called t0 on 2 turns without answering in text, but this request offered no tools, so nothing ran."
- Fence beside a structured call (Minor). On a fenced tool-less request, call_model now also takes the text's fence call when it takes structured calls, so both are answered. The loop takes a turn's rationale from the text before any fence (_phase_model_turn), so a fence is never a call's rationale on either protocol.
- Plugin wrapper (Minor). Tests/Plugins/test_native_skill_flow.py::test_a_plugin_checked_send_answers_a_call_it_never_offered drives run_reply with a plugin skill available, the real gateway and a tool-less first request; it fails when the wrapper's `answers_unoffered_calls` line is deleted.
- Tests (red at 32b8fe78d5 or by mutation in a throwaway worktree): Tests/Agents/test_agent_service.py (answer survives the stop, then a repeat or empties, all three shapes; alternating stop; fence beside a structured call), Tests/Agents/test_agent_runtime.py (fallback copy keeps the answer; a tool that ran lets it go, both endings; a fence is no rationale), Tests/Chat/test_console_light_surface_context_meter.py (both Console shapes), Tests/Chat/test_console_provider_gateway.py (plain non-JSON body, red at cea07dab0e for displayable), and the plugin test above. Mutations that went red: plugin opt-in deleted, synthetic mark deleted, Console replace deleted, kept-answer clear deleted, rationale fence split reverted, fence append reverted, empty-turn streak reset restored, empty-turn stop's final_text dropped.
- Pin: agent_runtime.py 4,282 -> 4,293 (+11), dated. User guide: the unoffered-call paragraph in Docs/User_Guide/console/agent-runs-and-tools.md.

**Review round 3 (2026-12-22).**
- Steering. `_append_steering` (both the pre-call drain and a redirect) drops the kept answer and resets the unoffered streak: a user's correction starts fresh, so an old answer no longer replaces the reply to a new question, and after a redirect the Console no longer writes it over the partial the user watched.
- What clears the kept answer. Only a call that ran: `_execute_call` set a per-batch `batch_dispatched` from the result's `dispatch_state`, on a line after both branches (the runtime handlers and the ordinary invoke), and the after-batch breaker cleared the answer from it (replaced in round 4, below). So a refusal from the tool's own gate ("Tool not permitted", which AgentService returns from inside invoke_tool as a not-started result) or a refused handler runs nothing and keeps it. A runtime handler that dispatches on a tool-less request (spawn, check_agents) clears it; "not in allowed_tools" is not used as a proxy. The turn's own prose is kept whenever its request offered no tools and nothing ran, so a mixed unoffered/not-permitted batch keeps its answer.
- Every stuck ending. `_loop_outcome` gives RUN_STUCK with no final_text the kept answer, covering the cycle detector, budgets, wall clock and the emergency stop; the two explicit sites are gone. The budget wrap-up no longer takes a reply that is only fallback copy (pre-existing), so that ending also carries the kept answer.
- Text after a fence. `text_beside_tool_fence` cuts out only the parsed fence block, so the kept answer and a call's rationale keep the prose before and after it.
- Guide: on llama.cpp's direct path an empty reply has no fallback copy and is asked again; two end with "Agent run stuck: 2 consecutive empty responses …" followed by the kept text; steering or a redirect drops it.
- Tests (each red at cbc2d85646, and each fix's mutation red in a throwaway worktree): Tests/Agents/test_agent_runtime.py (steering, redirect keeps the partial and console_replace_stream False, budget wrap-up of fallback copy, text after the fence, rationale with prose after the fence) and Tests/Agents/test_agent_service.py::test_an_answer_beside_calls_that_never_ran_survives_any_stop[mixed|cycle].
- Pin: agent_runtime.py 4,293 -> 4,314 (+21), dated.

**Review round 4 (2026-12-22).**
- Mid-batch stops (Minor). The kept answer was taken in `_phase_unoffered_tool_breaker`, the last phase, so every stop inside the batch (the cycle detector, repeated tool failures, the reader cycle, the automatic-goal stops, the denial and emergency-stop breakers) ended on the previous batch's prose: "Correction: the answer is 43." beside a repeated call ended on "42", and so did a batch whose check_agents call ran. The rule now: `_phase_prepare` takes the batch's prose before any call runs, when its request offered no tools and the batch is not fallback copy (empty prose keeps the older answer; round 4 also skipped a held batch, dropped in round 5); `_execute_call` clears it the moment a call's result is anything but not-started, in both branches. `batch_dispatched` is gone, and the breaker keeps only the streak. Steering's clear and the `_loop_outcome` fallback are unchanged.
- Canvas pins (Major, mine: my sweeps never ran Tests/Agents/test_canvas_tool_provider.py, and the round-3 logs were taken before that commit). `test_real_review_batch_does_not_trust_invalid_canvas_owners` pinned "ERROR: Tool not permitted: canvas_create" for a call its own docstring says is refused as unavailable before review; the request offers nothing, so it now expects the "offered no tools" copy, with its other assertions unchanged. A grep of Tests/ for "not permitted" found no other pin a tool-less request reaches (each remaining hit passes, or fails the same way on cea07dab0e).
- Tests (red at 23bc9d7bd5; each fix's mutation red): Tests/Agents/test_agent_service.py::test_a_stop_mid_batch_ends_on_that_batch_s_answer and ::test_a_call_that_ran_lets_older_prose_go_at_a_mid_batch_stop[repeats|then-t0].
- Pin: agent_runtime.py 4,314 -> 4,315 (+1), dated. (Corrected in round 6: this said the User Guide needed no change, but rounds 3-5 changed which text a stuck or fallback-copy ending shows; the guide is rewritten in round 6.)

**Review round 5 (2026-12-22).**
- Held batches (Minor). Round 4 skipped a batch the emergency stop held when taking the kept answer, so a correction made while the stop was on was lost: "Correction: the answer is 43." and "Still 43." in two held batches ended the emergency-stop stop on "42", and a held correction followed, once the stop cleared, by fallback copy ended RUN_DONE on "42" with console_replace_stream, writing the withdrawn answer over the message. Nothing runs in a held batch either, so the rule is now: a batch's prose is kept whenever its request offered no tools and it is not fallback copy, held or not. The unoffered streak still skips held turns (`test_a_held_turn_does_not_count_toward_the_unoffered_tool_stop` unchanged).
- Tests (red at b8d2ccaba7; re-adding the held exclusion turns both red): Tests/Agents/test_agent_runtime.py::test_a_held_batch_keeps_its_newer_answer[held|held-then-released].
- Pin: agent_runtime.py stays 4,315 (the fix changes one condition line, net 0).
- (Round 6: this round also left the User Guide paragraph stale; fixed below.)
- Correction to the round-4 report: it put `Tests/UI/test_library_graduation_late_restore_does_not_steal_newer_user_focus`'s 300 s timeout down to test order. The reviewer ran the same pair in the same order at head and both passed in 16 s at load 34; my timeouts were at load ~60, so the cause is machine load, not order.

**Review round 6 (2026-12-22, nits).**
- User Guide: the unoffered-call paragraph in Docs/User_Guide/console/agent-runs-and-tools.md said the kept text gives way to "its next answer in text" and named only the empty-reply and repeated-call stops. It now says an answer in text ends the run as usual, newer text beside a later call (even a held one) replaces the kept text, a tool that actually runs drops it, and any stop (repeated calls, the budget, the emergency stop) ends on it.
- `test_a_held_batch_keeps_its_newer_answer` also asserts console_replace_stream (set only for the RUN_DONE case).
- agent_runtime.py: the kept_answer comment names rounds 2-5, and `_dispatch_load_tools`'s `ran` is `handled`, which is what its text says. Net 0 lines; the pin stays 4,315.
**PR #4418 review fixes (2026-12-26, nit).** _StreamingProviderResponse declares synthetic_text in its __init__ (default False). console_streaming_request passes it to the constructor instead of setting the attribute afterward. The reader in agent_request_execution is unchanged. Pin: console_agent_bridge.py 10,400 to 10,402 (+2, dated).
**PR #4418 review round 2, 2026-12-26.** The pin numbers above were stale: they were taken before the rebase onto the PR #4319 fixes, which add 4 lines to console_agent_bridge.py. After the rebase the pin went 10,400 to 10,402 (+2), as the dated comment in Tests/Architecture/test_module_size_ratchet.py records; the line above is corrected.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
