---
id: TASK-48402
title: Strip a tool fence from the budget wrap-up's closing text
status: Done
created_date: 2026-12-23 04:55
labels:
- agents
- console
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-24 02:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a run's budget runs out, the loop asks the model once more, with no tools, for a closing summary, and the run ends on that reply. A model on the fenced tool protocol often answers that request with another tool-call fence, and the run then shows the raw ```tool_call block as its closing text, which reads as garbage and hides whatever prose surrounded it. The base takes any non-empty wrap-up text the same way (found in the TASK-47849 review round 6, repro HELD-RUN-STUCK). The closing text should be the prose the model wrote, never a call it cannot make.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A budget-exhausted run's closing text never shows a tool-call fence the loop recognises
- [x] #2 The text before and after such a fence in the wrap-up reply is kept as the closing text
- [x] #3 A wrap-up reply that is only a fence ends the run on the kept answer when there is one, and otherwise on today's no-answer copy
- [x] #4 A wrap-up reply cut off inside a fence closes on the text before the fence, while a closed fence with bad JSON or a look-alike tag stays as text
- [x] #5 A turn or wrap-up reply carrying thousands of fences is cut in linear time and never fails the run
- [x] #6 On a streaming provider, a wrap-up reply cut off inside a fence reaches the Console bubble as the text before the fence, and the summary is not dropped from view
- [x] #7 No run outcome ends with a dangling tool fence in its final text or bubble, on streaming or non-streaming providers
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Tests first in Tests/Agents/test_agent_runtime.py: a budget-exhausted run whose wrap-up reply carries prose around a fence, two fences, or only a fence (with and without a kept answer); show them red at 436f67a094.
2. In _exhausted, take the wrap-up text through text_beside_tool_fence, so an empty result falls through to the kept answer (the _loop_outcome fallback) or to no text.
3. Make text_beside_tool_fence cut every parsed fence, not only the first, so a reply with two fences shows neither.
4. Mutations: drop the wrap-up call, then drop the recursion; each must go red.
5. Raise the agent_runtime.py pin by exactly the fix's lines, dated; notes; Done.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented: a budget-exhausted run's closing text never shows a tool-call fence.

- _exhausted (Agents/agent_runtime.py) takes the wrap-up reply through text_beside_tool_fence before using it. Prose around a fence is the closing text; a reply that is only a fence leaves no text, so the existing _loop_outcome fallback ends the run on the kept answer (TASK-47849, a request that offered no tools) or on no text, which the Console shows as today's 'Agent run stuck: …' copy.
- text_beside_tool_fence now cuts every parsed fence, not only the first (it recurses on the rest), so a two-fence reply shows neither. Its other callers (a call's rationale, the kept answer) gain the same behaviour; their tests are unchanged and pass.
- Only fences the loop parses are cut (parse_fenced_tool_call); a closed malformed block is text the loop would not treat as a call either, so it stays. (Round 7: a wrap-up reply cut off inside a fence now drops the fragment, below.)
- ID: backlog-py proposed TASK-47906 from this worktree, but that id was already held by an uncommitted task in the ux-A2-reasoning worktree, and origin/dev had reached 48341 (worktrees and refs: 48401), so the task was created with --id TASK-48402.
- Tests (red at 436f67a094 in a throwaway worktree): Tests/Agents/test_agent_runtime.py::test_a_budget_wrap_up_never_closes_on_a_tool_fence[prose-around|two-fences|only-fence-kept|only-fence-none]. Mutations: an unstripped wrap-up turns all four red; cutting only the first fence turns two-fences red. The reviewer's HELD-RUN-STUCK repro now ends on '' instead of the raw block.
- Pin: agent_runtime.py 4,315 -> 4,317 (+2), dated. User Guide: Docs/User_Guide/console/agent-runs-and-tools.md (agent run budget section) says what the closing summary shows.
- Files: tldw_chatbook/Agents/agent_runtime.py, Tests/Agents/test_agent_runtime.py, Tests/Architecture/test_module_size_ratchet.py, Docs/User_Guide/console/agent-runs-and-tools.md.

**Review round 7 (2026-12-23).**
- Recursion (Minor, mine, from the first commit of this task). The every-fence cut recursed once per fence, so about 1,000 fences (some 55 KB from a looping local model) raised RecursionError: out of run_agent_loop on a tool-less turn, and through AgentService as RUN_ERROR "unexpected provider error", losing the answer and blaming the provider. `text_beside_tool_fence` is now one loop that collects the text between parsed fences and joins the non-empty stripped parts with a blank line. Each fence is parsed from a slice bounded at its own closing backticks (the same end the old code computed), not from the whole remaining text, so the pass is linear: 2k / 4k / 8k fences took 11.7 / 26.0 / 50.7 ms. A differential check against the recursive version over the fixed cases plus 20,000 random mixes of prose, parsed fences, bad JSON, code blocks, look-alike tags and stray backticks found 0 mismatches.
- Cut-off fence (Nit). `_exhausted` now also passes the text through the existing `strip_trailing_open_fence`, so a wrap-up reply cut off inside a fence (likely with large fs_write arguments) closes on the text before it. A closed fence with bad JSON and a look-alike tag (```tool_calls) stay as text, as the helper already decides.
- User Guide (Nit). The budget paragraph names the four limits that ask for a summary (token, wall-clock, model turns, steps), says the per-tool-call limit does not, and that none is asked for in an automatic-goal run, while a provider continuation is in flight, or after a stop.
- Tests (red at e8f6ef73a4): Tests/Agents/test_agent_runtime.py::test_a_turn_of_a_thousand_fences_keeps_its_answer (RecursionError there), Tests/Agents/test_agent_service.py::test_a_thousand_fences_end_on_the_answer_not_a_provider_error (RUN_ERROR there), and the cut-off case of test_a_budget_wrap_up_never_closes_on_a_tool_fence; its new bad-json and look-alike cases pin what stays text. Mutations: the recursion restored turns both thousand-fence tests red; the wrap-up without strip_trailing_open_fence turns cut-off red.
- Pin: agent_runtime.py 4,317 -> 4,323 (+6), dated.

**Review round 8 (2026-12-23).**
- Still quadratic (Nit, mine). Round 7's 'the pass is linear' was wrong: a tag whose line holds more than whitespace cannot parse, yet the loop searched for its newline and close anyway, each search running to the end of the text. ```tool_call repeated with no line end took 199 ms at 32k tags and about 1.4 s at 100k; with one line end and a close at the very end, 100k tags took 6.5 s. The suggested stop at a tag with no newline and close fixes the first shape but not the second (a first cut of this round with only that stop left the far-close case red, and was amended before review). Instead the loop now checks the tag line first, with the parser's own rule (only whitespace before the LF, a regex matched at the tag), and searches for a close only after a tag line the parser takes. Each tag then costs its padding, and each close search ends at the next tag, so the pass is linear for every shape: 100k tags of each shape take 26 to 31 ms, and closed bad-JSON fences 8k / 16k / 32k / 100k take 18.7 / 41.9 / 79.1 / 256.9 ms. The reviewer's generator (60,044 cases) finds 0 mismatches against the recursive version, and the regex's whitespace class matches str.isspace on every code point.
- Padded tag line (Nit). strip_trailing_open_fence took a tag followed by spaces (```tool_call plus padding, then a newline) as a look-alike and left the cut-off fragment raw, while the parser and the live StreamGate both treat it as a fence. It now skips the tag line's padding first. Decision: the padding rule is StreamGate's (non-line-end whitespace, then a CR or LF or the end), not the parser's (everything up to LF is whitespace): the two agree on the padded case, and the gate's rule also keeps the old handling of a bare CR after the tag, which the parser's rule would have left raw. Over 60,044 generated cases the helper's output changes only where the tag is padded.
- Prose after a fence that never closes (Nit, kept). A wrap-up reply such as 'So far: 43.' + an unclosed fence + 'The answer is 43.' closes on 'So far: 43.': the fragment goes with everything after it. That is intended: the fragment is a call the model never finished, and nothing after it can be told apart from its arguments; the case is now pinned. (Corrected in round 9: this note first said the live StreamGate hides it, which held only until the flush, when the gate released the whole reply; round 9 makes that true.) The User Guide's budget paragraph says a cut-off call shows only the text before it (it said 'around it').
- Test (Nit): test_a_turn_of_a_thousand_fences_keeps_its_answer also asserts console_replace_stream.
- Tests (red at 782cbaf96e): Tests/Agents/test_agent_runtime.py::test_tags_the_parser_refuses_are_cut_in_linear_time[no-newline|newline-at-end|far-close] (1 s bound; 1.4 / 1.4 / 6.5 s there) and test_a_budget_wrap_up_never_closes_on_a_tool_fence[padded-cut-off]; [unclosed-then-prose] pins the kept behaviour. Mutations: the round-7 newline search restored turns all three linear-time cases red; the old tag-line rule in strip_trailing_open_fence turns padded-cut-off red.
- Pin: agent_runtime.py 4,323 -> 4,326 (+3), dated.

**Review round 9 (2026-12-23).**
- Streaming wrap-up (Minor, mine). On a streaming provider the Console bubble of a budget wrap-up cut off inside a fence still showed the raw fence: StreamGate.flush_tail released the whole reply whenever no call parsed (console_streaming_request.py), RUN_STUCK keeps the streamed row (only RUN_DONE replaces it), and _without_duplicated_summary then dropped the clean summary from the stuck row because the bubble already held its words. StreamGate.result() now returns its visible text through strip_trailing_open_fence, so the gate never releases a dangling fence, as the runtime already does on a redirect and in the wrap-up. It strips whether or not a call parsed: with a call, that text only feeds the tail the bridge resets anyway. Callers checked: flush_tail (the only user of the visible text, in console_streaming_request.py) and the tool-call read after the stream (which uses only the call); the provider message keeps gate.full_text, the raw reply, so the runtime sees what it saw before.
- Why nothing streamed is ever cut back: strip cuts only from the last tag whose padding ends in a line end or the end of the text, with no close after it, and then right-strips. The gate holds a tag from its first backtick until a non-space character ends the tag line (then the tag is a look-alike and both sides keep it) or a line end confirms it (then the gate releases nothing more), using the same padding rule, now one shared _TAG_PADDING; and it keeps white space before a tag pending until visible text follows. So the streamed text always ends at or before the last visible character before that tag, and tail = visible[streamed:] stays well-defined.
- Shared backticks (Nit). `start = end` in the fence scan was unpinned: a fence whose close is also the next tag's backticks now has a wrap-up case (the rest stays text, as in the recursive version).
- Padding rule (Nit). The gate's tag-padding regex was written twice; _TAG_PADDING now lives in agent_runtime.py and agent_stream imports it. The round-8 differentials are unchanged: 60,044 cases, 0 mismatches for the cut and the split, and the cut-off helper still changes only padded tags (2,775 cases).
- Tests (red at 488a5ef4ff): Tests/Agents/test_agent_stream.py::test_a_dangling_fence_never_leaves_the_gate[cut-off|unclosed-then-prose|padded] (every 1- and 2-cut chunking: live text always starts 'So far: 43.', and live plus tail is exactly that) and Tests/Agents/test_agent_runtime.py::test_a_streamed_wrap_up_shows_its_summary_without_the_fence[cut-off|unclosed-then-prose] (runtime, gate and the controller's two helpers: the bubble is the summary and the stuck row names the budget). test_live_text_is_always_the_start_of_the_final_text pins the invariant over 3,000 generated replies cut at random; it held before too. Mutations: result() without the strip turns all five red; `start = end` removed turns [shared-backticks] red.
- Pin: agent_runtime.py 4,332 -> 4,333 (+1), dated.
**Review round 10 (2026-12-23).**
- Disagreement (Minor, mine, from round 9). Round 9 kept a dangling fence out of the bubble, but an ordinary no-call reply ending in one still ended RUN_DONE with the fragment in final_text and final_messages[-1]. On a provider continuation (kimi) it was also in the settled message, the FinalContinuation's content and the checkpoint's last round, and the store writes that content into the settled message, so by the code the bubble ended on the raw fence (read in console_chat_store.py, not run live). That bait was replayed to the model on the next turn. The text-turn seam (_phase_settle_text_turn, which every no-call turn passes before the late Stop, the final continuation and RUN_DONE) now cuts the fragment once (_without_cut_off_call), from the turn's text, its history row and a calls-free last checkpoint round whose content is that text. So final_text, final_messages[-1], the persisted message, the bubble and the checkpoint all read the same.
- Streaming and non-streaming. Through the Console bridge, both resolutions already showed 'Answer: 42.' in the bubble: every Console provider turn goes through StreamGate, which yields one chunk when the reply is not streamed. The disagreement was the run's own text and history. The new test runs both resolutions, one chunk and chunked, through the bridge and _complete_agent_message.
- Continuation comparison. provider_continuation_terminal_message settles only when the message, the checkpoint's last round and final_text are equal. All three are now cut together, so it settles as before. Only a last round without calls is touched; earlier rounds and the reasoning the provider replays are kept, so valid_final_update (rounds[:-1] equal to the current rounds) is unaffected. A checkpoint whose final rounds equal the current rounds ends on a tool round, and that round is left alone.
- Only a cut-off call. (Round 10 left the empty-turn guard on the raw text, so such a reply ended RUN_DONE with no text, and on a kimi continuation with a blank bubble. Corrected in round 11, below: the guard reads the cut text, and the reply is an empty turn.)
- Other outcomes. The late Stop (RUN_CANCELLED) now goes through the seam. The kept answer beside an unoffered call, which feeds every RUN_STUCK ending except the budget wrap-up and the synthetic-fallback RUN_DONE, is now cut the same way. Unchanged: the budget wrap-up (round 7), the redirect (earlier rounds), and RUN_ERROR and the other RUN_CANCELLED paths, which carry no final text.
- The run log and STEP_MODEL record of a no-call turn now show the cut text.
- Tests (red at f5866b1b4e):
  - Tests/Agents/test_agent_runtime.py: test_a_reply_ending_in_a_cut_off_call_ends_without_it (3 shapes x fenced/native), test_a_reply_that_is_only_a_cut_off_call_ends_with_no_text (flipped and renamed in round 11), test_a_stop_after_a_cut_off_reply_ends_without_the_call and test_a_kept_answer_never_keeps_a_cut_off_call.
  - Tests/Agents/test_provider_continuation_runtime.py::test_a_final_continuation_cut_off_inside_a_call_ends_without_it.
  - Tests/Chat/test_console_agent_bridge.py::test_a_reply_cut_off_inside_a_call_reads_the_same_everywhere (streaming and non-streaming, one chunk and chunked).
- Mutations, each going red: the seam strip dropped (15 tests); the kept-answer strip dropped; the checkpoint round left raw; the empty guard reading the cut text (round 11 makes that the rule); the history row left raw (the native cases).
- Pin: agent_runtime.py 4,333 -> 4,355 (+22), dated. User Guide unchanged: its only cut-off text is the budget summary's, which still holds.
- Gate prefix (Nit, mine, from round 9). StreamGate.result() always cut a trailing dangling fence, even when a call parsed. For 'A ' + two tags with no line end between them (adjacent or space-padded) + a call that parses, the gate streamed 'A ```tool_call' and result() then returned ('A', call): the live text was no longer the final text's prefix. The bridge resets the row, so nothing showed, but round 9's docstring, notes and property test said otherwise. result() now cuts only when no call parsed (the coordinator's first ruling). That corrects round 9's 'it strips whether or not a call parsed'. test_live_text_is_always_the_start_of_the_final_text now also runs both shapes over every chunking and every 2-cut; it is red under the always-cut version.
**Review round 11 (2026-12-23).**
- Cut-off-only reply (Minor, reviewer; the root cause of the kimi blank bubble). Round 10's empty-turn guard read the raw text, so a reply that was only a cut-off call passed it and carried on with no text. That lost a kept answer: 'The answer is 42.' plus an unoffered call, then such replies, ended RUN_DONE on '', where empty replies end RUN_STUCK on the kept answer (TASK-47849). It also wrote what TASK-26002 I2 says never to write: a blank STEP_MODEL, a blank final history row, and on kimi a FinalContinuation with empty content (the blank bubble). By the code, a sub-agent child returned ok with '' to its parent. The guard now reads the cut text, so such a reply is an empty turn before anything is recorded: asked again once, then RUN_STUCK, ending on the kept answer when there is one. (Corrected in round 12: this said 'or, with none, as two empty replies end', which holds only where an empty reply reaches the loop, as on a request with tools. On a request with no tools the gateway answers an empty reply with 'Provider returned no assistant content.' and the run ends done after one call, while two cut-off replies are asked again and end stuck; the User Guide sentence already said so.) The _phase_record_model_turn comment ('a turn reaching here has real text') is true again.
- The retry diagnostic says 'Reply from <provider> model <model> ended inside an unfinished tool call' rather than 'Empty response from ...'. No user-facing copy changed.
- The settled-path fallback from the coordinator's earlier ruling was dropped before commit. With the guard fix, the kimi bubble is no longer blank: a retry that answers shows the answer, and two such replies end the run stuck (the reply row renders 'Response failed.'), as two empty replies do on a request with tools; probe a1impl_r11_probe_guard.out.
- Mismatched final round (Nit, reviewer). A calls-free last round is cut with the reply only when it holds the reply as it came. Dropping that half of the condition left the suites green, and a round that already differed was rewritten to match and accepted. It is now pinned: such a round plus a cut-off reply still gives 'Provider continuation could not be persisted'.
- Tests (red at c3a8d01922 unless noted):
  - Tests/Agents/test_agent_runtime.py: test_a_reply_that_is_only_a_cut_off_call_is_an_empty_turn[again|answer] (round 10's test, flipped; it matches the empty-reply run step for step), test_a_kept_answer_survives_replies_that_are_only_a_cut_off_call[cut-off] (the [empty] case is the control).
  - Tests/Agents/test_empty_response.py: test_the_retry_diagnostic_says_why_the_reply_was_empty[cut-off], and test_an_empty_turn_never_persists_a_final_continuation now also runs [cut-off].
  - Tests/Agents/test_agent_service.py::test_a_child_whose_replies_are_only_a_cut_off_call_fails_its_spawn: the child ends stuck and the parent's tool result is failed.
  - Tests/Chat/test_console_continuation_review_fixes.py: test_a_reply_that_is_only_a_cut_off_call_is_asked_again and test_replies_that_are_only_a_cut_off_call_end_as_empty_replies_do, [kimi-final|plain]; at c3a8d01922 the kimi visible copy was '', with a completed blank row.
  - Tests/Agents/test_provider_continuation_runtime.py::test_a_cut_off_reply_never_rewrites_a_final_round_that_reads_otherwise: green at c3a8d01922, since it pins existing behaviour; it goes red under the mutation.
- Mutations, each red: the guard reading the raw text (10 tests); the diagnostic always 'Empty response'; the round-match half dropped.
- Pin: agent_runtime.py 4,355 -> 4,357 (+2), dated. User Guide (console/agent-runs-and-tools.md): one sentence says such a reply is asked again and two in a row end the run stuck, on any provider. Its other cut-off text covers only the budget summary, which still holds.
**Review round 12 (2026-12-23).**
- Stuck copy (coordinator's UX ruling). Round 11 changed the retry trace but left the terminal step on "2 consecutive empty responses ... retrying a deterministic fault", and the Console shows that step as "Agent run stuck: ...". So a model that twice ran out of output while writing a large file through a fenced call (the Build persona's main case) was told its replies were empty, with no next step. The run now counts how many turns of the empty streak were cut-off calls; the count restarts with each streak. The terminal summary then reads:
  - all cut off: "2 replies in a row from provider '<p>' model '<m>' stopped partway through a tool call, usually because they hit the model's output limit. Stopping rather than retrying again. Ask for smaller steps, or raise Max tokens in Chat settings ▸ Model and generation (Ctrl+O)";
  - mixed: "... were empty or stopped partway through a tool call. Stopping rather than retrying again. Ask for smaller steps, or raise ...";
  - all empty: unchanged, byte for byte.
- The setting is named as the app already names it (console_context_budget_copy.MAX_TOKENS_SETTING, the Console's 'Max tokens' field, "Longest reply the model may give, in tokens."). Console agent runs send that value on every model call (console_agent_bridge's per-call sampling fields), so raising it is a real remedy. The summary has no closing period, so the Console row "Agent run stuck: <summary>." ends with one period and has no doubled lead-in; pinned exactly.
- The once-retry is kept. Without a finish reason, a reply cut off by the output limit and one cut by a dropped stream look the same, and the latter may succeed on a retry.
- Sub-agent reason. A stuck child's reason never reached its parent: the inline spawn returned "sub-agent stuck: <kept text>" ("sub-agent stuck: " with none), and under the fleet wait_agents showed "sub-agent stuck". RunOutcome.stuck_reason (a stuck run's last error summary) now feeds both: inline "sub-agent stuck: <reason>", followed by a blank line and the kept text when there is one; fleet "sub-agent stuck: <reason>" (a kept answer still shows as the result, as before). This holds for every stuck child, not only cut-off ones; other statuses are unchanged.
- Tests (red at 3477bf01ce unless noted):
  - Tests/Agents/test_empty_response.py: test_the_stuck_copy_says_why_the_replies_were_empty[cut-off|cut-off-then-empty|empty-then-cut-off|empty] pins the exact summary and the exact composed row; [empty] is green at 3477bf01ce, being byte-identical. test_a_cut_off_reply_before_a_call_does_not_colour_a_later_streak is green at 3477bf01ce and pins the streak restart.
  - Tests/Agents/test_agent_service.py: test_a_child_whose_replies_are_only_a_cut_off_call_fails_its_spawn now pins the inline reason, and test_a_fleet_child_whose_replies_are_only_a_cut_off_call_reports_why pins the wait_agents report.
  - Tests/Agents/test_agent_runtime.py::test_on_a_request_with_no_tools_two_cut_off_replies_say_why (reviewer's point on commit 5): with no tools offered, the gateway turns an empty reply into its fallback copy, which ends done after one call, and passes a cut-off fence through as text. Two cut-offs end stuck on the cut-off reason; the exact composed row carries the kept answer after it. test_a_reply_that_is_only_a_cut_off_call_is_an_empty_turn now compares every step but the stuck summary.
  - Tests/Chat/test_console_continuation_review_fixes.py::test_the_stuck_row_says_why_the_replies_were_empty[cut-off|empty] pins the run state's visible copy and the Console SYSTEM row through the real controller; [empty] is green at 3477bf01ce.
- Wording (reviewer, on commit 5): the round-11 note said a run of cut-off replies with no kept answer ends 'as two empty replies end'. That is false on the no-tools path, where an empty reply gets the gateway's copy and ends done; corrected above, and the round-11 Console test's docstring now says it runs with tools.
- Mutations, each red: the old copy always (7 tests); the mixed case worded as cut-off (2); the streak restart dropped (1); the inline reason dropped (1); the fleet reason dropped (1).
- Pin: agent_runtime.py 4,357 -> 4,381 (+24), dated. User Guide (console/agent-runs-and-tools.md): the round-11 sentence now gives the row and what to do (smaller steps, or raise Max tokens), and says the first such reply is asked again.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
