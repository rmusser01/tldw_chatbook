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
updated_date: 2026-12-23 07:44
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
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
