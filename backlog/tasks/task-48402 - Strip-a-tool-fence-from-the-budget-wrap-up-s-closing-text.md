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
updated_date: 2026-12-23 05:03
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
- Only fences the loop parses are cut (parse_fenced_tool_call); a malformed block is text the loop would not treat as a call either, so it stays.
- ID: backlog-py proposed TASK-47906 from this worktree, but that id was already held by an uncommitted task in the ux-A2-reasoning worktree, and origin/dev had reached 48341 (worktrees and refs: 48401), so the task was created with --id TASK-48402.
- Tests (red at 436f67a094 in a throwaway worktree): Tests/Agents/test_agent_runtime.py::test_a_budget_wrap_up_never_closes_on_a_tool_fence[prose-around|two-fences|only-fence-kept|only-fence-none]. Mutations: an unstripped wrap-up turns all four red; cutting only the first fence turns two-fences red. The reviewer's HELD-RUN-STUCK repro now ends on '' instead of the raw block.
- Pin: agent_runtime.py 4,315 -> 4,317 (+2), dated. User Guide: Docs/User_Guide/console/agent-runs-and-tools.md (agent run budget section) says what the closing summary shows.
- Files: tldw_chatbook/Agents/agent_runtime.py, Tests/Agents/test_agent_runtime.py, Tests/Architecture/test_module_size_ratchet.py, Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
