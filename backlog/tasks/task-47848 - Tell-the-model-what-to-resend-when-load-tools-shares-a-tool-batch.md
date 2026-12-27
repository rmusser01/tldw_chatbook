---
id: TASK-47848
title: Tell the model what to resend when load_tools shares a tool batch
status: Done
created_date: 2026-12-19 21:09
labels:
- agents
priority: medium
assignee:
- '@claude'
updated_date: 2026-12-21 16:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A model batched load_tools with other calls and got only 'ERROR: call load_tools alone in its own tool batch' (Agents/agent_runtime.py:1455-1460, flag at :3168). The rule is deliberate; the error does not say nothing loaded, that the other calls ran, or which ids to resend. Pinned by Tests/Agents/test_install_skill_runtime_tool.py::test_load_tools_replaces_the_working_set_only_when_alone_in_its_batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The refusal states that nothing was loaded, that the other calls in the batch were handled separately (each has its own result), and to call load_tools alone next with the requested ids listed (amended 2026-12-22, review round 1: the other calls may be refused, denied, held by an emergency stop or not dispatched after a Stop, so 'ran' was not always true)
- [x] #2 The pinned test is updated deliberately and still enforces the alone-in-batch rule
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Parse the requested ids before the alone-in-batch refusal in _dispatch_load_tools.
2. Reword the refusal: nothing loaded, the other calls in the batch still ran, call load_tools alone next with the listed ids.
3. Update the pinned test deliberately (assert the new copy and that the working set is unchanged), keep the alone-in-batch rule enforced.
4. Update the Console user guide where it describes load_tools.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The alone-in-batch rule is unchanged (Agents/agent_runtime.py _phase_prepare sets load_batch_exclusive only for a one-call batch). _dispatch_load_tools now parses the requested ids before refusing, and the refusal reads: 'Nothing was loaded: call load_tools alone in its own tool batch. The other N call(s) in this batch still ran; see their own results. Next turn, call load_tools alone with ids [...]'. The 'other calls ran' sentence counts only non-load_tools calls, so a batch of two load_tools calls (both refused) does not claim anything ran; with no ids it says 'with the ids you need'.

Tests: the pinned test_load_tools_replaces_the_working_set_only_when_alone_in_its_batch now asserts the new copy for a mixed batch and a two-load batch, that the working set and the committed names stay unchanged, and that a lone call still loads. A new loop-level test (Tests/Agents/test_agent_service.py::test_load_tools_beside_another_call_says_what_to_resend) runs a native two-call batch through AgentService and checks the find_tools call ran and the refusal text reached the next request; it is red on cea07dab0e. Fenced text tool calls carry one call per reply, so the batch case is native-only.

agent_runtime.py measured 4,207; +4 -> 4,211, pin raised with a dated comment (owner rule). User guide: Docs/User_Guide/console/agent-runs-and-tools.md (compact fallback paragraph).

**Review round 1 (2026-12-22).** 'still ran' was not always true: the other calls can be refused, denied, held by an emergency stop, or never dispatched after a Stop. AC #1 was amended first, then the copy now reads 'The other N call(s) in this batch were handled separately; see their own results.' (same pinned tests, updated deliberately; the user guide sentence too).
**PR #4418 review fixes (2026-12-26, nit).** A comment in Tests/Agents/test_install_skill_runtime_tool.py still said "the rest of the batch still ran". It now matches the round-1 copy: "the rest of the batch was handled separately".
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
