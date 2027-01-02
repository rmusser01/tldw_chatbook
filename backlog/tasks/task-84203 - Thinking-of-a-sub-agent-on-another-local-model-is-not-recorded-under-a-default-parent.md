---
id: TASK-84203
title: >-
  Thinking of a sub-agent on another local model is not recorded under a default parent
status: Done
assignee: []
created_date: '2027-01-01 21:55'
labels:
  - console
  - agents
  - bug
priority: medium
dependencies:
  - TASK-84157
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console sub-agent that runs on another model of the parent's local provider (llama.cpp, vLLM, Ollama) had its separate reasoning field thrown away unless the parent's own thinking was displayable. With a default parent (no reviewed template, reasoning effort or model hint), Reasoning history set to Automatic, All or Current exchange therefore had nothing to send back to the sub-agent. Found in the review of TASK-84157.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Under a parent with the default capture, a sub-agent on another local model gets its own earlier thinking back with Automatic, All and Current exchange, and not with Off
- [x] #2 A local Kimi model's separate reasoning field stays unrecorded, as it is when the gateway resolves that model itself
- [x] #3 A model never receives thinking that another model produced, also when a preset fallback takes over
- [x] #4 Such a sub-agent's turn completes with Capture On and Capture Off
- [x] #5 A sub-agent on another model of a hosted provider is unchanged
- [x] #6 The agent's token count includes that thinking, also on a custom endpoint
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find out why an existing test pins the flag to False for another model.
2. Reproduce with the real gateway in front of a scripted local server.
3. Record by the sub-agent's own model rule, only where the run's config holds a local reasoning policy.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Why it was False:** the flag came with the original feature (`f043db12b7`), in the same edit that cleared the policy because template facts are not looked up again for another model. Neither that commit nor ADR-090 gives a reason not to record. The test that pins it, `test_child_inherits_policy_and_only_replays_its_own_calls`, runs a hosted parent (Groq), where False is right; it is unchanged and now guards #5.

- **Recording:** the Console adapter sets the flag from the sub-agent's own model when the run's config carries a reasoning policy. Only local models have one (TASK-84157), so thinking is never recorded without also knowing the saved setting.
- **One rule:** `records_structured_thinking` replaces the copies of the Kimi check in the gateway and in `resolve_reasoning_history`.
- **Token count:** the agent counted with the raw provider id. For a custom endpoint (`custom-ep:...`) that is not a local provider name, so the count left out thinking that the request carried. This is older, but this change would have made it common. The counts now use the execution provider, as the first-request plan already did.
- **Same limits as the parent's own model:** thinking in a sub-agent's one exchange cannot be dropped to make room, so a long run on a small context window can now reach the overflow refusal, and a single thought over the capture limit fails the call.

Left as it was: inline `<think>` text in a sub-agent's answer is still split by the parent's disposition. This replaces TASK-84157's note that a sub-agent's thinking is captured only when the parent's is displayable.

**Checked:** the new tests fail on `b68efa099f` and pass here, with the sub-agent on llama.cpp, vLLM and Ollama. In the real app, against a scripted llama.cpp server with Reasoning history on All, the sub-agent's second request carried its own thinking and the parent's never did; without the fix it carried none. Five neighbouring tests already fail on dev `d94cab24ea` and are not part of this: `test_resumed_child_retains_its_final_call_thinking_only` (four `child-model` cases) and `test_builtin_child_binds_its_own_native_continuation_under_custom_parent`.

Files: `Chat/console_streaming_request.py`, `Chat/local_reasoning.py`, `Chat/console_gateway_reasoning.py`, `Chat/console_provider_gateway.py`, `Agents/agent_request_execution.py`, `Agents/agent_service.py`, `Agents/code_review_history.py`, `Tests/Chat/test_console_subagent_reasoning_history.py`, `Tests/Chat/test_console_spawn_subagent_trace_capture.py`, `Tests/Chat/test_console_agent_call_thinking.py`.
<!-- SECTION:NOTES:END -->
