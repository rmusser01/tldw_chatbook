---
id: TASK-84157
title: >-
  Sub-agents on another local model ignore the saved Reasoning history setting
status: Done
assignee: []
created_date: '2027-01-01 20:12'
labels:
  - console
  - agents
  - bug
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With Reasoning history saved as Off or Current exchange and the conversation on Auto, a sub-agent that runs on another model of the parent's local provider still got all of its own earlier thinking back. The agent's own config has used the saved setting since PR #4457, so the token count and the request also disagreed. Found in the review of TASK-78417; the gap is older than that work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The request of a sub-agent on another model of the parent's local provider follows the saved setting: Off, Current exchange, All, and a per-model override
- [x] #2 The conversation's Include and Exclude still win over the saved setting
- [x] #3 A sub-agent's request never carries thinking that another model produced
- [x] #4 A preset fallback to another model of the same local provider follows the saved setting for that model
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Drive the real Console bridge and request preparation with a resumed child, and confirm the fault in the messages that would be sent.
2. Pass the policy already on the run's config to the Console adapter, which used to drop it for another model.
3. Give live fallback targets the same policy.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The run's config already held the right policy (PR #4457), but the Console adapter dropped it whenever the call named another model, and no policy means "replay everything". The config's policy now travels with a routed call and the adapter uses it for that model. Calls on the parent's own model are unchanged, and another provider is still resolved again by the gateway.

- **Live fallback:** `_build_for_candidate` had the same gap and now resolves the policy for the fallback's own provider, endpoint and model. It pins text tool calls, because the chain has already projected the history that way.
- **Include and Exclude:** they already won in the request but not in a child's token count. `resolve_child_reasoning_replay` takes the parent's policy, so a mode the conversation set reaches children and fallbacks in both places.
- **Current exchange and resume:** a message to a finished sub-agent continues its one exchange, so Current exchange keeps the same thinking as All there. That was already so for a sub-agent on the parent's model.

Left as they were: a sub-agent's thinking is captured only when the parent's is displayable; template facts are not looked up for a sub-agent's model, so Automatic means the server default there; a fallback to the parent's own model uses the parent's policy; and a hosted agent between two local ones loses Include or Exclude in the token count, not in the request.

Files: `Chat/console_streaming_request.py`, `Agents/agent_request_execution.py`, `Agents/agent_routing.py`, `Agents/agent_service.py`, `Agents/agent_native_execution.py`, `Agents/agent_run_tools.py`, `Tests/Chat/test_console_subagent_reasoning_history.py`, and the chat-basics User Guide page.
<!-- SECTION:NOTES:END -->
