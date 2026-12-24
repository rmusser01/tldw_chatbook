---
id: TASK-47848
title: Tell the model what to resend when load_tools shares a tool batch
status: To Do
created_date: 2026-12-19 21:09
labels:
- agents
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A model batched load_tools with other calls and got only 'ERROR: call load_tools alone in its own tool batch' (Agents/agent_runtime.py:1455-1460, flag at :3168). The rule is deliberate; the error does not say nothing loaded, that the other calls ran, or which ids to resend. Pinned by Tests/Agents/test_install_skill_runtime_tool.py::test_load_tools_replaces_the_working_set_only_when_alone_in_its_batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The refusal states that nothing was loaded, that the other calls in the batch ran, and to call load_tools alone next with the requested ids listed
- [ ] #2 The pinned test is updated deliberately and still enforces the alone-in-batch rule
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
