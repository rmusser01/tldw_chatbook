---
id: TASK-47904
title: 'Say why a send carried no tools instead of ''Tools: N available'''
status: To Do
created_date: 2026-12-19 21:08
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The status chip read 'Tools: 3 available' while the request carried tools: []; the chip counts configured tools (Agents/plain_chat_tool_surface.py:495-523, published at Chat/console_chat_controller.py:16384) and hides at 0 after planning (Chat/console_display_state.py:1098-1107). A full-tools send carried 68 tools (~13.8k tokens of schema) with no cost shown.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the planned send carries fewer tools than configured, the chip says how many were sent and why (e.g. context window unknown or too small), reusing the existing small-window note
- [ ] #2 The chip or its tooltip shows the tool-schema size that will be sent
- [ ] #3 Regression tests cover zero-planned, compact-planned and full-planned sends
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
