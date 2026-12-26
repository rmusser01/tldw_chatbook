---
id: TASK-47856
title: Apply tool-gate changes to open chats at their next send
status: To Do
created_date: 2026-12-19 21:12
labels:
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'Full agent tools (next chat)': turning it on did not affect the open chat, forcing a new tab. Trace and record the cause (file:line) before changing behaviour. Check for deliberate reasons (tool-surface stability, prompt caching) and record them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A gate change takes effect at the next send of an open chat, or the reason it cannot is recorded in an ADR and shown where the gate is changed
- [ ] #2 Regression test covers an open chat picking up a gate change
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
