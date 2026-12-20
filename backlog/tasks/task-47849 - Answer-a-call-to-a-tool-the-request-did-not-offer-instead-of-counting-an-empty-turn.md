---
id: TASK-47849
title: Answer a call to a tool the request did not offer instead of counting an empty
  turn
status: To Do
created_date: 2026-12-19 21:09
labels:
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A model returned an fs_write tool call when the request offered no tools; the Console reported 'Agent run stuck: 2 consecutive empty responses' instead of telling the model the tool is unavailable. Real models hallucinate tool names. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A tool call naming a tool the request did not offer is answered to the model as unavailable (or reported to the user as such), not counted as an empty turn
- [ ] #2 The user-facing message, if the run stops, names the tool and why it was unavailable
- [ ] #3 Regression test covers an unoffered tool call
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
