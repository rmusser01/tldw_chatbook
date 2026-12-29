---
id: TASK-50178
title: Show the server-detected context window in Settings instead of 'nothing detected'
status: To Do
created_date: 2026-12-26 15:55
labels:
- console
- settings
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. Settings shows 'override · nothing detected' for the context window even after a send has learned the server's window (critique P0 1). The user cannot see the value the Console is planning with, so they type an override they do not need, and TASK-47843's acceptance criteria never required Settings to show it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Once the server has reported a window for the configured model, Settings shows that value and says it came from the server
- [ ] #2 Before any report, Settings says the window is not known yet and when it will be checked, instead of 'nothing detected'
- [ ] #3 An override shows next to the detected value, so the user can see which one applies
- [ ] #4 Tests pin the three states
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
