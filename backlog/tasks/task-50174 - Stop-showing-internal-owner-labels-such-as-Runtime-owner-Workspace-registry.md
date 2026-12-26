---
id: TASK-50174
title: 'Stop showing internal owner labels such as ''Runtime owner: Workspace registry'''
status: To Do
created_date: 2026-12-26 15:52
labels:
- console
- workspaces
- ux
- copy
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. Past the first-run wizard the interface shows its own structure, for example 'Runtime owner: Workspace registry' (critique Design Specificity verdict). It tells the user nothing they can act on and makes the product read as a debugging console.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No user-facing surface shows a 'Runtime owner' line or another label that names an internal component: the Settings categories and their detail rows, the workspace views, Console and the ACP screen
- [ ] #2 Where the label explained something real (who can change a setting), the copy says that in user terms
- [ ] #3 A test pins that the workspace detail view contains no 'Runtime owner' text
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
