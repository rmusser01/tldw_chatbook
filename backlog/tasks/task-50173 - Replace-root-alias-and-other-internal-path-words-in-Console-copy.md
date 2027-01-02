---
id: TASK-50173
title: Replace root_alias and other internal path words in Console copy
status: To Do
created_date: 2026-12-26 15:51
labels:
- console
- ux
- copy
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. Tool cards, approvals and the Workspace Files view show internal words such as root_alias and 'Root source … 0 bytes' (critique Design Health row 2). A user reading them cannot tell which folder or file is meant, so they cannot judge what the assistant is about to touch. Related earlier work: TASK-25834.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No user-facing Console text shows root_alias, a binding alias or 'Root source'; each names the folder (its name, with its path where space allows) or the file
- [ ] #2 Copy that needs to say a path is outside every folder says so in plain words
- [ ] #3 A test pins the plain wording on a tool card and on an approval card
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
