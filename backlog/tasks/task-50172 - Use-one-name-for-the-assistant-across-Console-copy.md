---
id: TASK-50172
title: Use one name for the assistant across Console copy
status: To Do
created_date: 2026-12-26 15:50
labels:
- console
- ux
- copy
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Filed 2026-12-26: the merge-gate review of PR #4296 found this finding had no task. The Console calls the thing the user talks to an Assistant, a Character, a Persona and an Agent in different places (critique Design Health row 4). A non-technical user cannot tell whether these are four things or one, so they cannot predict what a setting changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Console, its rail, its modals and the first-run wizard use one user-facing word for the assistant the chat talks to, and each of the other words appears only where it names a genuinely different thing
- [ ] #2 Where a different word must remain (a saved Persona, a sub-agent), the copy says how it relates to the assistant
- [ ] #3 A test pins the chosen word in the Console header, the model switcher and the approval card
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
