---
id: TASK-47860
title: Label folder access controls by action and state consistently
status: To Do
created_date: 2026-12-19 21:14
labels:
- workspaces
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Workspaces shows a 'Read-only' button next to a [rw] folder (the action, read as a state); the Workspace Files inspector reads 'Viewing Pacman Game · Read-only access' directly above 'pacman-game · Read/write'. The cause named here is the walkthrough's reading of a symptom; it has not been traced to code yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Access toggles name the action ('Make read-only' / 'Allow write') and state badges name the state
- [ ] #2 The Workspace Files header no longer contradicts the folder's access line
- [ ] #3 Regression tests pin the labels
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
