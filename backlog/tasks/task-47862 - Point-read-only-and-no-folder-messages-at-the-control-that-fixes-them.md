---
id: TASK-47862
title: Point read-only and no-folder messages at the control that fixes them
status: To Do
created_date: 2026-12-19 21:14
labels:
- workspaces
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Messages name a destination without a way there: 'No local folders are attached. Add one in Settings.' (Show Files); the read-only lock line 'Admitted workspace binding is read-only.' (Chat/console_tool_inventory.py:1024, settings_editable flag unused); the Workspaces pane recovery text says to create workspaces in Library next to its own Create button; Utils/path_validation.py:162 says 'Add it to a named Workspace' for an already-bound folder.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each message offers a direct action or deep link to the exact control (Settings ▸ Workspaces folder row / Allow write)
- [ ] #2 The Workspaces pane recovery text matches its own controls
- [ ] #3 Regression tests pin the copy and the navigation target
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
