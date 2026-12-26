---
id: TASK-47857
title: Bind a typed folder path when New Workspace's Create is pressed
status: To Do
created_date: 2026-12-19 21:12
labels:
- workspaces
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). A path typed into the New Workspace folder field is silently discarded unless Add folder was pressed: _create binds only self._folders (Widgets/workspace_create_modal.py:717); only _add_folder reads the field (:416); Enter in the field does nothing. No test pins this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Create binds a non-empty pending path through the existing folder validation, or shows its validation error inline and does not create
- [ ] #2 Enter in the folder field adds the folder
- [ ] #3 Regression tests cover pending-path create, invalid pending path, and Enter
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
