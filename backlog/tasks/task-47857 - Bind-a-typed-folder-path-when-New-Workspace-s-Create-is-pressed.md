---
id: TASK-47857
title: Bind a typed folder path when New Workspace's Create is pressed
status: Done
created_date: 2026-12-19 21:12
updated_date: '2026-12-19'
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
- [x] #1 Create binds a non-empty pending path through the existing folder validation, or shows its validation error inline and does not create
- [x] #2 Enter in the folder field adds the folder
- [x] #3 Regression tests cover pending-path create, invalid pending path, and Enter
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the three gaps first in Tests/Workspaces/test_workspace_create_modal.py: Create with a typed (not added) valid path binds it; Create with a typed invalid path shows the inline error and creates nothing; Enter in the folder field adds the folder.
2. Split `_add_folder` into `_pending_folder()` (reads and validates the field through `validate_folder_binding_path`) and `_remember_folder()` (queues the folder, runs the existing project-skills discovery, clears the field).
3. `_create` validates the pending path before it commits (an error stops Create with nothing created) and queues it just before binding, on both the first-create and retry paths; the automatic-Agent path re-validates after its async boundary as it already does for the name.
4. Bind `Input.Submitted` on the folder field to the same add handler.
5. Update the New Workspace dialog copy in Docs/User_Guide (settings.md, console/sessions-tabs-workspaces.md).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause confirmed on base 64e6b4b137: `_create` bound only `self._folders` (Widgets/workspace_create_modal.py:718) and only the Add folder button handler read the field (:416); the field had no `Input.Submitted` handler.

- `_add_folder` now also handles Enter in the folder field and is split into `_pending_folder()` (validate) and `_remember_folder()` (queue + existing `.SKILLS/` discovery + clear field), so Add, Enter and Create share one validation and one discovery path.
- `_create` validates a typed path before it sets `_committed`; a failure shows the validator's message inline and nothing is created. A valid path is queued right before binding, so the automatic-Agent path (which returns early and re-enters `_create` after provisioning) never queues it twice. The retry path ("Retry folders") also binds a newly typed path.
- Docs: Docs/User_Guide/settings.md and Docs/User_Guide/console/sessions-tabs-workspaces.md describe Enter and Create-time binding.
- Tests (Tests/Workspaces/test_workspace_create_modal.py): `test_create_binds_a_typed_folder_path_without_add_folder`, `test_create_with_an_invalid_typed_folder_shows_error_and_creates_nothing`, `test_enter_in_the_folder_field_adds_the_folder` -- all three red on base (bound_folders `()`, modal dismissed, no folder row), green after; the file's 33 tests pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
