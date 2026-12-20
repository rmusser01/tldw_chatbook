---
id: TASK-47860
title: Label folder access controls by action and state consistently
status: Done
created_date: 2026-12-19 21:14
updated_date: '2026-12-19'
labels:
- workspaces
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Workspaces shows a 'Read-only' button next to a [rw] folder (the action, read as a state); the Workspace Files inspector reads 'Viewing Pacman Game · Read-only access' directly above 'pacman-game · Read/write'. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Access toggles name the action ('Make read-only' / 'Allow write') and state badges name the state
- [x] #2 The Workspace Files header no longer contradicts the folder's access line
- [x] #3 Regression tests pin the labels
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the two contradictions to file:line and record them before changing behaviour.
2. Settings ▸ Workspaces folder and SSH rows: the row names the state in words ("Read-only" / "Read/write", matching Workspace Files) and the toggle names the action ("Allow write" / "Make read-only").
3. Workspace Files header: state the viewer's own guarantee instead of an access level, so it cannot contradict a folder's "Read/write" line.
4. Re-pin the existing tests that asserted the old labels ([rw]/[ro], "Read-only access") and add label assertions for both toggle states; update the Settings User Guide table row.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Causes (base 64e6b4b137):
- UI/Settings_Modules/workspace_folder_bindings.py:92 (folders) and UI/Screens/settings_screen.py:22408 (SSH folders) labelled the rw toggle "Read-only" -- the action, read as a state next to the raw "[rw]" badge (workspace_folder_bindings.py:85, settings_screen.py:22400).
- Widgets/Console/console_workspace_files_modal.py:358 hard-coded "Viewing <name> · Read-only access" (the inspector's own read-only guarantee) directly above each binding's real access label from UI/Console_Modules/workspace.py:1451 ("Read/write").

Changes:
- Folder and SSH rows read "<locator> · Read-only|Read/write · <status>"; toggles read "Allow write" / "Make read-only". settings_screen.py edits are in place (0 net lines; it is at its budget).
- Workspace Files header reads "Viewing <name> · This view never changes files".
- Docs/User_Guide/settings.md control table row updated.
- Tests re-pinned deliberately: Tests/UI/test_settings_workspaces_category.py::test_folder_bindings_add_toggle_remove_and_inline_errors (row state + both toggle labels), Tests/UI/test_settings_ssh_bindings.py (three "[rw]/[ro]" pins -> words, plus the rw toggle label), Tests/UI/test_console_workspace_files_modal.py::test_modal_shows_pinned_read_only_identity_and_loads_its_only_binding (header copy, with a Read/write binding beside it). Run: 62 passed + 2 SSH failures under load; both re-run alone green (`test_ssh_form_renders_and_submits_add_ssh_binding` failed before the changed lines, at the add call).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
