---
id: TASK-47861
title: Pluralize workspace folder counts
status: Done
created_date: 2026-12-19 21:14
updated_date: '2026-12-19'
labels:
- settings
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Settings ▸ Workspaces lists 'Pacman Game (active) - 1 folders' (UI/Screens/settings_screen.py:21903).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Folder counts read '1 folder' / 'N folders', reusing an existing plural helper
- [x] #2 Regression test pins both forms
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin both forms first: a Settings ▸ Workspaces test with one 1-folder and one 2-folder workspace.
2. Reuse the workspace domain's existing helper (Workspaces/display_state.py `_plural`, already used for the Console's "Private scratch + N folders"): make it public as `plural_label` and use it in the list row. settings_screen.py already imports display_state, so the change is in place (0 net lines; the screen is at its budget).
3. Update the count wording in Docs/User_Guide/settings.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: UI/Screens/settings_screen.py:21903 formatted `f"... - {folders} folders"` for every count.

- Reused Workspaces/display_state.py's existing `_plural(label, count)` (renamed public `plural_label`, docstring added; its one in-module caller updated) rather than a new helper. settings_screen.py: the existing display_state import line gains the name, and the row f-string uses it -- 35,046 lines before and after.
- Docs/User_Guide/settings.md names both forms.
- Test: Tests/UI/test_settings_workspaces_category.py::test_workspace_rows_pluralize_folder_counts -- red on base (the 1-folder row ended " - 1 folders"), green after; Tests/UI/test_console_workspace_details_tray.py (the helper's other user) passes unchanged.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
