---
id: TASK-47862
title: Point read-only and no-folder messages at the control that fixes them
status: Done
created_date: 2026-12-19 21:14
updated_date: '2026-12-19'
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
- [x] #1 Each message offers a direct action or deep link to the exact control (Settings ▸ Workspaces folder row / Allow write)
- [x] #2 The Workspaces pane recovery text matches its own controls
- [x] #3 Regression tests pin the copy and the navigation target
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace each message to file:line and record the causes.
2. Give the Settings ▸ Workspaces deep link (`navigate_settings_category`) a `focus` key: `add_folder` focuses the Add folder field, `allow_write` the first Allow write toggle; a workspace id alone opens that workspace's card. Add one poster helper (`open_workspace_settings`) next to it.
3. Console Show Files with no folder: say so and open that workspace's card on Add folder; the stale-route modal names its button "Add folder in Settings" and goes there; the Show Files tooltip and Index settings follow.
4. Tool locks: name the fixing control in the read-only / no-folder lock details, label the details modal's Settings button "Settings → Workspaces" for them and route it to the session's workspace with the matching focus.
5. write_file into a bound read-only folder: refuse with "Allow write" copy instead of the add-a-folder pointer (path_validation.py stays workspace-agnostic).
6. Workspaces pane Recovery line names the pane's own controls (in-place edit; settings_screen.py at budget).
7. Tests for the copy and every navigation target; User Guide updates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Causes (base 64e6b4b137):
- Show Files: UI/Console_Modules/workspace.py:247 (toast, no route), Widgets/Console/console_workspace_files_modal.py:269 (modal copy), Widgets/Console/console_workspace_context.py:2194 (tooltip) all said "Add one in Settings." with no way there; Index settings (workspace.py:1264) posted the bare category.
- Tool locks: Chat/console_tool_inventory.py:1017/1125 ("No admitted workspace folder is bound to this chat.") and :1024 ("Admitted workspace binding is read-only."); the details modal's only route was "Settings → Tools & MCP" (UI/Console_Modules/tools_inspector_wiring.py:1693), the wrong page for both.
- Pane: UI/Screens/settings_screen.py:2503 Recovery said switch/rename/archive in Console and create in Library, beside its own Create workspace…/Rename/Set active/Archive/Restore buttons.
- Utils/path_validation.py:162: Tools/file_operation_tools.py WriteFileTool validates against `allowed_file_roots(write=True)`, which leaves out read-only bindings, so a write into a bound read-only folder got "Need that folder? Add it to a named Workspace."
- Deep link: UI/Settings_Modules/workspace_folder_bindings.py `navigate_settings_category` only honoured workspace_id together with binding_id (focusing the index prefixes).

Changes:
- workspace_folder_bindings.py: `FOCUS_ADD_FOLDER`/`FOCUS_ALLOW_WRITE`, `open_workspace_settings(screen, workspace_id, focus=)`, and `navigate_settings_category` now opens the workspace's card for a workspace id alone and focuses `#settings-workspace-folder-path` or the first "Allow write" toggle; the binding_id route is unchanged.
- Console: no-folder Show Files notifies "No folders yet. Opening Settings ▸ Workspaces to add one." and posts the add_folder link; the modal's button reads "Add folder in Settings" when nothing is bound (copy "No folders yet. Press Add folder in Settings to bind one.") and Index settings opens that workspace's card; tooltip updated.
- Tool locks: `NO_FOLDER_LOCK_DETAIL` / `READ_ONLY_LOCK_DETAIL` name Settings ▸ Workspaces / Allow write; `WORKSPACE_FOLDER_LOCK_FOCUS` maps the two locks to the link focus; the modal button reads "Settings → Workspaces" for them and the dismiss handler opens the captured session's workspace with that focus (other locks keep Tools & MCP).
- WriteFileTool: when the write roots refuse but the read roots admit the path, returns "Refused: '<path>' is in a read-only workspace folder. Press Allow write on that folder in Settings ▸ Workspaces."; unbound paths keep the bind-a-folder pointer, so path_validation.py and the remote bundle copy are untouched.
- Recovery line: "Create workspace…, Rename, Set active, Archive (with Undo) and Restore are on this page" (0 net lines in settings_screen.py).
- Docs: Docs/User_Guide/console.md, Docs/User_Guide/settings.md.
- Tests (all 9 node ids red on base 64e6b4b137 for the right reason, green on head; written alongside the code rather than strictly first, then checked against base source): `Tests/UI/test_settings_workspaces_category.py::test_workspace_deep_links_focus_the_fixing_control` (recovery copy + add_folder/allow_write focus); `Tests/UI/test_console_tools_inspector_wiring.py::test_workspace_folder_lock_settings_button_opens_that_workspace` (3 params: read-only, no folder, kill switch keeps Tools & MCP); `Tests/UI/test_console_tools_inspector_section.py::test_tool_details_modal_toggle_clear_override_escape_and_markup_safety` (button label); `Tests/UI/test_console_workspace_controller.py::test_workspace_files_no_folder_blocks_but_stale_available_request_opens_recovery` (toast + link); `Tests/UI/test_console_workspace_files_integration.py::test_typed_stale_files_routes_open_pinned_empty_recovery_without_activation` (modal copy + button); `Tests/Tools/test_file_tools_workspace_roots.py::test_write_in_ro_folder_points_at_allow_write_not_add_folder`.
- Related files (9 files, 297 tests): green except load flakes that pass alone; `test_shipped_css_four_size_routes_keep_read_only_console_fingerprint[size1]` fails the same way on base under xdist load.

Review fixes (2026-12-20):
- Show Files navigated to Settings even when the visit resolution was None. `_resolve_workspace_files_visit` now returns "default", "archived" or None (unreadable: no registry, missing workspace, storage error). `refuse_workspace_files` (workspace_folder_bindings.py) maps each to copy, and opens Settings only where the fix is there: no folders → Add folder; Default → "Folders belong to a named workspace. Create one in Settings ▸ Workspaces to add a folder." and Create workspace…. Archived and unreadable workspaces get honest copy and no navigation. UI/Console_Modules/workspace.py shrank by 5 lines (9,229 to 9,224).
- `open_workspace_settings` maps a Default/None workspace with an add-folder or create focus to the category with the new `FOCUS_CREATE_WORKSPACE`, which focuses `#settings-workspace-create`. So the tool-lock Settings button from a Default chat lands on Create workspace, and `NO_FOLDER_LOCK_DETAIL` now says folders belong to a named workspace.
- write_file: the run freezes its write roots, so Allow write pressed mid-turn does not widen the turn. If the registry already grants writes there (`allowed_file_roots(..., as_bound_now=True)`, used only to choose the copy), the refusal reads "... was read-only when this turn started. Its folder now allows writes; the change applies from the next turn."
- Tests (red on e472f719c2, green after): `test_show_files_deep_links_only_where_settings_can_fix_it` (5 cases), Default/None cases of `test_workspace_folder_lock_settings_button_opens_that_workspace`, the create-workspace focus in `test_workspace_deep_links_focus_the_fixing_control`, `test_write_after_allow_write_mid_turn_says_next_turn`.
Re-review fixes (2026-12-20):
- Folder lock's Settings button: `open_folder_lock_settings` (UI/Settings_Modules/workspace_folder_bindings.py) reads the workspace first. A chat with no session uses the active workspace (it used to land on Create workspace even with a named workspace active). An archived, deleted or unreadable workspace gets the shared refusal copy and opens nothing, since its card has no folder controls. Tests: `test_workspace_folder_lock_settings_button_opens_that_workspace` gains no-session-named-active, archived, missing and unreadable cases (all four red before the fix).
- A deleted workspace has its own refusal reason, "missing" ("This workspace no longer exists, so it has no folders."), instead of "Try Show Files again", which could never work. The shared copy no longer names Show Files: archived ends "to use its folders", unreadable says "Try again". `test_show_files_deep_links_only_where_settings_can_fix_it[missing]` pins it. settings.md and console.md updated.
- Final review: a Console session spells Default as `"global"` (`CONSOLE_GLOBAL_WORKSPACE_ID`), so a no-folder lock in an ordinary chat was told the workspace "no longer exists". Every Default check on this branch (Show Files entry, `open_workspace_settings`, `open_folder_lock_settings`) now goes through `normalized_console_workspace_id` (`is_default_workspace`). The lock helper takes the session itself (None means the active workspace) and tolerates a missing app instance. Tests: a `"global"` case for Show Files and for the lock (a real `ConsoleChatSession`), and `test_folder_lock_settings_button_without_an_app_instance_does_not_raise`; all three were red before the fix.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
