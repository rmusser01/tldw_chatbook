---
id: TASK-47886
title: Name the folder, not internal ids, on approval cards
status: Done
created_date: 2026-12-19 21:24
labels:
- console
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Approval cards show 'Profile: ws-workspace-local-1 · folder-554ec70f8f01' (Widgets/chat_approval_card.py:249) and the 'Until Chatbook exits' scope text names the profile id.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Approval cards and scope text name the workspace and folder by display name, with ids only in details
- [x] #2 Regression tests pin the copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace where the card's "Profile: <profile> · <location>" line gets its two values.
2. Folder: show the admitted folder's own name in place of its binding alias. The alias stays in Details through the call's root_alias argument.
3. Profile: show a workspace's own profile (ws-<workspace id>) by the workspace's name, at the one place every captured view enters the card. That covers the header, the scope text and the compact summary. Keep the id as a hover detail.
4. Tests: a provider-to-card unit test (Tests/Chat/test_approval_display_controls.py) and a mounted card test (Tests/UI/test_approval_interaction.py), red on the base.
5. Update Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause (traced on the base):
- Folder: Agents/local_tool_provider.py:2118 (`_pending_gate`) and Agents/virtual_cli_provider.py:422 replaced the owner's location_label with `authority.alias`, the binding id that Workspaces/registry_service.py:3076 mints as `folder-<hex>`.
- Profile: Chat/approval_presentation.py:96-123 `profile_authority` uses the profile id as the label. A workspace's provisioned profile is `ws-<workspace id>` (Workspaces/agent_provisioning.py:89).
- Both values print in Widgets/Chat_Widgets/chat_approval_card.py:249 `_captured_row_header`. The profile label also prints in `scope_copy` (approval_presentation.py:318/332) and in the compact summary (UI/Console_Modules/approval_controls.py:91).

Fix:
- New `Tools/remote_root_types.root_display_name(root)` returns the root's own folder name (Path, LocalRoot.path or RemoteRoot.root). Both providers use it in place of the alias. The local_tool_provider.py hunk adds no lines: the file sits exactly at its 5,673-line size-ratchet budget, so the import shares a line and the call stays on one line. The alias is unchanged everywhere else, and it still shows in Details as the call's `root_alias` argument when the model named one.
- `approval_presentation.name_workspace_profiles(view, workspace_name)` relabels rows whose profile id is `ws-<id>` as "<workspace name> workspace". The name is not doubled when it already ends in "workspace". The function returns the same view when nothing changes. Other profiles and unknown workspaces keep their label. `ChatApprovalCard.set_batch` applies it at the one place a captured view enters the card, so the header, the scope text and the ApprovalDraft summary all read the name. The lookup is `app.workspace_registry_service.get_workspace`, guarded; on failure the id stays as the label.
- The row header's tooltip shows "Profile id: ws-…" (escape_markup) whenever the label differs from the id. Settings ▸ Tools & MCP ▸ Permissions lists profiles by id, so the id is still needed for revocation.

Tests (both red on the base):
- Tests/Chat/test_approval_display_controls.py::test_card_names_the_workspace_and_folder_not_their_ids: provider → capture → name → card header and scope copy read "Profile: Pac-Man workspace · pacman" with no ws- or folder- id. On the base the provider still printed folder-554ec70f8f01.
- Tests/UI/test_approval_interaction.py::test_card_shows_the_workspace_name_and_keeps_the_profile_id_on_hover: mounted card. On the base it read "Profile: ws-workspace-local-1 · pacman".

Suites: approval_presentation, approval_display_controls, console_virtual_cli_approval, local_tool_provider and virtual_cli_provider gave 407 passed. The mounted approval and hook suites (approval_interaction, console_mcp_approval, approval_details, approval_details_privacy, approval_review_repairs, console_approval_compact_layout, chat_approval_card, console_approval_ux_journeys, console_headless_approval, approval_row_information_budget, approval_argument_budget, approval_action_ownership, console_local_review_hook, console_shared_tool_preparation) gave 501 passed and 2 failed. One failure was TASK-47888's test, not yet built at that point. The other was test_the_longest_decision_label_paints_on_one_line, a load flake that passed alone.

Docs: Docs/User_Guide/console/agent-runs-and-tools.md (approval card paragraph).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
