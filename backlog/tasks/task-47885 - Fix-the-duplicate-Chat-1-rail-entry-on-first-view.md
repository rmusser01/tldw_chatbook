---
id: TASK-47885
title: Fix the duplicate 'Chat 1' rail entry on first view
status: Done
created_date: 2026-12-19 21:24
labels:
- console
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). On a fresh profile's first Console view the rail listed 'Chat 1' twice. Reproduce first; Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A fresh profile's first Console view lists each chat once
- [x] #2 Regression test covers first view
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a fresh-profile harness: the first-run harness from test_console_visible_turn_attention.py, via both exits (Start chatting, and Explore Home then Console), at 160x48 and 235x52. Read the painted rail.
2. Trace which two widgets paint "Chat 1".
3. Regression test (new file Tests/UI/test_console_rail_first_view.py, red on base): on the first view, the painted Conversations rail shows the one chat's title exactly once, for both exits.
4. Fix with the smallest rule. The active-chat summary line is not displayed when it would only repeat a selected row the list already shows. It still shows when it adds the workspace label, or when the selected row is filtered out or collapsed. The widget stays composed, so the existing pins on its id and text still hold.
5. Run the rail suites that pin the summary row; update the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on the base (dev 64e6b4b137 + task files) with a fresh-profile harness: the first-run harness in Tests/UI/test_console_visible_turn_attention.py, through both exits (Start chatting; Explore Home then Console), at 160x48 and 235x52. In every case the store held one session ("Chat 1", unsaved) and the painted rail showed "Chat 1" twice. The two lines are not two rows: `_console_conversation_browser_rows` was empty, and the browser listed the session once.

Cause: Widgets/Console/console_workspace_context.py:2364-2369 (`_compose_conversation_browser`). The active-chat summary Static `#console-workspace-selected-conversation` (TASK-23199 moved it here from the retired Sessions section) printed `browser.selected_summary`, which is the selected row's bare title (Workspaces/conversation_browser_state.py:1107-1122 drops the "Chats" bucket label). It sat directly above the Chats group's selected row, which carries the same title.

Fix: the summary is hidden (`display = False`, still composed) when an expanded section already shows a selected row with that exact title. It still shows when it adds something: a workspace label ("<title> - <workspace>"), or when the selected row is filtered out or its section is collapsed. The widget stays mounted, so the existing pins on its id, text and colour class hold.

Test: new Tests/UI/test_console_rail_first_view.py::test_first_console_view_lists_its_one_chat_once[start_chatting|explore_home] (bootstrap_profile, 235x52). It counts painted rail lines that contain the session title. Red on the base (2 == 1, both exits); green with the fix.

Rail suites (left_rail, workspace_context_rail, rail_sections, rail_width_budget, rail_color_grammar, context_rail_vocabulary, native_chat_flow_workspace, context_rail_merged_sections), -n 3, run alone: 222 passed, 31 failed. All 31 are in files with no bootstrap_profile marker, and under the scratch runner they raise RecoveryRequired raw_source_selection_changed. Those five files were then run with a temporary bootstrap_profile marker (not committed): 89 passed, 4 failed on the branch, and the same 4 node ids failed on the base file. They are test_session_rows_fit_inside_the_rail[size0|size1] (workspace label region), test_selected_row_rule_follows_every_marker_rule_in_source and test_fresh_rail_compose_applies_the_agent_status_class (an agent_fleet_section_state kwarg). This includes the summary pins test_the_active_chat_is_still_named_exactly_once_in_its_section, test_the_active_chat_is_still_named_in_the_rail and test_selected_conversation_line_is_marked_active_only_with_a_summary, which pass.

Docs: Docs/User_Guide/console.md left-rail bullet.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
