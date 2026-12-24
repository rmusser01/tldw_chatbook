---
id: TASK-47870
title: Show the active conversation in the Conversations rail section
status: Done
created_date: 2026-12-19 21:18
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Conversations rail section read 'No active conversation.' while a chat was active in the tab. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Conversations section reflects the active chat, or its wording says what it actually tracks
- [x] #2 Regression test pins it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the cause and record file:line here first (done, see Implementation Notes).
2. Derive `selected_summary` from every prepared row, not only the flat lane's, so the line names the active chat wherever it lives ("<title> - <workspace>" for a named workspace; the title for a character chat). The listed rows are unchanged.
3. Test (red first) in Tests/Workspaces/test_console_conversation_browser_state.py: an active named-workspace chat and an active character chat name themselves, the named row is still not listed in Chats, and with nothing selected the summary stays empty.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause, traced before any change:
- The section's summary line renders `browser.selected_summary or "No active conversation."` (tldw_chatbook/Widgets/Console/console_workspace_context.py:2365-2366).
- `build_console_conversation_browser_state` (tldw_chatbook/Workspaces/conversation_browser_state.py:559) first narrows the rows to the flat lane's own: `prepared_rows = tuple(row for row in all_prepared_rows if _belongs_to_chats(row))` (:610). `_belongs_to_chats` (:1083-1093) keeps only global or Default/unassigned, non-character rows. It then derives `selected_summary=_selected_summary(prepared_rows)` (:654) from that narrowed set. An active chat in a named workspace, which is how the walkthrough's folder build ran, or an active character chat is therefore never "selected" there. The summary came out empty and the widget fell back to "No active conversation." while that chat was open in the tab. The native rows do mark the active session selected (tldw_chatbook/UI/Console_Modules/workspace.py:3525), so the row data was right; the filter dropped it. `_selected_summary` (:1107-1122) already appends a real workspace label ("<title> - <workspace>"), so it was written to name chats outside the lane.

Fix: `selected_summary` is now derived from `all_prepared_rows` (conversation_browser_state.py:654), so the line names the active chat wherever it lives: "<title> - <workspace>" for a named workspace, the title for a character chat. The listed rows and every other projection are unchanged. "No active conversation." now appears only when no chat is selected.
- Test (red first: summary was ''): Tests/Workspaces/test_console_conversation_browser_state.py::test_an_active_chat_outside_the_flat_lane_still_names_itself. It covers an active named-workspace chat (still not listed under Chats), an active character chat, and no selection.
- Docs: sessions-tabs-workspaces.md (Conversations section paragraph).
- Base comparison: the Styled-harness reds in Tests/UI/test_console_rail_color_grammar.py (6) and Tests/UI/test_console_rail_width_budget.py (7) fail with the same node ids at base f8f53b7bbd (RecoveryRequired in the scratch profile).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
