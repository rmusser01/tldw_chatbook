---
id: TASK-47904
title: 'Say why a send carried no tools instead of ''Tools: N available'''
status: Done
created_date: 2026-12-19 21:08
labels:
- console
- agents
- ux
priority: high
assignee:
- '@claude'
updated_date: 2026-12-21 17:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The status chip read 'Tools: 3 available' while the request carried tools: []; the chip counts configured tools (Agents/plain_chat_tool_surface.py:495-523, published at Chat/console_chat_controller.py:16384) and hides at 0 after planning (Chat/console_display_state.py:1098-1107). A full-tools send carried 68 tools (~13.8k tokens of schema) with no cost shown.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the planned send carries fewer tools than configured, the chip says how many were sent and why (e.g. context window unknown or too small), reusing the existing small-window note
- [x] #2 The chip or its tooltip shows the tool-schema size that will be sent
- [x] #3 Regression tests cover zero-planned, compact-planned and full-planned sends
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Have the first-request planning callback publish a ToolSurfaceSelection (tools sent, their schema tokens, why fewer than the chat has) instead of a bare count; the logic lives in a new Chat/console_tool_chip.py.
2. Shortfall: a catalog tool the run allows that the request leaves out; reason from the send's context window (verified -> too small, else not yet known), the two cases the small-window note names.
3. The chip text: 'N offered · T tokens', 'N sent (why) · T tokens', 'none sent (why)'; the chip stays visible for a zero-tool send.
4. Tests through the real bridge: zero-planned (verified and unknown window), light safe-set, compact and full full-agent sends.
5. User guide; raise the console_display_state pin by its lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Approach.** The planning callback (console_agent_preparation, on_tool_surface_selected) used to publish a bare count. It now publishes a ToolSurfaceSelection built by the new Chat/console_tool_chip.py, which records three things:
- sent: the runtime and active schemas the request carries.
- schema_tokens: their size, measured with the same catalog_schema_tokens the planner uses.
- shortfall: set when a catalog tool the run allows is not among those sent. Its value comes from the send's context window: 'context window too small' when the window is verified, 'context window not yet known' otherwise.

ConsoleControlState.from_values renders the selection through selected_tools_text. Examples: 'Tools: 68 offered · 13.8k tokens', 'Tools: 3 sent (context window too small) · 412 tokens', 'Tools: none sent (context window not yet known)'. The chip now stays visible when a send carries no tools; it used to hide at 0. Only a chat with no tools at all still shows '—' and hides.

**Decisions.**
- AC#1 'reuse the small-window note': the status strip has no tooltip, since StatusSegment carries no tooltip field. So the chip uses the note's two cases, small and not-yet-known, as short phrases. It does not use the whole sentence.
- AC#2: the size is in the chip label itself, for the same reason.
- Reason when the window is unverified: an unverified window is planned at no more than 4,096 tokens, so 'not yet known' is the honest cause even when that small window is what dropped the tools.
- Size budget: chat_screen.py, at its budget, changed only one annotation. console_chat_controller.py also changed only an annotation. console_display_state.py grew by 4, and its pin went from 2,926 to 2,930 with a dated comment. The new logic sits in an unpinned module.

**Tests.** Tests/Chat/test_console_light_surface_context_meter.py:
- Zero-planned: test_tools_chip_names_a_tool_less_send_and_why, with a verified window and an unknown one.
- The light rung, three tools sent while four are configured: the updated test_review_tools_chip_uses_selected_request_count, which also covers zero sent.
- Compact and full full-agent sends: test_tools_chip_shows_what_a_full_agent_send_carries.

All failed before the change (an int has no sent attribute, and the chip was hidden). 197 passed across the meter, display-state, light-surface, status-chip and run-status files.

**Docs.** Docs/User_Guide/console/agent-runs-and-tools.md and Docs/User_Guide/console.md.

**Review round 1 (2026-12-22).** The pipeline is typed ToolSurfaceSelection end to end (TYPE_CHECKING imports in console_agent_bridge, console_agent_preparation, console_chat_controller and chat_screen), and the names that carried it no longer say count: ConsoleControlState.from_values(tool_surface=...), app.console_tool_surfaces, _publish_tool_surface, _console_tool_surface. The readers use getattr with a default, which is why chat_screen.py shrank by 3 lines (corrected 2026-12-26: the screen reader uses try/except AttributeError).
**PR #4418 review fixes (2026-12-26).**
- New end-to-end test, Tests/Chat/test_console_light_surface_context_meter.py::test_a_published_tool_surface_is_what_the_chip_shows_until_the_next_send. It uses a real ConsoleChatController and the real ChatScreen readers on a bare app stub. It publishes a ToolSurfaceSelection through _publish_tool_surface, reads it back through app.console_tool_surfaces and ChatScreen._console_tool_surface, and checks the chip label. Then it checks that _publish_mcp_inspector_counts pops only that session's surface, so the chip falls back to "Tools: N available".
- The console_display_state comment on tools_active is now true: emphasis is effective_tool_count > 0 until a send is planned. Net 0 lines.
- Correction to the size-budget note above: console_display_state.py went from 2,928 to 2,930 lines under its unchanged 2,933 pin. It did not go from 2,926 to 2,930, and no pin was raised. Correction to round 1: the screen reader reads app.console_tool_surfaces in try/except AttributeError, not getattr with a default.
- Nit, not done: select_tool_surface still measures the carried schemas itself. The planner keeps no per-set measurement to reuse. _first_request_plan_fits returns a bool and, on fenced runs, measures the whole system message, and the probe measures only the active schemas. Reusing them would mean new coupling: a measured field on FirstRequestSchemaPlan, set in Agents and read in Chat.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
