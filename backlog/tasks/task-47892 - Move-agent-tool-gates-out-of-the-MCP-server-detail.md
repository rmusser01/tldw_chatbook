---
id: TASK-47892
title: Move agent tool gates out of the MCP server detail
status: Done
created_date: 2026-12-19 21:26
labels:
- mcp
- agents
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Full agent tools and the built-in tool gates live in Settings ▸ Tools & MCP ▸ Servers ▸ the built-in MCP server's detail (UI/MCP_Modules/mcp_servers_mode.py:1459-1520, docstring calls it an accepted UX trade-off), under '◦ Off (opt-in) … Turned off — open to enable', which refers to exposing the MCP server to external clients.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Agent tool gates have their own clearly named place, separate from the external MCP server's on/off
- [x] #2 Existing deep links and docs point to the new place
- [x] #3 Pinned tests are updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Scope per the coordinator: the gates stay in one place (the hub's built-in-row detail, CLAUDE.md "the hub is the only gate surface"); this task makes them findable from Settings ▸ Tools & MCP's first screen. The coming folder-mode design decides where folder tools are switched.
1. TDD: pin a "Tool gates" button on the Servers overview that selects the built-in row and lands focus on the first gate, and hides when no built-in row is listed.
2. Add the button to `MCPServersMode` (overview toolbar), the selection + focus-on-render, and nothing else in the detail.
3. Repoint `TOOL_GATES_PANE_PATH` and every doc/copy that spelled "Servers ▸ built-in row ▸ Tool gates" to "Settings ▸ Tools & MCP ▸ Tool gates"; re-pin the path tests deliberately.
4. Explain in mcp.md that the gates are separate from the built-in server's enable/expose switches.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The agent tool gates are now one press from Settings ▸ Tools & MCP's first screen: a **Tool gates** button in the Servers overview's toolbar (beside Add server and Import…) selects the built-in row and lands focus on the first gate (Full agent tools leads the group). Every path that spelled the old route now says "Settings ▸ Tools & MCP ▸ Tool gates".

Scope (coordinator's brief): one gate surface. CLAUDE.md names the hub's built-in-row detail as the only gate surface, so the gates were not copied or moved; the button links to them. The coming folder-mode design decides how folder tools reach chats without the global switch, so a dedicated gates mode or pane was not built here.

Cause: the gates render only inside `MCPServersMode`'s built-in-row detail (mcp_servers_mode.py `_tool_gate_widgets`, docstring "accepted UX trade-off"), and nothing on the overview pointed at them. The row's badge ("Off (opt-in)") describes exposing the server to outside MCP apps, so the gates looked off with it.

Changes:
- `UI/MCP_Modules/mcp_servers_mode.py`: the button (shown only while a built-in row is listed), its press posts `ServerRowSelected(builtin)` and flags the next toggle-group rebuild to focus the first gate.
- `Agents/builtin_tool_gate.py`: `TOOL_GATES_PANE_PATH` = "Settings ▸ Tools & MCP ▸ Tool gates" (the Permissions legend breadcrumb, refused-stream copy, setup Summary and light-surface note read it).
- `Widgets/settings_agents_panel.py` copy and the `plain_chat_tool_surface.py` docstring: same path.
- Docs: mcp.md explains the button and that the gates are separate from the built-in server's enable/expose switches; First_Run_Setup.md, settings.md, watchlists-quickstart.md and three console/ pages use the new path.

AC#2: there was no code deep link into the gates, only the path copy above; all of it now names the new place.

Tests: `Tests/UI/test_mcp_servers_mode.py::test_overview_tool_gates_button_opens_the_builtin_detail_at_its_gates` and `::test_overview_tool_gates_button_hides_without_a_builtin_row` (both red before the change). Pins re-pinned on purpose: `Tests/Agents/test_builtin_tool_gate.py::test_tool_gate_breadcrumb_names_the_tool_gates_pane`, the path assert in `Tests/Wizards/test_first_run_setup_state.py`, and the legend fixture text in `Tests/UI/test_mcp_permissions_mode.py`.
Review r1 (2026-12-20):
- The path is now "Settings ▸ Tools & MCP ▸ Servers ▸ Tool gates" everywhere: `TOOL_GATES_PANE_PATH` (shown in the Tools-mode empty state and the Permissions legend), the plain_chat_tool_surface docstring, the 7 User Guide pages and 3 test pins. The button lives only in Servers mode.
- The button is always shown. The built-in row exists only under the Local source (`_collect_snapshots`), so in Server the press posts `MCPRail.SourceChanged("local")` and then `ServerRowSelected(BUILTIN_SERVER_KEY)`, which the workbench handles in order. mcp_workbench.py is unchanged (2 lines of size headroom).
- The focus flag is taken by the first detail with a snapshot after the press, gates or not, so no later visit lands on Full agent tools. It survives the overview pass of the source switch.
- Tests: `Tests/UI/test_mcp_servers_mode.py::test_overview_tool_gates_button_lands_on_the_gates_from_either_source[local|server]` runs the real WorkbenchApp path ([server] red before: the button was hidden). `::test_a_tool_gates_press_never_lands_focus_on_a_later_visit` was red before (the flag stayed set). They replace the canvas-only `test_overview_tool_gates_button_opens_the_builtin_detail_at_its_gates` and `test_overview_tool_gates_button_hides_without_a_builtin_row` (the button no longer hides).
Review r2 (2026-12-20): the button's tooltip now ends "With Source on Server, it switches Source to Local." (constant text), since the press changes Source. The either-source test asserts it (red before), and it now applies the same settings stubs as test_mcp_workbench.py through a shared `stub_workbench_settings(monkeypatch)` helper; that module's autouse fixture calls the same helper.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
