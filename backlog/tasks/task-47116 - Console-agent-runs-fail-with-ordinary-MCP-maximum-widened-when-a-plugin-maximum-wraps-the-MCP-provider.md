---
id: TASK-47116
title: "Console agent runs fail with \"ordinary MCP maximum widened\" when a plugin maximum wraps the MCP provider"
status: To Do
assignee: []
created_date: '2026-12-14 03:05'
labels:
- bug
- follow-up
- plugins
- mcp
priority: high
references:
- tldw_chatbook/Agents/ordinary_tree.py
- tldw_chatbook/Agents/mcp_tool_provider.py
- tldw_chatbook/Chat/console_provider_composition.py
- tldw_chatbook/Plugins/mcp_provider.py
- Tests/Chat/test_console_plugin_hook_agent_send_app.py
dependencies:
- TASK-45929
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45929 (branch arch/bl-plugin-hook-admission, base dev 5c38da67ab, 2026-12-14). Paths are under `tldw_chatbook/`.

**Why.** With an enabled managed plugin and the agent runtime on (the app's default), a Console send gets past plugin hook preparation once TASK-45929's fixes are in, and the plugin's SessionStart hook runs, but the agent run fails before its first model call: "Agent run failed: unexpected provider error (ordinary MCP maximum widened)". On dev the same send is refused earlier, at hook preparation, so this failure was hidden.

What happens, from a debug wrapper around `OrdinaryTurn.bind_catalog` in the mounted real app (`Tests/Chat/test_console_plugin_hook_agent_send_app.py`, default config, light tool surface):
- A plugin maximum (an owned row or a live `_plugin_requirement_ceiling`) makes `_compose_mcp_provider` (`Chat/console_provider_composition.py`, `if plugin_maximum is not None:`) wrap the stock provider in `MCPProviderGroup([provider, *plugin providers])`, even when the plugin has no MCP component.
- The catalog's chatbook MCP tools (`mcp__tldw_chatbook__chat_with_character`, `list_characters`, `create_character`, `update_character`) reach `bind_catalog` through a `CollisionFilteredMCPProvider` whose `_provider` is that `MCPProviderGroup`.
- `observe_controller_catalog_entry` (`Agents/mcp_tool_provider.py`) returns no entry unless `type(underlying) is MCPToolProvider`, so `bind_catalog`'s MCP branch (`Agents/ordinary_tree.py`) refuses with "ordinary MCP maximum widened".

Today the mounted send's facts are `result: [true, "Agent run failed: unexpected provider error (ordinary MCP maximum widened)"]`, `calls: 0` and `runs: []`: no agent run row is written. `test_app_agent_send_with_owned_plugin_hook_reaches_the_provider` xfails only on exactly that outcome (an imperative `pytest.xfail`); any other failure fails it.

History: the wrapping dates from f3316f7781 (2026-10-01); `observe_controller_catalog_entry` and its stock-type check arrived with 064d5cb014 on PR #3480's branch (merged 2026-11-11). Since then a plugin maximum on an ordinary agent turn was refused earlier, at hook preparation (TASK-45929), so this never showed.

Open question for the fix: how the ordinary turn's MCP custody (`bind_catalog`, `check_catalog_call`, `mcp_entries`) should verify a tool owned by a member of an `MCPProviderGroup`, stock or plugin-owned, without weakening the check for the stock provider. Also worth confirming: whether those four character tools should be offered under the light surface at all once the provider is a group.

**Changelog.** TASK-45929 added no CHANGELOG line, because a send with an enabled plugin still fails here in the app. When this is fixed, add one `[Unreleased] ▸ Fixed` line for both: such a send was refused with "Required hook initialization failed." (TASK-45929), and an agent reply that offered a plugin skill failed with "ordinary skill maximum widened" (fixed in TASK-45929 too).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] A Console send in the mounted real app with an enabled plugin and the agent runtime on reaches the provider and records a completed primary run (`test_app_agent_send_with_owned_plugin_hook_reaches_the_provider` passes without its conditional `pytest.xfail`; today its facts are `calls: 0`, `runs: []`, no run row at all)
- [ ] The ordinary turn's MCP catalog check still refuses a tool outside the captured MCP maximum, for the stock provider and for a plugin-owned MCP provider (tests)
- [ ] A test fails on dev and passes with the fix, with a negative control
<!-- AC:END -->
