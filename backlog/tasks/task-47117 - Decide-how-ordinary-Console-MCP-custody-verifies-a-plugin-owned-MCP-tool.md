---
id: TASK-47117
title: Decide how ordinary Console MCP custody verifies a plugin-owned MCP tool
status: In Progress
assignee:
- '@claude'
updated_date: '2026-12-17 12:00'
created_date: '2026-12-14 05:27'
labels:
- follow-up
- plugins
- mcp
priority: high
references:
- tldw_chatbook/Agents/ordinary_tree.py
- tldw_chatbook/Agents/mcp_tool_provider.py
- tldw_chatbook/Chat/console_provider_composition.py
- tldw_chatbook/Plugins/mcp_provider.py
- backlog/decisions/285-native-phased-agent-workflows.md
- backlog/decisions/162-managed-agent-plugins.md
- Tests/Chat/test_console_ordinary_tree.py
dependencies:
- TASK-47116
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-47116 (branch arch/bl-mcp-group-custody, 2026-12-14). Paths are under `tldw_chatbook/`.

**Why.** With an enabled managed plugin that has an MCP component (its own MCP server), every Console agent turn fails before its first model call: "Agent run failed: unexpected provider error (ordinary MCP maximum widened)". This holds even on the light tool surface, which does not offer the plugin's tools. TASK-47116 fixed the case of a plugin without an MCP component (a hook, skill or rule only); this one needs an owner decision, because no current rule lets the ordinary turn's MCP custody admit a plugin-owned tool.

What happens:
- `_compose_mcp_provider` (`Chat/console_provider_composition.py`) wraps the stock provider and each `PluginMCPProvider` in `MCPProviderGroup`.
- `OrdinaryTurn.bind_catalog` (`Agents/ordinary_tree.py`) receives the allow-list before the light surface narrows it, so every composed tool gets a custody check. A stock tool in the group is refused because `observe_controller_catalog_entry` admits only the exact stock `MCPToolProvider`. A plugin tool's catalog source is `plugin_mcp`, which no maximum holds ("ordinary provider maximum widened").
- The tree has refused plugin MCP entries since it was introduced (11d71e5db5, 2026-11-02). Until TASK-45929 such a send was refused earlier, at plugin hook preparation, so this never showed.

**A regression since v0.2.3 (code inspection only; v0.2.3 was not run).** v0.2.3 (f3aeb32fb3, 2026-10-02) already composed plugin MCP tools into `MCPProviderGroup` (f3316f7781, in `Chat/console_chat_controller.py`), but none of what refuses them today existed there:
- the ordinary-turn custody (`Agents/ordinary_tree.py`, `bind_catalog`; 11d71e5db5);
- its stock-type check (`observe_controller_catalog_entry`; 064d5cb014);
- plugin hook preparation (`Chat/console_plugin_hook_preparation.py`).

Neither commit is an ancestor of v0.2.3. So a released feature, plugin MCP tools in Console agent turns, plausibly stopped working on the way to the next release. While such a plugin is enabled, every agent send fails, not just its tool calls. The `[Unreleased]` CHANGELOG lists it under Known issues.

The rule in the way: ADR-285 Task8D2 says the final native collision wrapper/provider entry "must match original fields/hash/alias and captured selected maximum". The capture (`_project_definition_selection`) records each tool's stock alias, `mcp__<server>__<tool>`, including tools of plugin-owned servers. `PluginMCPProvider` offers the same definition under `plugin_mcp_<sha256(installation:component:tool)>` (`Plugins/host_references.owned_mcp_tool_name`), so it never matches. TASK-47116's negative control showed this: with a naive group unwrap, the captured plugin tool was still refused by the alias check ("ordinary MCP name source changed").

**Options.**
1. **Group-aware custody with a derived alias.** Resolve the member with `group.owners[tool_id]` and require that it is one of `group.providers`. Verify a stock member exactly as today. Verify a plugin member by:
   - its exact type, `PluginMCPProvider`;
   - its captured definition hash and source row (tool id, server key, raw name);
   - its `(snapshot.installation_id, mapping["component_id"])` being an owned row of the captured plugin maximum (`plugin_installation_id`, `plugin_component_id`);
   - its mapping's `definition_digest` matching the captured hash;
   - its offered name equalling `owned_mcp_tool_name(...)` of those captured values.

   Dispatch (`check_catalog_call`) re-observes and requires the same group, member, table, entry, snapshot and mapping objects. Plugin MCP tools then work in agent turns on the full surface. Cost: about 40 lines in `ordinary_tree.py`, and an ADR-285 amendment saying that a plugin-owned entry matches an alias derived from captured identity rather than the captured stock alias.
2. **Capture the owned alias.** The MCP capture also projects each plugin-owned tool's alias into `mcp_definition_sources`, so the existing "matches its captured alias" rule holds as written. Cost: the MCP capture would have to read the captured plugin maximum. That couples two captures ADR-285 keeps separate, and it is a larger change across the capture, witness and Goal paths.
3. **Deliberate refusal, narrowed.** Keep plugin MCP tools out of ordinary turns, but give them no receiving record instead of failing the turn: verify stock members as stock and skip `plugin_mcp` entries, so the tree refuses them only at dispatch. Light-surface sends with such a plugin then work. Cost: on the full surface the model is offered plugin tools whose every call is refused; this needs either an ADR note or a composition change that stops offering them.

Today's state (TASK-47116) is a fourth option: refuse the whole turn. It is pinned by `Tests/Chat/test_console_ordinary_tree.py::test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` and recorded in `Docs/Architecture/console.md` ("Failure behaviors").

**Owner decision (2026-12-17): option 1, group-aware custody with a derived alias, recorded as an ADR-285 amendment.**
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] The owner has chosen how an ordinary Console agent turn treats a plugin-owned MCP tool, and the choice is recorded in ADR-285 (or ADR-162)
- [ ] A Console agent send with an enabled plugin that has an MCP component no longer fails the whole turn, unless the owner chose that refusal
- [ ] Whatever is admitted stays bound to the captured maximum: a plugin tool outside it, a plugin tool offered under another plugin's name, and a definition swapped after the bind are refused (tests, each with a negative control)
<!-- AC:END -->

## Implementation Plan

ADR required: yes, an amendment to ADR-285 (owner decision 2026-12-17, option 1); no new ADR.

1. Red first: a journey test over the real composition (`_compose_mcp_provider` with a real plugin MCP component and its stdio server) and the real ordinary turn (`submit_draft` through `ConsoleAgentBridge`), light and full surface. On dev both fail with "ordinary MCP maximum widened" (or "ordinary provider maximum widened").
2. `Agents/ordinary_tree.py`: route `mcp` and `plugin_mcp` catalog sources to one MCP branch. Observe the entry through one helper that, for an exact `MCPProviderGroup`, resolves the member with `group.owners[tool_id]` and requires it to be one of `group.providers`. A stock member (exact `MCPToolProvider`) is verified as today. A plugin member (exact `PluginMCPProvider`) must also have: its mapping for the entry's tool id, `(snapshot.installation_id, mapping["component_id"])` an owned row of the captured plugin maximum, `mapping["definition_digest"]` equal to the captured hash, its source row (tool id, server key, raw name) as captured, and the offered name equal to `owned_mcp_tool_name` of the captured installation, component and raw name. Dispatch re-observes and requires the same group, member, table, entry, snapshot and mapping objects.
3. Replace `test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` with unit tests over a real-typed group: admitted plugin tool binds and dispatches; refused: a tool outside the captured maximum, a tool offered under another plugin's name, a definition swapped after the bind, a member not in `group.providers`, and a stock tool in a group still verified as stock. One negative control per check, run in a scratch copy and restored.
4. ADR-285 amendment (and its index row), `Docs/Architecture/console.md` Failure behaviors row, CHANGELOG `[Unreleased]` (Known issues entry becomes a Fixed line), User Guide grep.
5. Regression runs through run.sh: ordinary-tree, plugin and MCP group neighbours at `-n 4`, `Tests/Architecture` serially, `Tests/CI`, ruff F and `ruff_gate.py`, preflight.

