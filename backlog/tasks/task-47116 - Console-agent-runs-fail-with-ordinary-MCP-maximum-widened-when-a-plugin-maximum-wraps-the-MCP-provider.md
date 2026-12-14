---
id: TASK-47116
title: "Console agent runs fail with \"ordinary MCP maximum widened\" when a plugin maximum wraps the MCP provider"
status: Done
assignee:
- '@claude'
updated_date: '2026-12-14 05:50'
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
- [x] A Console send in the mounted real app with an enabled plugin and the agent runtime on reaches the provider and records a completed primary run (`test_app_agent_send_with_owned_plugin_hook_reaches_the_provider` passes without its conditional `pytest.xfail`; today its facts are `calls: 0`, `runs: []`, no run row at all)
- [x] The ordinary turn's MCP catalog check still refuses a tool outside the captured MCP maximum, for the stock provider and for a plugin-owned MCP provider (tests)
- [x] A test fails on dev and passes with the fix, with a negative control
<!-- AC:END -->

## Implementation Plan

ADR required: not for the stock fix (see step 3 for the plugin MCP part).

1. Base probe on d6143904e0: the mounted send's facts are `result: [true, "Agent run failed: unexpected provider error (ordinary MCP maximum widened)"]`, `calls: 0`, `runs: []`; the plugin is hook-only (`owned_rows: ["hook"]`).
2. Root cause: `_compose_mcp_provider` wraps the stock provider in `MCPProviderGroup([provider])` for any plugin maximum, even with no plugin MCP component, and the ordinary turn's MCP custody (`observe_controller_catalog_entry`) admits only the exact stock type. Fix at the source: wrap only when a `PluginMCPProvider` was composed. A one-member group behaves like its member, so nothing else changes. Grep every `_compose_mcp_provider` caller and every `MCPProviderGroup` consumer.
3. A real plugin MCP component still yields a group. ADR-285 Task8D2 requires each final MCP entry to match its captured alias, which a plugin-owned alias (`plugin_mcp_<hash>`) never does, and the tree has refused plugin MCP entries since 11d71e5db5. Admitting them is a new custody rule, so it goes to the owner as a follow-up with options; until then the refusal stays (fail closed) and is pinned and documented.
4. Tests first: the mounted test without its xfail (red on base); unit tests of `bind_catalog`/`check_catalog_call` over a real composed stock provider and a real-typed `PluginMCPProvider` in a group: a tool outside the captured maximum is refused for both. Negative controls for each.
5. Regression sets, `Tests/Architecture`, ruff, preflight; CHANGELOG line if AC1 holds; docs and follow-up.


## Implementation Notes

**Root cause.** `_compose_mcp_provider` (`Chat/console_provider_composition.py`) wrapped the stock provider in `MCPProviderGroup` whenever a plugin maximum existed, even when no snapshot had an MCP component, so a hook-only plugin produced `MCPProviderGroup([stock])`. The ordinary turn's MCP custody admits only the exact stock type (`observe_controller_catalog_entry`, `Agents/mcp_tool_provider.py:2573`, `type(underlying) is MCPToolProvider`), so `OrdinaryTurn.bind_catalog` (`Agents/ordinary_tree.py:561-580`) refused chatbook's own MCP tools with "ordinary MCP maximum widened". The custody check was right: the group changed the provider's type without changing what it does.

**Fix (no ADR).** Wrap only when a `PluginMCPProvider` was composed (`if len(providers) > 1`). The plugin authority is still visited (`component_snapshots`) and the ownership checks still run. A one-member group behaved like its member, so the stock provider now reaches custody unchanged. Callers checked:
- every `_compose_mcp_provider` caller: agent request providers, hook admission (`prospective_hook_mcp_kwargs`), workflow preparation, Goals, and the explicit plugin test, which already raised `plugin_test_connection_not_admitted` for a group without a plugin member and raises the same for the bare provider;
- every `MCPProviderGroup` consumer (`Plugins/hooks.py`, `hooks_v2/mcp_executor.py`, `plain_chat_tool_surface.py`, `console_tool_override_enforcement.py`): each already handles a bare provider.

`check_catalog_call` and `mcp_entries` make the same stock-type assumption, but they only ever see records that `bind_catalog` created, and `bind_catalog` refuses any group first. Neither is changed.

**Open question (a): how custody verifies a group member. Not decided here: TASK-47117, owner decision.** A real plugin MCP component still yields a group, and every Console agent turn with one still fails at `bind_catalog`:
- a stock tool in the group: "ordinary MCP maximum widened";
- a plugin tool: its catalog source is `plugin_mcp`, which no maximum holds, so "ordinary provider maximum widened".

The tree has refused plugin MCP entries since it was introduced (11d71e5db5). ADR-285 Task8D2 requires the final entry to "match original fields/hash/alias". The capture records each tool's stock alias, including tools of plugin-owned servers, while `PluginMCPProvider` offers `plugin_mcp_<hash>`. Negative control NC-P below shows that alias check is what refuses a captured plugin tool even under a naive group unwrap. Admitting plugin tools therefore needs a new custody rule (an ADR amendment). TASK-47117 lists three options with their costs and recommends none over the others. The interim refusal is pinned by a test, recorded in `Docs/Architecture/console.md` ("Failure behaviors") and listed under the CHANGELOG's `[Unreleased]` Known issues.

By code inspection it is a regression since v0.2.3 (f3aeb32fb3); v0.2.3 itself was not built or run. v0.2.3 already composed plugin MCP tools into the group (f3316f7781). But neither the ordinary-turn custody (11d71e5db5) nor its stock-type check (064d5cb014) is an ancestor of v0.2.3, and v0.2.3 had no plugin hook preparation either. TASK-47117 says so too.

**Open question (b): should chatbook's four character tools be offered under the light surface? No, and they are not, group or not.**
- `user_mcp_tool_names` drops the `builtin:tldw_chatbook` server through `server_key_for`, which `MCPProviderGroup` answers per owner (`Tests/Chat/test_console_light_tool_surface.py::test_a_plugin_group_keeps_user_servers_but_not_plugin_or_builtin_tools`).
- They reach `bind_catalog` only because it binds the allow-list before the light surface narrows it (`console_agent_bridge.py:5007` runs before `apply_first_request_light_surface` at :5185). ADR-285 (2026-11-14) keeps composition unchanged there, so the record is expected.
- In the mounted app the default send offers none of them (`offered_chatbook_mcp: false`). With `[tools] full_agent_tools_enabled=true` (a control probe, not committed) they are offered and the send still completes: `calls: 1`, `runs: [["primary", "done"]]`.

**Tests.**
- `Tests/Chat/test_console_plugin_hook_agent_send_app.py`: the conditional xfail is gone. The test asserts the send is accepted without failure copy, `calls >= 1`, `runs == [["primary", "done"]]`, and that no `mcp__tldw_chatbook__` tool was offered. Head facts: `result: [true, "plugin reply"]`, `calls: 1`, `runs: [["primary", "done"]]`, `hook_ran: true`, `offered_chatbook_mcp: false`.
- `Tests/MCP/test_console_snapshot_source_contracts.py::test_plugin_maximum_without_an_mcp_component_keeps_the_stock_provider`: real controller and MCP service over `snapshot_case`, with a hook-only plugin authority. The composed provider is the exact `MCPToolProvider`, and the authority was visited.
- `Tests/Chat/test_console_ordinary_tree.py::test_mcp_catalog_check_refuses_a_stock_tool_outside_the_captured_maximum` (AC #2, stock): a real composed `MCPToolProvider` and a maximum projected by the real `_project_definition_selection`. An uncaptured tool and an edited definition are refused at bind, each outcome recorded in one table. A definition swapped after the bind is refused at dispatch.
- `...::test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` (AC #2, plugin): `MCPProviderGroup([stock, PluginMCPProvider])`, the real type with its renamed table. The test records each tool's outcome: the plugin tool outside the maximum, the plugin tool inside it and the stock tool in the group are all refused.

**Evidence** (base = d6143904e0, PR #4217's head; every mutation was restored and `git diff --stat` checked afterwards):

| Run | Result |
|---|---|
| Base, mounted file (old test) | 1 passed, 1 xfailed on exactly the TASK-47116 outcome |
| Base source, mounted test without xfail | red: `result: [true, "Agent run failed: unexpected provider error (ordinary MCP maximum widened)"]`, `calls: 0`, `runs: []` |
| Head, mounted file | 2 passed |
| NC-A: fix reverted, composition test | red: `MCPProviderGroup is MCPToolProvider` false |
| NC-S1: no hash comparison in `bind_catalog` | stock test red (outcome table, review round): `mcp__srv__edited: "admitted"`; `mcp__srv__extra` refused only by the source-row check ("ordinary MCP name source changed") |
| NC-S2: no `table.get(tool_id) is not entry` in `check_catalog_call` | stock test red: the swapped definition was not refused at dispatch |
| NC-P: naive group custody (unwrap `owners`, `isinstance`, `plugin_mcp` routed to the MCP branch) | plugin test red: stock tool admitted; plugin tool outside the maximum refused; captured plugin tool refused only by "ordinary MCP name source changed" |
| Control: Full agent tools on, mounted | `offered_chatbook_mcp: true`, `calls: 1`, `runs: [["primary", "done"]]` |

**Final runs on the head.**
- Regression set, `-n 4 --timeout=300`: `Tests/Plugins`, `Tests/MCP`, the two ordinary-tree files, the composition-ceiling, light-surface, native plugin hook preparation, shared tool preparation, async MCP snapshot and mounted-app files, three `Tests/Agents` MCP and override files, and `test_console_agent_bridge.py`. Result: 4138 passed, 38 skipped, 20 failed.
  - 18 of the 20 fail by the same ids on the base source (MCP store default paths, server media DB paths, local control service, profile refresh and similar).
  - The other two, `test_external_catalog_worker_ownership.py::test_accepted_catalog_retains_producer_and_native_custody[False|True]`, missed a 0.5 s `pause.drain` deadline under load. Alone on the head they pass (2 passed).
- `Tests/Architecture`, serially (`-p no:xdist --timeout=2400`): 1613 passed, 5 skipped, 1 failed. The failure is the known dev red `test_app_string_lookups_match_their_pin[UI]` (1311 against 1310). The run includes the size ratchets and `test_agents_chat_boundary.py`.
- `ruff check --select F` is clean on the touched files, `Tests/lint/ruff_gate.py` exits 0, and `./scripts/preflight.sh` passes, with no duplicate task ids.

**PR lanes (corrected in review).** The first version of these notes said the new tests run only in full or nightly runs. That was wrong. The light tier (TASK-42521) runs a PR's changed test files whole, plus every test file that imports one (lesson TASK-33621.197), so this PR runs all three test files; the mounted file is skipped off Darwin.

`scripts/ci/tier_policy.select_changes` over this branch's own changes (d6143904e0..head) selects 17 targets:
- `test_console_ordinary_tree.py`, `test_console_snapshot_source_contracts.py` and `test_console_plugin_hook_agent_send_app.py`;
- the files that import them, including `test_console_ordinary_tree_widening.py`, the three Console external-file files and `test_console_workspace_pin.py`;
- `test_smoke.py` and three Architecture files.

On the head, `-n 4`: 385 passed, 11 failed. All 11 are in `test_console_external_file_diagnostics.py`, `test_console_external_file_search.py` and `test_console_external_worker_reviews.py`, with `worker_crashed`. That is the known `run.sh` artifact: `python -I` children import a package that is not installed there.

Files: `tldw_chatbook/Chat/console_provider_composition.py`, `Tests/Chat/test_console_plugin_hook_agent_send_app.py`, `Tests/Chat/test_console_ordinary_tree.py`, `Tests/MCP/test_console_snapshot_source_contracts.py`, `Docs/Architecture/console.md`, `CHANGELOG.md` (one `[Unreleased] ▸ Fixed` line for TASK-45929 and TASK-47116, and a Known issues line for TASK-47117), `backlog/docs/lessons-testing-evidence.md` (an entry beside TASK-40305's negative-control lesson), TASK-47117 (new).

**Review round (2026-12-14, on head c1ae90247b).** The reviewer found the fix safe and the stock custody unchanged. Changes:
- M1: the CHANGELOG no longer says a plugin with its own MCP server "still cannot run". It now has a Known issues line: while such a plugin is enabled, every agent send fails, even with Full agent tools off. By code inspection this is a regression since v0.2.3. TASK-47117 and the (a) paragraph above say so.
- N1: the stock custody test records every outcome in one table. Under NC-S1 it now shows `edited` admitted.
- N2: TASK-47117's `created_date` and this task's `updated_date` are local time.
- N3: the `console.md` row now gives both first-refusal messages, and says plugin tools are refused by their `plugin_mcp` source before any alias check.
- N4: the PR-lanes paragraph above is corrected.
