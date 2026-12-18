---
id: TASK-47117
title: Decide how ordinary Console MCP custody verifies a plugin-owned MCP tool
status: Done
assignee:
- '@claude'
updated_date: '2026-12-18 08:41'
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

The facts below are as they stood when the task was filed; the Implementation Notes say what changed.

**Why.** With an enabled managed plugin that has an MCP component (its own MCP server), every Console agent turn fails before its first model call: "Agent run failed: unexpected provider error (ordinary MCP maximum widened)". This holds even on the light tool surface, which does not offer the plugin's tools. TASK-47116 fixed the case of a plugin without an MCP component (a hook, skill or rule only); this one needs an owner decision, because no current rule lets the ordinary turn's MCP custody admit a plugin-owned tool.

What happens:
- `_compose_mcp_provider` (`Chat/console_provider_composition.py`) wraps the stock provider and each `PluginMCPProvider` in `MCPProviderGroup`.
- `OrdinaryTurn.bind_catalog` (`Agents/ordinary_tree.py`) receives the allow-list before the light surface narrows it, so every composed tool gets a custody check. A stock tool in the group is refused because `observe_controller_catalog_entry` admits only the exact stock `MCPToolProvider`. A plugin tool's catalog source is `plugin_mcp`, which no maximum holds ("ordinary provider maximum widened").
- The tree has refused plugin MCP entries since it was introduced (11d71e5db5, 2026-11-02). Until TASK-45929 such a send was refused earlier, at plugin hook preparation, so this never showed.

**A regression since v0.2.3 (code inspection only; v0.2.3 was not run).** v0.2.3 (f3aeb32fb3, 2026-10-02) already composed plugin MCP tools into `MCPProviderGroup` (f3316f7781, in `Chat/console_chat_controller.py`), but none of what refuses them today existed there:
- the ordinary-turn custody (`Agents/ordinary_tree.py`, `bind_catalog`; 11d71e5db5);
- its stock-type check (`observe_controller_catalog_entry`; 064d5cb014);
- plugin hook preparation (`Chat/console_plugin_hook_preparation.py`).

Neither commit is an ancestor of v0.2.3. So a released feature, plugin MCP tools in Console agent turns, plausibly stopped working on the way to the next release. While such a plugin was enabled, every agent send failed, not just its tool calls. At filing, the `[Unreleased]` CHANGELOG listed it under Known issues; this task moved it to a Fixed line.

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

At filing, the state TASK-47116 left was a fourth option: refuse the whole turn. It was pinned by `Tests/Chat/test_console_ordinary_tree.py::test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` (since replaced) and recorded in `Docs/Architecture/console.md` ("Failure behaviors", since rewritten).

**Owner decision (2026-12-17): option 1, group-aware custody with a derived alias, recorded as an ADR-285 amendment.**
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] The owner has chosen how an ordinary Console agent turn treats a plugin-owned MCP tool, and the choice is recorded in ADR-285 (or ADR-162)
- [x] A Console agent send with an enabled plugin that has an MCP component no longer fails the whole turn, unless the owner chose that refusal
- [x] Whatever is admitted stays bound to the captured maximum: a plugin tool outside it, a plugin tool offered under another plugin's name, and a definition swapped after the bind are refused (tests, each with a negative control)
<!-- AC:END -->

## Implementation Plan

ADR required: yes, an amendment to ADR-285 (owner decision 2026-12-17, option 1); no new ADR.

1. Red first: a journey test over the real composition (`_compose_mcp_provider` with a real plugin MCP component and its stdio server) and the real ordinary turn (`submit_draft` through `ConsoleAgentBridge`), light and full surface. On dev both fail with "ordinary MCP maximum widened" (or "ordinary provider maximum widened").
2. `Agents/ordinary_tree.py`: route `mcp` and `plugin_mcp` catalog sources to one MCP branch. Observe the entry through one helper that, for an exact `MCPProviderGroup`, resolves the member with `group.owners[tool_id]` and requires it to be one of `group.providers`. A stock member (exact `MCPToolProvider`) is verified as today. A plugin member (exact `PluginMCPProvider`) must also have: its mapping for the entry's tool id, `(snapshot.installation_id, mapping["component_id"])` an owned row of the captured plugin maximum, `mapping["definition_digest"]` equal to the captured hash, its source row (tool id, server key, raw name) as captured, and the offered name equal to `owned_mcp_tool_name` of the captured installation, component and raw name. Dispatch re-observes and requires the same group, member, table, entry, snapshot and mapping objects.
3. Replace `test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` with unit tests over a real-typed group: admitted plugin tool binds and dispatches; refused: a tool outside the captured maximum, a tool offered under another plugin's name, a definition swapped after the bind, a member not in `group.providers`, and a stock tool in a group still verified as stock. One negative control per check, run in a scratch copy and restored.
4. ADR-285 amendment (and its index row), `Docs/Architecture/console.md` Failure behaviors row, CHANGELOG `[Unreleased]` (Known issues entry becomes a Fixed line), User Guide grep.
5. Regression runs through run.sh: ordinary-tree, plugin and MCP group neighbours at `-n 4`, `Tests/Architecture` serially, `Tests/CI`, ruff F and `ruff_gate.py`, preflight.

## Implementation Notes

**Approach (option 1, as the owner chose).** `OrdinaryTurn` (`tldw_chatbook/Agents/ordinary_tree.py`) now treats the `mcp` and `plugin_mcp` catalog sources as one MCP branch. One helper, `observe_mcp_entry`, reads a composed tool's dispatch record without invoking anything:
- An exact stock `MCPToolProvider` under the collision view keeps today's path. It does not import the plugin stack.
- Otherwise only an exact `MCPProviderGroup` yields a member. The member is `group.owners[tool_id]` and must be one of `group.providers`. A `PluginMCPProvider` composed bare, outside a group, is refused as before.
- A stock member in a group is verified as stock: `observe_controller_catalog_entry`, its captured definition hash, its source row and its captured alias.
- A plugin member must be exactly `PluginMCPProvider`. Its entry comes from its own `_entry_by_llm_name` and its mapping from `_tool_mappings[entry.tool_id]`.

`check_mcp_definition` matches the captured source row (tool id, server key, raw name) for both kinds. A stock entry must then carry its captured alias. A plugin entry must then pass three checks:
- `(snapshot.installation_id, mapping["component_id"])` is a `plugin_owned` row of the captured plugin maximum (`skill_context_maximum["available_skills"]`);
- `mapping["definition_digest"]` equals the captured hash;
- the offered name equals `owned_mcp_tool_name` of that installation, that component and the captured raw name.

`bind_catalog` keeps the existing checks: the captured hash against the live definition, the allow-list and ephemeral sessions. It retains the whole observed record. `check_catalog_call` re-observes the record and requires the same group, member, table, entry, snapshot and mapping objects (`is`), then re-runs the definition check.

**Decisions.**
- No new capture, owner or registry. The MCP capture is untouched, and the derived alias is computed from the captured owned row and the captured raw name.
- The light surface still binds every composed tool before narrowing. Plugin tools are bound there and not offered.
- The stock path imports `Plugins` lazily and only when a group is composed.

**ADR and docs.**
- ADR-285 gains the amendment "Plugin-owned MCP entries match a derived alias (TASK-47117), 2026-12-17", plus an inline pointer on the amended Task8D2 rule.
- The ADR index row is unchanged: none of ADR-285's amendments are indexed in `backlog/decisions/README.md`.
- `Docs/Architecture/console.md`: the Failure behaviors row now describes admission and every refusal message.
- CHANGELOG `[Unreleased]`: the Known issues entry is removed and folded into the Fixed line for plugin agent sends.
- User Guide: a grep found no page that claims plugin MCP tools fail in agent turns, so no page was edited.

**Tests.**
- `Tests/Chat/test_console_ordinary_tree.py`: `test_mcp_catalog_check_refuses_every_tool_of_a_plugin_mcp_group` is replaced by `test_mcp_catalog_check_binds_a_plugin_tool_to_its_captured_identity`, a 13-row outcome table over a real-typed group, and `test_mcp_catalog_check_refuses_a_plugin_source_swapped_after_the_bind`, a 7-row swap table at dispatch.
- `Tests/Plugins/test_owned_mcp_tools.py::test_console_agent_send_admits_the_plugins_own_mcp_tools[light|full]` runs the real `_compose_mcp_provider`, a real stdio plugin MCP server, `ConsoleAgentBridge.submit_draft` and the real ordinary turn. Light: the reply is delivered and no plugin tool is offered or called. Full: the plugin tool is offered, called once with `{"path": "."}`, and its result `ok` is persisted.

**Red first, on dev 4b2bd65944's `ordinary_tree.py`.**
- Both journey params fail: "Agent run failed: unexpected provider error (ordinary provider maximum widened)", no tool offered.
- The bind table fails: every plugin row reads "ordinary provider maximum widened", and both stock-in-group rows read "ordinary MCP maximum widened".
- The swap test errors at the bind.

**Negative controls.** Each removes one check from `ordinary_tree.py`, then `git checkout --` restores it; the worktree was clean afterwards. Each turned the named rows, and only those, from refused to admitted:

| Control | Rows that turned admitted |
|---|---|
| member must be in `group.providers` | member outside group.providers |
| exact `PluginMCPProvider` type | member of a PluginMCPProvider subclass |
| captured definition hash at bind | plugin definition edited since the capture |
| captured source row | plugin source row not the captured one |
| owned row of the captured plugin maximum | plugin component outside the captured plugin maximum |
| mapping digest equals the captured hash | plugin mapping not the captured definition |
| derived alias | plugin tool under another plugin's name; plugin tool under its stock alias |
| stock captured alias | stock tool under another alias |
| dispatch object identity | all six swaps (entry, table, mapping, snapshot, member, group) |
| a plugin member only inside a group | plugin provider outside a group |

With the hash check removed, "outside the captured MCP maximum" is still refused, by the source-row check ("name source changed").

**Files.**
- `tldw_chatbook/Agents/ordinary_tree.py`
- `Tests/Chat/test_console_ordinary_tree.py`
- `Tests/Plugins/test_owned_mcp_tools.py`
- `backlog/decisions/285-native-phased-agent-workflows.md`
- `Docs/Architecture/console.md`
- `CHANGELOG.md`

**Regression runs.** All runs went through `_arch-sdd/run.sh` with `ulimit -u 3000` and `RUN_NO_CONFIG_PATH=1`, on a heavily loaded machine (load average 60 to 90).
- Neighbours at `-n 4`: the two ordinary-tree files, `Tests/Plugins`, `Tests/MCP/test_console_snapshot_source_contracts.py`, the light surface, plugin hook preparation, the plugin hook agent-send app, both session-tool-override files and `Tests/Agents/test_mcp_tool_provider.py`. Result: 8 failed, 1701 passed, 4 skipped, 1 error.
- The 9 reds were rerun serially, twice on the branch and once on dev base 4b2bd65944, in a detached worktree:
  - Red on dev base too: `test_continuation.py::test_real_v2_whole_record_transport_preserves_host_envelope[False-sync]`, a Sync_Interop durability assert, red on every run; `test_owned_hook_acceptance.py::test_installed_owned_mcp_post_compaction[cold]`, "owned boundary did not settle", red on every run; and `test_console_ordinary_tree.py::test_late_subagent_stop_retains_original_tree_until_physical_return`, a subprocess timeout, red on base and on the first branch rerun, green on the second.
  - `test_native_components.py::test_actual_console_registers_selected_managed_agent` errored at teardown ("plugin_owned_work_not_drained") once, in the first branch rerun. It passed in the second branch rerun and 3 of 3 times alone on each side. It has no MCP component, so it never reaches the changed branch.
  - The other five passed serially on both sides, so their `-n 4` reds came from load.
- `Tests/CI` at `-n 4`: 2494 passed, 3 skipped.
- `Tests/Architecture`, serially: 1 failed, 1619 passed, 5 skipped. The red is `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`, the known `studio_pending.py` inventory drift on dev, fixed in PR #4263.
- `ruff check --select F` on the touched files: clean. `Tests/lint/ruff_gate.py`: rc 0.
- `scripts/preflight.sh`: all derived-artifact checks passed.

**Review round (commits 33d6045fd7 tests, 88acdc5f8d fix, e5565b95f8 docs).** One Important, three Minor and five nits.

| Finding | Fix | Pin |
|---|---|---|
| Important: `MCPProviderGroup.pending_gate_for(name, args, **kwargs)` took `call_id` keyword-only, but `_collect_mcp_pending` passes it positionally, so every batched review of a group turn raised TypeError and fell back to per-call gates | `pending_gate_for(llm_name, args, call_id="", rationale="")` like `MCPToolProvider`; `record_user_denial`, `record_hook_refusal` and `server_key_for` take the stock parameter names too | `test_group_takes_every_review_call_its_stock_member_takes` (calls the group as `_collect_mcp_pending` does, for a stock and a plugin member, and compares the signature of ten runtime-called methods with the stock provider's); the full journey asserts no "hook raised" warning and that the batched card was asked for |
| Minor: the owned-row check ignored the plugin revision | Compares (installation, revision, component) against the owned row (`plugin_installation_id`, `plugin_revision`, `plugin_component_id`); a mapping that carries `installation_id` or `revision_digest` must agree with the snapshot | six new rows in the bind table: another revision, mapping from another installation, mapping from another revision, no snapshot, no component, owned row and member both without a revision |
| Minor: in-place edits at dispatch were unpinned | none needed in code; the dispatch hash re-check and the re-run `check_mcp_definition` already existed | five new rows in the swap table: stock and plugin definition edited in place, mapping digest and component changed in place, stock unchanged (admitted) |
| Minor: docs overstated the source-row and captured-raw-name checks, and "Not verified" lacked the no-source-maximum path | ADR-285 amendment, `console.md` and CHANGELOG say the source-row check applies "when a source maximum was captured"; a new ADR paragraph "When no source maximum was captured" explains that plugin-owned rows make the footprint opaque, so a real send has none | docs only |

Nits, all in 88acdc5f8d unless noted:
- `raw = tool.name if original is None else original[2]` became `tool.name` (it is the captured raw name whenever a source row was captured), with a comment.
- A missing snapshot field or `component_id` now refuses as RuntimeError (the only error the catalog registry reports as a refusal) instead of AttributeError or KeyError; the outcome helper now records any non-RuntimeError with its type, so the pin fails on the old behaviour.
- The comment and docstring now agree: the retained record's first element is the underlying provider (renamed `_underlying`), not a "group".
- The import note: the stock path imports `Plugins` lazily, and only when a group is composed (see Decisions).
- The Description marks the filing-time facts as historical.

**Red first for the review round** (re-run in a detached scratch worktree at 33d6045fd7, tests new and code old):
- `test_group_takes_every_review_call_its_stock_member_takes`: red, `TypeError: MCPProviderGroup.pending_gate_for() takes 3 positional arguments but 4 were given`.
- `test_console_agent_send_admits_the_plugins_own_mcp_tools[full]`: red, two "hook raised" warnings ("a provider hook raised", "review_tool_calls hook raised for batch ... preserving legacy review behavior"), the same TypeError. The `[light]` param passed there, as expected.
- `test_mcp_catalog_check_binds_a_plugin_tool_to_its_captured_identity`: red. Rows "plugin mapping from another installation" and "captured row and member both without a revision" read "admitted"; "plugin member without a snapshot" reads `AttributeError: 'NoneType' object has no attribute 'installation_id'`; the other revision rows were red too.
- `test_mcp_catalog_check_refuses_a_plugin_source_swapped_after_the_bind` passed on the old code: its new rows pin behaviour that already held, so they need a control, below.

**Controls for the dispatch rows** (re-run in the same scratch worktree at e5565b95f8, one edit each, restored with `git checkout --`; the scratch worktree was removed afterwards):
- M1, drop the definition-hash comparison in `check_catalog_call`: 1 failed; the rows "stock definition edited in place" and "plugin definition edited in place" read "admitted".
- M2, drop the `check_mcp_definition` re-run in `check_catalog_call`: 1 failed; the rows "mapping digest changed in place" and "mapping component changed in place" read "admitted".
- Nothing else turned in either run.
- The revision rows and the group signature rows are controlled by the red-first run above: on the old code they fail, on the fix they pass.

**Review-round verification** (all through `run.sh`, `ulimit -u 3000`, `RUN_NO_CONFIG_PATH=1`):
- `ruff check --select F` on the four touched Python files: clean. `Tests/lint/ruff_gate.py`: every rule at or under baseline.
- `scripts/preflight.sh`: "all derived-artifact checks passed".
- `Tests/CI` at `-n 4`: 2493 passed, 3 skipped, 1 failed. The red, `test_ui_lane_hybrid.py::test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids`, is a deadline-timing test; it passed serially (1 passed).
- Neighbours at `-n 4` (the two ordinary-tree files' `test_console_ordinary_tree.py`, `Tests/Plugins/test_owned_mcp_tools.py`, `Tests/MCP/test_console_snapshot_source_contracts.py`, `Tests/Agents/test_mcp_tool_provider.py`; the MCP provider test lives under `Tests/Agents`, not `Tests/MCP`): 277 passed, 7 failed. Serially the five non-flaky-looking ones were rerun:
  - `test_cancelled_original_admission_returns_its_unpublished_tree[cancel|dispose]`, `test_late_subagent_stop_retains_original_tree_until_physical_return` and `test_original_stop_hook_holds_same_ordinary_tree[True-False]` fail serially on the branch and also on base 4b2bd65944 (there `[True-True]` fails as well), so they are red on dev base and not from this change.
  - `test_pending_launch_is_owned_before_scope_disable` ("launch is not pending for this owner") failed on the branch 2 of 3 serial runs and on base 4b2bd65944 2 of 3: flaky on both.
  - `test_stdio_failed_cleanup_retry_keeps_real_child_and_root_custody` passed serially.
  - The seventh `-n 4` red was not identified by name (only the tail of the list was captured) and was not separately re-run.
- A wider `-n 4` run that also covered all of `Tests/Plugins` was stopped by pid at 55% (many load reds) and is not counted.
- `Tests/Architecture` serial: not completed in this round (about 4% in six minutes under load 80). The earlier round's result stands as that round's: 1 failed (`test_backup_owner_inventory.py`, known dev drift), 1619 passed, 5 skipped, on the code before the review fixes.

**Not verified.**
- No live TUI or mounted-app run with a plugin MCP component.
- Not run on Linux or Windows.
- The journey connects the plugin provider in the test, after composition, rather than through the app's own connection path.
- The path with no captured MCP source maximum (an opaque footprint, which the ADR says a real send takes) is exercised only by the journey, and I did not instrument the journey to assert that its turn had no source maximum; the unit tables all capture one.
- The light-surface journey has no stock MCP tool in the group.

**PR #4275 CI (2026-12-18).** The dev smoke job runs the test files a PR touches, so it ran `Tests/Plugins/test_owned_mcp_tools.py` on Linux. 12 tests failed with `PermissionError: plugin runtime platform is unqualified` (run 50254106091), and 39 skipped. The 12 already existed on dev:
- eight go through the `http_owned_case` helper;
- four are `test_bad_configuration_refuses_without_launch_and_preserves_valid_sibling`.

Both bootstrap a `PluginService` without the `require_managed_runtime()` guard that the file's `shared_connection_case` fixture has. The plugin runtime owner (`Plugins/runtime_owner.py:66`) refuses any platform other than 64-bit Darwin, so they can only fail there.

Both now call the guard (cef2d19205). Checks on macOS, with `platform_support.MANAGED_RUNTIME` forced False through a `-p` plugin:
- this branch: 12 skipped;
- dev's file, without the guard: 12 passed. That is, the tests ran, and on Linux they would reach the refusal.

Unforced on Darwin, the 12 still give 12 passed.
