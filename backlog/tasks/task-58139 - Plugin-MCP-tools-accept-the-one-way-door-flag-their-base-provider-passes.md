---
id: TASK-58139
title: Plugin MCP tools accept the one-way-door flag their base provider passes
status: Done
created_date: 2026-12-29 18:03
labels:
- agents
- plugins
- bug
priority: high
updated_date: 2026-12-31 03:31
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since the one-way-door permission floor landed (commit 8ee7139df8, 2026-12-14), MCPToolProvider.invoke passes one_way_door to _apply_verdict. PluginMCPProvider overrides _apply_verdict without that keyword, so every reviewed call to a plugin's own MCP tool raises TypeError out of invoke() instead of running, and the one-way-door verdict floor never applies to plugin tools. The Managed plugin qualification workflow has failed on every PR since (22 tests in Tests/Plugins/test_owned_hook_acceptance.py).

The same commit's review hooks look up stamp_one_way_door_call and hub_tool_for on the MCP provider with getattr and skip one that has neither. MCPProviderGroup, which wraps the stock and plugin MCP providers whenever a plugin MCP component is active, has neither, so a one-way-door approval for any MCP tool (stock or plugin) is never recorded and the approved call asks again at dispatch. It fails closed, but the user is asked twice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reviewed call to a plugin-owned MCP tool runs (or is refused) through the normal verdict path instead of raising TypeError
- [x] #2 The one-way-door flag reaches the base provider's verdict handling for plugin-owned tools
- [x] #3 The plugin override's _apply_verdict parameters match MCPToolProvider._apply_verdict, checked by a test
- [x] #4 The 22 owned-hook acceptance tests that fail on dev pass
- [x] #5 With a plugin MCP component active, the provider group records a one-way-door approval and answers hub_tool_for, so an approved one-way-door call (stock or plugin) runs without a second approval card
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Regression test: signature parity with the base, and the flag forwarded to super (red on dev).
2. Accept one_way_door in PluginMCPProvider._apply_verdict and pass it on (same hunk as open PR #4328, so the two cannot conflict).
3. Run the new test, the owned-hook acceptance file, the light-tier selection and the static checks.
4. (Added after review) Give MCPProviderGroup hub_tool_for and stamp_one_way_door_call, with a routing test and a real-provider outcome test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Two gaps from the one-way-door floor (commit 8ee7139df8), both in `tldw_chatbook/Plugins/mcp_provider.py`:

- `PluginMCPProvider._apply_verdict` now takes `one_way_door` and passes it to `MCPToolProvider._apply_verdict`. The hunk is the same as the one in open PR #4328 (commit 275c524d2d), so the file merges cleanly whichever PR lands second.
- `MCPProviderGroup` gained `hub_tool_for`, which asks the member that owns the LLM name, and `stamp_one_way_door_call`, which stamps every member. Review rows carry the server's tool name, not the LLM name the group routes by, so the group cannot pick the owner. A stamp is single-use per member and bound to the call id and args, so a member that never dispatches the call never uses it. This is the same fan-out `apply_batch_decisions` already uses.

Tests:
- `Tests/Plugins/test_owned_mcp_tools.py::test_plugin_provider_passes_the_one_way_door_flag_to_its_base` checks that the override takes the same parameters as the base (names, kinds, defaults) and that the flag reaches the base. The next keyword added to the base then fails in this fast test, not in the 24-minute plugin workflow.
- `test_group_records_one_way_door_answers_and_finds_hub_tools` (same file) checks the routing and the fan-out. The group parity test's method list now includes both new methods.
- `Tests/Agents/test_one_way_door_enforcement.py::test_mcp_provider_group_stamp_reaches_its_owner_once_without_a_second_card` uses a real `MCPToolProvider` owner, placed last in a two-member group. A stamp sent through the group under the server's tool name lets the owner's call run without an approval card. The same call id asks again, and the card's Deny holds. The other member runs nothing.

**Verification (2026-12-30, branch head c4e82ffe14):**
- Red/green: with dev's `mcp_provider.py` all four tests above fail; with the fix all four pass.
- On a local copy rebased onto dev 51fe8fd9b4 (head 54a7746276), each file run alone:
  - all 14 light-tier targets from `tier_policy.select_changes` pass, except the two below;
  - `Tests/Plugins/test_owned_hook_acceptance.py`: 69 passed, including the 22 that fail on dev in the Managed plugin qualification workflow;
  - both size ratchets pass (223 and 25);
  - `./scripts/preflight.sh` passes;
  - ruff F passes on the changed files.
- `Tests/Chat/test_native_v2_mcp_events.py::test_actual_child_receiver_refreshes_original_passive_mcp_grant[unrelated]` fails at line 1597 (`assert 'done' == 'error'`). On 12-29 it failed the same way with dev's `mcp_provider.py`, and it does not use the plugin provider, so it is red on dev.
- `Tests/Plugins/test_owned_mcp_tools.py::test_pending_launch_is_owned_before_scope_disable` failed once on the rebased copy under load: `ValueError: launch is not pending for this owner` from `publish_process`, where the test expects `PermissionError`. That launch/disable race path is untouched here. In three alternating reruns (dev f56e9d40ee, then the branch rebased onto it, 15be713a61) it passed 3 of 3 on the branch. On dev it errors 3 of 3 in setup with the `one_way_door` TypeError this PR fixes.

Reviews: three local reviews (Sonnet, by the owner's approval until the weekly Opus reset), one for each fix round. Each said Ready to merge. Round 1 found the group gap (Important), fixed here. Rounds 2 and 3 had Minors only, all fixed: the comment wording, the real-provider outcome test, and putting the owner last in that test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
