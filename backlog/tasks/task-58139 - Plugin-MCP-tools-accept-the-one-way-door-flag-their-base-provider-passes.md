---
id: TASK-58139
title: Plugin MCP tools accept the one-way-door flag their base provider passes
status: In Progress
created_date: 2026-12-29 18:03
labels:
- agents
- plugins
- bug
priority: high
updated_date: 2026-12-30 19:05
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
- [ ] #5 With a plugin MCP component active, the provider group records a one-way-door approval and answers hub_tool_for, so an approved one-way-door call (stock or plugin) runs without a second approval card
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Regression test: signature parity with the base, and the flag forwarded to super (red on dev).
2. Accept one_way_door in PluginMCPProvider._apply_verdict and pass it on (same hunk as open PR #4328, so the two cannot conflict).
3. Run the new test, the owned-hook acceptance file, the light-tier selection and the static checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
`PluginMCPProvider._apply_verdict` (`tldw_chatbook/Plugins/mcp_provider.py`) now takes `one_way_door` and passes it to `MCPToolProvider._apply_verdict`. The hunk is the same as the one in open PR #4328 (commit 275c524d2d), so the file merges cleanly whichever PR lands second.

New test `test_plugin_provider_passes_the_one_way_door_flag_to_its_base` in `Tests/Plugins/test_owned_mcp_tools.py`:
- checks that the override takes the same parameters as the base method (names, kinds and defaults), so the next keyword added to the base fails in this fast test instead of the 24-minute plugin workflow;
- checks that the flag reaches the base.
Before the fix, the same call raised the TypeError seen in CI.

**Verification (2026-12-29, head 025be134ff on dev 0af25831b4), each run alone:**
- New test: 1 passed.
- `Tests/Plugins/test_owned_hook_acceptance.py`: 69 passed. This includes the 22 that fail on dev in the Managed plugin qualification workflow.
- Light-tier selection from `tier_policy.select_changes`: 12 of 13 targets pass.
- The 13th, `Tests/Chat/test_native_v2_mcp_events.py::test_actual_child_receiver_refreshes_original_passive_mcp_grant[unrelated]`, fails at line 1597 (`assert 'done' == 'error'`). It fails the same way with dev's copy of `mcp_provider.py`, and that test does not use the plugin provider, so it is red on dev.
- ruff F, `Tests/lint/ruff_gate.py`, `scripts/check_markup_interpolation.py` and `./scripts/preflight.sh` all pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
