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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since the one-way-door permission floor landed (commit 8ee7139df8, 2026-12-14), MCPToolProvider.invoke passes one_way_door to _apply_verdict. PluginMCPProvider overrides _apply_verdict without that keyword, so every reviewed call to a plugin's own MCP tool raises TypeError out of invoke() instead of running, and the one-way-door verdict floor never applies to plugin tools. The Managed plugin qualification workflow has failed on every PR since (22 tests in Tests/Plugins/test_owned_hook_acceptance.py).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A reviewed call to a plugin-owned MCP tool runs (or is refused) through the normal verdict path instead of raising TypeError
- [ ] #2 The one-way-door flag reaches the base provider's verdict handling for plugin-owned tools
- [ ] #3 The plugin override's _apply_verdict parameters match MCPToolProvider._apply_verdict, checked by a test
- [ ] #4 The 22 owned-hook acceptance tests that fail on dev pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Regression test: signature parity with the base, and the flag forwarded to super (red on dev).
2. Accept one_way_door in PluginMCPProvider._apply_verdict and pass it on (same hunk as open PR #4328, so the two cannot conflict).
3. Run the new test, the owned-hook acceptance file, the light-tier selection and the static checks.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
