---
id: TASK-47894
title: Rewrite the Tools & MCP intro for people who need to turn tools on
status: Done
created_date: 2026-12-19 21:27
labels:
- mcp
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Tools & MCP opens with 'most people never need to change anything here' while building in a folder requires a change there.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The intro tells a builder what to turn on and where, in one or two lines
- [x] #2 Regression test pins the copy
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-pin the intro copy in the tests that read it (destination shells x2, compact readability, phase-6 docs check) and watch them fail.
2. Replace the Tools & MCP intro with one line naming what a builder turns on and where (Full agent tools in the Tool gates button from TASK-47892, then the folder in Settings ▸ Workspaces), short enough to keep the line one row at 140 columns (the visual-parity pin).
3. Update mcp.md's quote of the subtitle.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The Tools & MCP intro now reads "To build in a folder, turn on Full agent tools in Tool gates, then bind the folder in Settings ▸ Workspaces." It replaces "…most people never need to change anything here", which the walkthrough contradicted: building in a folder needs exactly this change.

- `UI/Screens/settings_tools_hub.py`: the `#tools-hub-purpose` line. It names the Tool gates button TASK-47892 added to the Servers overview, the switch to turn on, and the second step (folder binding). The three questions the old line answered are already in the mode chips' tooltips (TASK-35155). At 108 characters it stays one row at 140 columns, so `test_mcp_uses_visible_server_detail_readiness_layout_without_overflow` (max_height=1) still holds unchanged.
- Re-pinned on purpose to the exact new copy: `Tests/UI/test_destination_shells.py::test_tools_hub_labels_server_first_workbench_columns` (red before the copy change, at the purpose assert), `::test_legacy_tools_settings_route_opens_tools_hub_not_global_settings`, `Tests/UI/test_mcp_compact_readability.py::test_purpose_and_both_source_labels_are_fully_painted` (painted at 80x24 to 170x48), and `Tests/UI/test_product_maturity_phase6_recovery_docs.py::test_phase6_recovery_copy_is_visible_in_running_app`.
- Docs/User_Guide/mcp.md quotes the new subtitle.

Run: those five plus the visual-parity test, 5 passed and 6 xfailed. `test_phase6_recovery_copy_is_visible_in_running_app` errors in setup with `RecoveryRequired: raw_source_selection_changed` from the scratch profile (not a private-profile test). It never reaches the copy assert; the same setup error hits other non-private Settings tests on base (see TASK-47891's notes).
Review r1 (2026-12-20): the line names the mode, because the Tool gates button is only on the Servers overview: "To build in a folder, turn on Full agent tools in Servers ▸ Tool gates, then bind it in Settings ▸ Workspaces." (110 characters).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
