---
id: TASK-46105
title: 'MCP hub Selects are stock Select and can raise NoMatches when pruned mid-mount'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - mcp
  - bug
dependencies: []
references:
  - tldw_chatbook/UI/MCP_Modules/mcp_workbench.py
  - tldw_chatbook/UI/MCP_Modules/mcp_audit_mode.py
  - tldw_chatbook/UI/MCP_Modules/mcp_permissions_mode.py
  - tldw_chatbook/UI/MCP_Modules/mcp_tools_mode.py
  - tldw_chatbook/Widgets/prune_safe_select.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The MCP workbench mounts its Tools, Permissions and Audit canvases as the first step of its mount-time load (`_reload_guarded` -> `_mount_deferred_canvases`, mcp_workbench.py ~1005-1008). Those canvases compose four stock Textual Selects:
- Audit: `mcp-audit-filter-decision` (mcp_audit_mode.py ~496) and `mcp-audit-filter-initiator` (~503)
- Permissions: `mcp-perm-tool-profile` (mcp_permissions_mode.py ~878)
- Tools: `mcp-tools-filter-server`, an `MCPToolsServerSelect(Select)` (mcp_tools_mode.py ~150, yielded ~404)

When the hub's subtree is pruned while that load is still mounting them, `Select._on_mount` queries a SelectOverlay that was never mounted and raises NoMatches. CI saw this on PR #3990 for `mcp-audit-filter-decision`; it is TASK-44965's test-side cause. Every failure so far came from a test teardown: run_test's `App._shutdown()` prunes the app without setting `App._exit`. A real-app prune mid-mount, such as leaving the hub's host before its load finishes, takes the same Select path but has not been reproduced live. A real quit is already covered on dev: `App.exit()` sets `App._exit` before teardown, and TASK-41141's `install_select_exit_gate()` (app.py ~1121) gates every stock Select past that point. Only the prune path is live.

Dev already has `PruneSafeSelect` (TASK-1960), adopted for ApprovalChoice in TASK-45810. The rail's stock Selects (mcp_rail.py ~395, ~504, ~540) stay with TASK-41910: mcp_rail.py is on TASK-41141's list of canvases rebuilt at runtime, and TASK-41910's AC#1 owns that list. This task covers only the three deferred canvases, which TASK-41910 does not own. It exists on dev today; TASK-44965 (burn-down) fixes only the test. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The four Selects in the Tools, Permissions and Audit canvases stay silent when the hub is pruned mid-mount
- [ ] #2 A test that prunes the hub while its deferred canvases are still mounting raises nothing, and it fails with the stock Select restored (named mutation)
<!-- AC:END -->
