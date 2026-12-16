---
id: TASK-47114
title: Five MCP UI files still reach the workbench through the retired MCP screen
status: To Do
assignee: []
created_date: '2026-12-14 09:51'
labels:
  - tests
  - mcp
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-240 (42a5106c41, #3140) retired the MCP destination into Settings ▸ Tools & MCP. Five full-app UI test files still wait for `screen_name == "mcp"` or read `app.screen.workbench`, and have been red since; no PR lane runs them, so nothing noticed. On `arch/bl-ui-dev-reds` (macOS, `-n 4`, 2026-12-14): 21 failed, 31 passed — 17 `TimeoutError` at the `"mcp"` wait and 4 `'SettingsScreen' object has no attribute 'workbench'`.

Red counts per file:
- `Tests/UI/test_mcp_audit_catalog_freshness.py` (4)
- `Tests/UI/test_mcp_compact_readability.py` (6)
- `Tests/UI/test_mcp_permission_reflow.py` (3)
- `Tests/UI/test_mcp_server_action_ownership.py` (4)
- `Tests/UI/test_mcp_inspector_compact_access.py` (4)

TASK-47113 fixed the same drift in `Tests/UI/test_mcp_audit_navigation.py` (wait for `SettingsScreen`, then query its `MCPWorkbench`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each file reaches the Settings pane's MCPWorkbench and passes on macOS and in a CI-like Linux run
- [ ] #2 Any red left after that is named as drift or defect and fixed or filed, with no assertion weakened
- [ ] #3 Lane entries are proposed for the five files
<!-- AC:END -->
