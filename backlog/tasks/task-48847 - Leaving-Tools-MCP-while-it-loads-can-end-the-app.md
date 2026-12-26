---
id: TASK-48847
title: Leaving Tools & MCP while it loads can end the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 11:13'
updated_date: '2026-12-24 11:13'
labels:
  - ui
  - mcp
  - textual
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
If the Settings category Tools & MCP is left, or the app quits, while its panels are still being built, the app can end with `NoMatches`. Textual creates no children in a widget that is going away but still sends it `Mount`, and the MCP panels then look those children up. TASK-41141 covers stock `Select` widgets when the app exits, but not when a panel is removed, and not the panels' own handlers in either case.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Removing any MCP hub panel while it mounts raises nothing
- [x] #2 An app exit that starts while any MCP hub panel mounts raises nothing
- [x] #3 A deterministic test covers every panel in both cases and fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a test that starts the removal, or the exit, as each widget of each panel first composes; confirm it fails on dev.
2. Share the check `PruneSafeSelect` already makes, and use it in the panel handlers that look up children.
3. Use `PruneSafeSelect` for the panels' drop-downs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`is_retired(widget)` in `Utils/prune_safe_select.py` is the check `PruneSafeSelect` already made (`_pruning`, `_closing`, `App._exit`), now shared. Seven panel `on_mount` handlers and `MCPServersMode.on_resize` return early on it. So do the inspector's Advanced toggle and Test Tool form, which touch children after an await, and the workbench's first load, which reported a failure when a quit cut it short. All MCP drop-downs are `PruneSafeSelect`, including the Tools server filter, whose custom overlay still works.

- Test: `Tests/UI/test_mcp_hub_leaves_while_mounting.py`, 11 panels in both cases, all 22 red on dev 6d349024f3, plus the inspector's workers and the first load (6 of 8 red; the other 2 pin what must stay).
- `mcp_permissions_mode.py` and `mcp_workbench.py` sit at their size limits, so a few comments and one lookup there were shortened. The limits are unchanged.
- `test_mcp_audit_catalog_freshness.py` read the profile before the first load had set it. It now waits, for up to 60 s.
- The bug was found by `test_tools_hub_embeds_mcp_workbench`, which left the panel 0.1 s after opening it on a slow machine.
<!-- SECTION:NOTES:END -->
