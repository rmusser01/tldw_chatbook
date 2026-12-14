---
id: TASK-47129
title: MCP compact and guidance UI suites wait for the retired mcp screen
status: To Do
assignee: []
created_date: '2026-12-14 19:40'
labels:
  - tests
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while verifying TASK-47110 (branch arch/bl-five-views-removal, base c44b958915). `Tests/UI/test_mcp_compact_readability.py::_open` posts `NavigateToScreen("mcp")` and waits up to 5 s for `app.screen.screen_name == "mcp"`. `"mcp"` is now an alias of `"settings"` (`UI/Navigation/screen_registry.py:332`), so the wait never succeeds and each node's private-profile child fails with `TimeoutError`. The same red was measured with dc0914ab6b's product code and serially, so it is not a load flake:
- `test_mcp_inspector_guidance.py::test_real_workbench_detail_owns_guidance_visibility` (4 nodes)
- `test_mcp_inspector_compact_access.py::test_test_form_controls_remain_reachable_through_resize` (4 nodes)
- 6 of the 8 nodes in `test_mcp_compact_readability.py`

None of the three files is in `scripts/ui_pr_gate_census.txt`, so no lane noticed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The three files open the MCP hub through its current route and pass in a plain worktree run, with any red that remains triaged by cause
- [ ] #2 Files that still guard live behaviour are laned in the UI PR census
<!-- AC:END -->
