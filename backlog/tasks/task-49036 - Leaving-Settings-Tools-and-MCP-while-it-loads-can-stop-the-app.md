---
id: TASK-49036
title: Leaving Settings Tools and MCP while it loads can stop the app
status: Won't Do
assignee: []
created_date: '2026-12-25 16:04'
updated_date: '2026-12-25 21:40'
labels:
  - bug
  - mcp
  - settings
dependencies: []
references:
  - 'https://github.com/rmusser01/tldw_chatbook/pull/4407'
  - tldw_chatbook/UI/MCP_Modules/mcp_workbench.py
  - tldw_chatbook/UI/MCP_Modules/mcp_audit_mode.py
  - tldw_chatbook/Utils/prune_safe_select.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while working on TASK-49035. Opening Settings ▸ Tools & MCP and picking another category before the page has finished loading can stop the whole app with `NoMatches: No nodes match 'SelectOverlay' on Select(id='mcp-audit-filter-decision')`. The window is short on a fast machine and longer on a slow or busy one.

The page adds its Tools, Permissions and Audit views from a worker after it first appears. If the page is removed at that moment, a stock `Select` inside those views starts without its children and raises. Reproduced on dev b1fa51f79b by holding that one Select's start until the page was being removed: the app stopped, and the same test without the hold passed. The app was not exiting, so the exit guard from TASK-41141 does not apply. It was not seen without the hold in the real Settings page.

`test_tools_hub_embeds_mcp_workbench` in `Tests/UI/test_destination_shells.py` fails with the same error on slow cores, because it closes the page while those views are still being added. A wait in that test would hide this bug. TASK-41910 covers the same kind of fault in other pages but does not list this one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Leaving Tools & MCP at any point while it loads does not stop the app
- [ ] #2 A test that removes the page while its late views are starting is red before the fix and green after
- [ ] #3 Every dropdown in the late-added Tools, Permissions and Audit views is covered, or the notes say why one cannot fail
- [ ] #4 `test_tools_hub_embeds_mcp_workbench` passes 10 of 10 on slow cores without an added wait
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Duplicate of TASK-48847, fixed by PR 4407.** That PR was already open when this task was filed, so no work is done here. The criteria above are left unticked for that reason.

The cause is wider than the dropdowns: the Servers, Tools, Permissions and Audit canvases and the server form also look up children that Textual never created. PR 4407 guards those too, and the app exiting.

PR 4407 (cb43279888) was checked on a local merge into dev 4588596edd: removing the page or form while each of its 230 widgets was starting raised nothing, and `test_tools_hub_embeds_mcp_workbench` passed 10 of 10 on a busy Mac. PR 4407 had not merged when this was written.
<!-- SECTION:NOTES:END -->
