---
id: TASK-44965
title: 'Tools hub embed test flakes under load when the MCP rail Select''s overlay is gone'
status: Done
assignee: []
created_date: '2026-12-03 16:26'
updated_date: '2026-12-11 09:05'
labels:
  - tests
  - flaky
dependencies: []
references:
  - Tests/UI/test_destination_shells.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_destination_shells.py::test_tools_hub_embeds_mcp_workbench fails under xdist load with NoMatches for the SelectOverlay of Select(id='mcp-rail-source'), in a private-profile child. It passed alone (5 of 5 on both arms) and in the xdist replay on both arms in Roleplay frame B3's Task 0 census (2026-11-30) and Task 3 census. It exists on dev today; B3 does not touch the MCP hub and does not fix it. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is named in the notes with the run evidence that shows it
- [x] #2 The test passes in 30 consecutive runs under -n 8, and still fails when the hub does not embed the workbench
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Capture the failure's traceback from a loaded whole-file -n 8 loop, and compare it with CI's (PR #3990's dev smoke).
2. Probe the hub's state at the test's old exit point.
3. After the embed asserts, wait (bounded) until the hub has settled: no load in flight, its three deferred canvases present, every node in the pane mounted and none with a recompose pending, on two consecutive polls.
4. Negative control: the test still fails when the hub does not embed the workbench.
5. 30 consecutive whole-file runs under -n 8, then the gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only fix. The flake exists on dev today and this change fixes it: `test_tools_hub_embeds_mcp_workbench` paused 0.1 s, asserted the embed, and ended `run_test` while `MCPWorkbench`'s mount-time load (`_reload_guarded`) was still mounting the deferred Tools/Permissions/Audit canvases. Teardown then pruned a Select's children before the Select's Mount ran, so Textual's `Select._on_mount` -> `_setup_options_renderables` -> `query_one(SelectOverlay)` raised NoMatches, which `run_test` re-raises (textual/app.py:2218). The test now waits, after the embed asserts and bounded at 30 s, for `_tools_hub_settled(pane)` (workbench present and not loading or reloading, three canvases, every node mounted, none with `_recompose_required`) on two polls in a row, the same predicate as `hub_settled` in test_screen_navigation.py plus the recompose check. Evidence: `.worktrees/.b3-fu/d2/` (`loop-post44965-n8/`, `probe-44965-exit-state.txt`, `m44965-no-embed.log`).

**AC#1: cause and evidence.** Unfixed, whole file under -n 8: the target failed 2 of 10 (runs 5 and 6, load 53-56), both `NoMatches: No nodes match 'SelectOverlay' on Select(id='mcp-audit-filter-decision')` via app.py:2218 -> `_select.py`:628/549; PR #3990's dev smoke failed with the same traceback in CI. Exit-state probe at the old exit: the load in flight (`is_loading=True`, reloading), three canvases present, 27-29 nodes not yet mounted; settling takes 0.24-0.46 s. The Select in all three captured failures (two local, one CI) was MCPAuditMode's `mcp-audit-filter-decision`, not the `mcp-rail-source` this task's description names; that is the same class, and the predicate covers it (the rail may recompose at the end of the load).

**AC#2.** 30 PASS / 0 FAIL in 30 consecutive whole-file runs under -n 8 (load 30-108, `loop-post44965-n8/summary.txt`). Negative control (`yield self.workbench` commented out in `ToolsHubPanel.compose`): fails with NoMatches for MCPWorkbench at the first embed assert, so the wait sits after the asserts and cannot mask a missing embed.

**Left as is (exist on dev; not fixed here; filed).** The deferred canvases' Selects (Audit, Permissions, Tools) are stock `Select` while dev has `PruneSafeSelect` (TASK-1960); a real-app prune mid-mount takes the same path, though it has not been reproduced live: TASK-46105 (the rail's Selects stay with TASK-41910). The other `_ToolsPaneHarness` tests in this file share the old exit shape; none failed in 40 -n 8 runs, and they are untouched: TASK-46106.

**Gates.** No ratchet or census change from this task.
<!-- SECTION:NOTES:END -->
