---
id: TASK-41905
title: "An MCP deep link can fail at teardown on the workbench's canvas-delete disarm"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 20:31
updated_date: '2026-12-11 09:20'
labels:
- follow-up
- ui
- mcp
priority: medium
references:
- tldw_chatbook/UI/MCP_Modules/mcp_workbench.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-41506 (round 16). `MCPWorkbench._disarm_canvas_delete` queries `MCPServersMode` after awaiting `_sync_children_lock`, with the default `exit_on_error`, and raised `WorkerFailed NoMatches` at teardown in 1 of 44 runs of `test_mcp_deep_link_with_explicit_context_lands_on_tools_hub`. That node and `test_tools_settings_deep_link_with_profile_payload_lands` stay off the UI lane until it is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The disarm queries nothing once its screen is detached or pruning, and raises nothing
- [x] #2 Both deep-link nodes run on the UI lane and pass 10 of 10 at `-n 4`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Place the failure.
   - `set_mode` starts `_disarm_canvas_delete` as a worker, and the worker waits for `_sync_children_lock`.
   - Textual prunes the workbench's children leaf first, before the workbench's Unmount cancels that worker. This happens on a navigation away from Settings, which is not reusable, and in `run_test`'s `_shutdown`, which prunes screens before the app cancels its workers.
   - So the lock can be granted after the Servers canvas, or its `#mcp-detail-toolbar`, has left the DOM.
2. Write a forcing test, red on dev. The test holds the lock, changes mode, and navigates away from Settings. It holds the pruned target's `_message_loop_exit` just after the target leaves the DOM, then releases the lock. One variant prunes the Servers canvas and one prunes its toolbar.
3. Fix the disarm with the attached / not-`_pruning` / `query()` guard, which is TASK-44962's idiom. Mutate each half.
4. Put both deep-link nodes and the forcing test on the UI lane (census rows, floor taken from the checker), and run both deep-link nodes 10 times at `-n 4`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The race exists on dev (2fc70869d4), and this change fixes it. It shipped in TASK-44962's PR, because that PR's AC#3 poll lets both deep-link nodes reach teardown, where this race bites. That PR's 30-run whole-file loop at `-n 6` on 9020440781 lost a test in 3 of 30 runs, all to this race.

- **Fix** (`UI/MCP_Modules/mcp_workbench.py`). Once `_disarm_canvas_delete` holds the lock, it returns if the workbench is detached or `_pruning`. It then looks up the Servers canvas with `query()` and returns if the canvas is absent.
  - On dev, `query_one(MCPServersMode)` raised NoMatches when the canvas had already gone. When the canvas was still present but pruning, `disarm_delete` → `_rebuild_detail_toolbar` raised instead, on its `query_one('#mcp-detail-toolbar')`.
- **Test**: `Tests/UI/test_screen_navigation.py::test_mcp_canvas_delete_disarm_landing_mid_prune_ends_quietly[servers-canvas|detail-toolbar]`, a private-profile test like the deep-link nodes.
  - Red on dev code:
    - servers-canvas: `WorkerFailed: NoMatches("No nodes match 'MCPServersMode' on MCPWorkbench(id='mcp-hub-workbench')")` at `mcp_workbench.py:4128 in _disarm_canvas_delete`. This is the exact failure TASK-41506 recorded.
    - detail-toolbar: `NoMatches("No nodes match '#mcp-detail-toolbar' on MCPServersMode")` at `mcp_servers_mode.py:1147 in _rebuild_detail_toolbar`.
  - Green with the fix: 2 passed. With both deep-link nodes and the boot sibling added: 5 passed.
- **Mutations** (restored by Edit):
  - M12, dev's code back: both variants red.
  - M12a, attached/`_pruning` check removed with the `query()` return kept: `[detail-toolbar]` red, `[servers-canvas]` green.
  - M12b, check kept with `query_one` back: both green.
  - So the pruning check is the guard both variants need. The `query()` return is defensive: neither variant can reach it while the check is in place.
- **AC#2**:
  - `scripts/ui_pr_gate_census.txt` gains both deep-link nodes and the forcing test.
  - `MINIMUM_FILES` goes from 3197 to 3200, the census checker's count (re-counted 2026-12-11 after rebasing onto B3 101509dc77; 3139 to 3142 on the first base).
  - Both nodes ran 10 times at `-n 4`: 10 of 10 passed, 2 of 2 each run, load 18 to 25.
- **Ratchet**: `Tests/Architecture/test_module_size_ratchet.py` row for `mcp_workbench.py` goes from 7012 to 7020, with the dated owner-decision comment (expand limits, never contort code).
<!-- SECTION:NOTES:END -->
