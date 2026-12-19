---
id: TASK-47118
title: Settings Tools & MCP is too small at 80x24 for the permission matrix, server toolbar and Test form
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 05:58'
updated_date: '2026-12-18 07:00'
labels:
  - mcp
  - ui
  - layout
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-240 (#3140) moved the MCP workbench from its own screen into the Settings detail pane. At 80x24 the retired screen gave the workbench 80x16 cells: the rail, canvas and inspector each had all 16 rows, and the permission matrix got 39x9. In Settings ▸ Tools & MCP the workbench gets 38x7. The category list, the State banner (3 rows), the purpose line (3 rows) and the mode strip take the rest. Below 66 columns the workbench stacks (TASK-35151): the rail and canvas share a 3-row band, and the inspector gets a 4-row band. TASK-35151 noted that the old screen worked at 80 columns, but its criteria covered 120 only.

Measured in the real app at 80x24 (TASK-47114, on 4c3b1cedac):
- The permission matrix gets 0 rows.
- The server detail toolbar sits below the canvas's 3 rows, so a focused Edit button is not painted.
- The rail's Source select shows its border where its label should be. This node lost its last row of margin at #3346, which corrected the State banner to show this category's own 3-row text.
- The Tools empty state clips its Add server button.
- The inspector does not paint the Test tool button.
- The stacked row's 40-cell minimum width overflows the 38-cell grid and cuts off the canvas's right edge.
- The mode strip shows three of its four chips.

At 100x30 the workbench gets 58x15 (the retired screen gave 100x22) and the inspector band is 6 rows. The Test form's argument field (a 3-row Input, or the 8-row raw JSON editor) then shows only 2 rows.

Fifteen nodes in five files pin these sizes and fail for this reason. TASK-47114 marked them `xfail(strict=True)` (each bound to its own failure by `raises=` with `match=`), and its notes list them.

Each marked node stops at its first 80x24 check, so its later sizes and its non-layout checks do not run while the mark is there. Examples:
- `permission_store.load() == before` and `reload_observer.assert_not_called()` (the matrix nodes: a resize must not write permissions or reload);
- the purpose line and both Source labels at 100x30, 120x40 and 170x48;
- the server toolbar's Tab order, its delete confirmation, Escape disarming it, and `delete_calls == []`;
- the inspector's Test form: typed arguments surviving resizes to 170x48 and 100x30, the run (`test_calls`, `decision_calls == ["approved"]`) and Close.

Removing the marks re-arms all of these. They have not run since #3140, apart from one uncommitted TASK-47114 run with 80x24 swapped for 100x30, in which every node passed except the four inspector nodes.

Whoever reworks the compact pane should also delete the retired screen's dead `#mcp-purpose` CSS from `tldw_chatbook/css/components/_agentic_terminal.tcss`: the `#mcp-purpose { height: … }` rule, and the `#mcp-purpose` entry in the grouped `#artifacts-purpose, #mcp-purpose, #console-status-row, …` selector. Their copies in the generated `tldw_cli_modular.tcss` go away when `build_css.py` regenerates it.

Which layout Tools & MCP should have at these sizes is the owner's call. Options include:
- show one pane at a time, as Settings already does at 70 columns and below (TASK-38953);
- fold the State banner and purpose line in the compact pane;
- give the workbench a minimum height and let the pane body scroll;
- record a minimum supported size for this category and re-pin the tests to it.

**Owner decision (2026-12-17): show one pane at a time, as Settings already does at 70 columns and below (TASK-38953).**
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The owner's decision on how Settings ▸ Tools & MCP behaves at 80x24 and 100x30 is recorded, as an ADR-240 amendment or in this task's notes
- [x] #2 At the decided sizes, these are painted whole when focused: the permission matrix rows, the server toolbar and its delete confirmation, the rail's Source select, the Tools empty-state action and the inspector's Test form. The canvas is not cut off at its right edge (today the stacked row's 40-cell minimum overflows a 38-cell grid), and the mode strip shows all four chips
- [x] #3 The strict xfail marks TASK-47114 put on the 15 nodes are removed, and those nodes pass on macOS and in a CI-like Linux run, at the sizes they name or at the sizes the decision records
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the real app (Pilot, `_build_test_app`) at 80x24, 100x30, 120x40 and 170x48: Settings ▸ Tools & MCP as shipped, and with TASK-38953's one-pane mode forced on, for the matrix, the server toolbar, the rail's Source select and the inspector's Test form.
2. Settings: extend TASK-38953's trigger for this category only. `_single_pane_now()` reads a per-category width (a table, not a new category comparison: the screen's comparison ceiling is exact), set from the measurements.
3. Workbench: where Settings' one pane alone still leaves the workbench too short for the Test form, the Settings pane (`ToolsHubPanel`, not `mcp_workbench.py`, which has 2 lines of ratchet headroom) shows its rail, canvas and inspector one at a time, keyed on the room it gives the workbench. A pane strip (Sources, the active mode, Inspector) switches panes; the pane follows focus; choosing a tool, a History entry or a rail row opens the pane that shows the result; focus never stays on a hidden control.
4. Tests: remove the 15 strict xfails; add a real-app test for the mode strip's four chips, the canvas's right edge, the one-pane trigger and the pane strip; adapt the Settings sweep where Tools now goes one pane at 80 columns. Red first on dev's code; negative control with the trigger removed.
5. CSS: one-pane rules after the stacked ones in `_agentic_terminal.tcss`; delete the dead `#mcp-purpose` CSS; rebuild with `build_css.py`.
6. ADR-240 amendment (owner decision, 2026-12-17) with the thresholds; User Guide (`settings.md`, `mcp.md`); census entries for new laned tests.
7. Runs: the five files, Settings one-pane tests and touched Settings/MCP UI files (`-n 4`, macOS and Linux ubuntu:24.04 on ext4); `Tests/Architecture`; `Tests/CI`; ruff F and `ruff_gate.py`; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Built the owner's decision (2026-12-17, ADR-240 amendment) on TASK-38953's one-pane mode.

**Design.**
- `settings_screen.py`: `_single_pane_now()` reads the width from `SETTINGS_SINGLE_PANE_MAX_WIDTHS.get(active_category, 70)`. Tools & MCP maps to `TOOLS_HUB_SINGLE_PANE_MAX_WIDTH = 100`. The table keeps the screen's category-comparison count at 202. Two focus fixes: a focused **‹ Categories** that hides moves focus to the category row, and **‹ Categories** scrolls the focused row into view once the rail is laid out. Before this, at 80x24 the Tools row took focus while scrolled out of view.
- `settings_tools_hub.py` (`ToolsHubPanel`): when the workbench and its pane strip have fewer than `TOOLS_HUB_ONE_PANE_MIN_HEIGHT = 12` rows, `#mcp-hub-grid` gets `.mcp-one-pane` and one `.mcp-pane-{rail,canvas,inspector}`. The `#tools-hub-pane-strip` row (Sources / the open mode's name / Inspector) shows each pane. It sits outside `#mcp-mode-strip`, which keeps exactly 4 chips.
- Rules for which pane shows:
  - The shown pane follows focus.
  - Entering one-pane mode keeps the pane that holds focus; the canvas is the default.
  - A mode change shows the canvas.
  - `ToolSelected`, `EntrySelected` (not `None`) and `FindingSelected` show the inspector. `MCPRail.ServerSelected` shows the canvas.
  - Showing a pane that does not hold focus moves focus to its first focusable control.
  - Widening moves focus from a pane chip to the active mode chip.
- `mcp_workbench.py`: those four selection handlers no longer `stop()` the event, so it bubbles to the panel, which stops it. `.mcp-one-pane` suppresses `.mcp-stacked`. The file went from 7,010 to 7,008 lines.
- CSS (`_agentic_terminal.tcss`, after the stacked rules): the one-pane display rules; the inspector drops `.ds-inspector`'s vertical padding; `#mcp-schema-raw` is 5 rows. The pane strip shares the mode chips' style. The dead `#mcp-purpose` rule and its grouped-selector entry are deleted. The bundle was rebuilt with `build_css.py`.

**Measurements (real app, Textual pilot, macOS).**

Before (dev 4b2bd65944):
- 80x24: workbench 38x7, stacked. The row is 40 cells (overflows 38); rail 16x3, canvas 24x3, inspector band 38x4. Matrix 19x0, Source select, Edit button and Test tool button not painted. The strip shows 3 of 4 chips.
- 100x30: workbench 58x15, stacked; inspector band 6 rows. The raw editor paints 2 of its 8 rows.

After:
- 80x24: Tools alone under **‹ Categories**; workbench 75x7 plus the pane strip; one pane 75x7.
  - Matrix 70x3, Edit (y17) and Delete (y18) all painted.
  - Raw editor 70x5 in a 5-row clip.
  - All 4 mode chips painted.
- 100x30: Tools alone; workbench 95x15 in three columns (rail 16, canvas 59, inspector 20).
  - Matrix 54x9, Source select 10x3 and the toolbar painted.
  - Raw editor 15x8 in an 8-row clip.

Threshold probe (Test form open, raw editor focused):

| Size | Workbench layout | Raw editor |
| --- | --- | --- |
| 80x24 to 80x27 | one pane (pane strip plus 7-10 workbench rows) | whole, 5 rows |
| 80x28 | three columns, workbench 75x12 | whole, 8 of 8 rows |
| 100x26 | one pane | whole |
| 100x27 | three columns, workbench 95x12 | whole |

**Red first on dev code** (scratch worktree at 505a88d406 with the final tests). 18 of 22 nodes failed, each for its measured reason:
- matrix nodes: `KeyError: mcp-perm-table`;
- Source label nodes: `'Server' in '──────'`;
- empty-action nodes: not painted at (80, 24);
- toolbar 80x24 nodes: `KeyError: mcp-detail-edit`;
- Test form nodes: `Size(width=80, height=24)`, Test tool button region outside the clip;
- the new file: the category list is still painted at 80x24 and at 100x30, and all three workbench panes are shown.

The toolbar at 100x30 and 170x48 passed on dev; the stacked canvas paints it there.

**Negative controls** (scratch worktrees, removed afterwards):
- Settings trigger removed (`SETTINGS_SINGLE_PANE_MAX_WIDTHS = {}`): 12 failed, 10 passed. Red: the matrix (cell 2 of 3 rows at a 38-cell pane), the Test form (raw editor 5 rows in a 4-row clip at 80x24; stacked at 100x30), and the 3 new nodes. Green: Source labels, empty action, toolbar.
- Workbench trigger removed (`TOOLS_HUB_ONE_PANE_MIN_HEIGHT = 0`): 7 failed, 15 passed. Red: the 4 Test form nodes (raw editor 8 rows in a 4-row clip, three columns at 75x8), the real-catalog matrix node (1 of 2 rows), the new 80x24 node and the navigation node.

**Runs.**
- macOS: the 5 files plus the new file, 52 passed and 3 failed (55 nodes). The 3 failures were 2 disarm-test nodes and the navigation test.
  - The disarm test also fails on dev: 2 of 3 nodes red in the red-first run.
  - The navigation test exposed the **‹ Categories** scroll gap, which is fixed above.
- CI-like Linux (Docker `ubuntu:24.04`, Python 3.12.3, SQLite 3.45.1, repo and /tmp on ext4 volumes, user `runner` uid 1001, fast-lane install line plus xdist, no hypothesis, network off): the 5 files, the new file and the Settings sweep, 63 passed.
- macOS final run (the 5 files, the new file, `test_settings_category_sweep.py`, `test_settings_tools_hub.py`, `test_mcp_permissions_handoff.py`, `-n 4`): 113 passed, 2 failed. Both failures are the disarm test above (`NoMatches`), which also fails on dev.
- Linux, same 9 files: 115 passed.
- `test_settings_tools_hub.py::test_tools_triad_fits_settings_detail_pane_at_120_columns` now runs under the app's stylesheets. The bare `DestinationHarness` gave the workbench 3 rows at 120x30 (5 with the pane strip), so the one-pane layout took over; the app gives it 59x15 and stacks.
- `Tests/CI`: 2494 passed, 3 skipped.
- `Tests/Architecture`, serially, with `--timeout=1800`: 1619 passed, 5 skipped, 1 failed. At the default 300 s, the diagnostic inventory tests hit the backstop because the machine was under a load of 50 to 90.
  - The run was split in two at `test_persistent_diagnostic_inventory.py`: 1220 + 405 = 1625 nodes.
  - The one failure is the known dev red that PR #4263 fixes: `test_every_persistence_source_symbol_has_reviewed_owner_row` lists 2 `studio_pending.py` rows.
- `Tests/Performance/test_screen_preimport_payload_budget.py`: 2 passed. Preflight (`PYTHON` 3.12.11): all checks passed, census 3233 (floor 3233). `ruff check tldw_chatbook --select F`: clean. `ruff_gate.py`: rc 0.

**Follow-ups (not in scope).**
- ~~Above 100 columns the workbench still stacks when it is under 66 cells wide, and the stacked inspector band clips the Test form's raw editor: 2 of 8 rows at 120x30, 6 of 8 at 120x40.~~ Fixed in review round 1 below. This note also understated it: from 127x30 to 148x30 the band painted 1 of 8 rows, and at 140x40 and 148x40, 5 of 8.
- Under the scratch-profile runner on macOS, `test_destination_shells.py` fails about 65 nodes with `RecoveryRequired: raw_source_selection_changed` on dev and on this branch alike.
- `test_tools_hub_embeds_mcp_workbench` fails on dev in 5 of 6 runs and on this branch in 7 of 7, with `NoMatches: SelectOverlay` while mounting a `Select`.
- Running set2's 37 failing MCP nodes twice each on dev and on this branch at `-n 2` gave 14 and 9 failures on dev, and 12 and 15 on this branch. Each failure seen only on this branch passed when rerun serially. One of them, `test_selecting_different_profile_while_armed_disarms`, failed once serially and then passed twice; it also failed once on dev.

**Review round 1 (2026-12-17).** Two Important, four Minor and four Nit findings, all fixed.
- **I1 (arrows).** While one pane shows, `MCPWorkbench.show_one_pane()` turns off `select_on_highlight` on the Tools and Audit canvases (the click-select mixin's own opt-out), and the deferred mount applies the same value. Arrows walk Tools, History and Findings; Enter, or a click on the highlighted row, opens it. Trade-off accepted by the coordinator: in one-pane mode a click on another row only highlights it. Three columns still select on highlight.
- **I2 (stacked bands).** Where the workbench would stack (under 66 cells), the panes show one at a time below `TOOLS_HUB_STACKED_ONE_PANE_MIN_HEIGHT = 30` rows (12 / the band's 40%). Sweep with the Test form open, raw editor and Run focused in turn:

| Size | Before (1cd4efda2c) | After |
| --- | --- | --- |
| 101x30 to 126x30 | stacked 59x15, editor 2 of 8 | one pane, 5 of 5 |
| 127x30 to 148x30 | stacked 59-65x13, editor 1 of 8 | one pane, 5 of 5 |
| 120x40 | stacked, 6 of 8 | one pane, 5 of 5 |
| 140x40, 148x40 | stacked, 5 of 8 | one pane, 5 of 5 |
| 120x50, 148x50 | stacked, 8 of 8 | stacked (59x35, 65x33), 8 of 8 |
| 150x30, 150x40, 160x30, 170x48 | three columns, 8 of 8 | unchanged |
| 80x28, 100x30 | three columns, 8 of 8 | unchanged |
| 80x24 | one pane, 5 of 5 | unchanged |
| 80x23 / 80x22 | one pane, 4 / 3 of 5 | 3 of 3 / 3 of 3 (M2) |
| 80x21 / 80x20 | 2 / 1 of 5 | 2 / 1 of 3: the inspector holds 2 and 1 rows |

  Run is whole at every size from 80x22 up.
- **M1 (bare harness).** The four one-pane rules are mirrored into `MCPWorkbench.BUNDLED_CSS`, with the lockstep comment. Dev's bare-harness triad test cannot pass again: the bare `DestinationHarness` gives the workbench 3 rows at 120x30, 4 at 120x40, 6 at 120x50 and 6 at 170x48 (the app: 15, 25, 35, 31), all under 12, so it shows one pane at every size, and nothing in it stacks. The triad test stays under `_AppStylesheetsHarness` and moves to 120x50, where the app still stacks. New pin `test_bare_harness_shows_one_workbench_pane_whole`: bare harness at 120x30, canvas alone and whole. Red without the mirror (`['rail'] == ['canvas']`: the rail takes the 3 rows) and on 1cd4efda2c.
- **M2 (short).** Under 7 workbench rows the grid also gets `.mcp-one-pane-short`, and the raw editor and raw result take 3 rows. 80x22 and 80x23 are whole; 80x22 is pinned.
- **M4 (result scroll).** `#mcp-inspector-test-result-raw-scroll` was 8 rows under `.mcp-compact` and painted 5 at 80x24 and 3 at 80x22. It now shares the editor's 5 (3 when short) and is whole at both; pinned at 80x24 and 80x22.
- **N1.** The workbench stops the selections it did not show (a stale History entry, an out-of-range finding, a tool with no profile context or no row), so they never reach the panel. **N2.** `show_pane` always records the pane and syncs only in one-pane mode. **N3.** The panel calls the new public `show_one_pane()` and `would_stack()`, not `_sync_compact_class()`. **N4.** Covered by I1's tests.
- **M3 (docs).** ADR-240 `Status:` line and index row: "Accepted; amended 2026-12-17 (TASK-47118)". The amendment adds the 30-row rule, the short rule, the arrow keys and N1, and corrects the closing paragraph (stacking needs 30 workbench rows, not 10). `mcp.md` and `settings.md` updated.
- `mcp_workbench.py` grew from 7,008 to 7,079 lines (the CSS mirror is 29 of them); its size-ratchet row is raised to 7,079 under the TASK-41630 owner rule.

**Round 1 red first** (scratch worktree at 1cd4efda2c, new tests): the 3 arrow tests failed (focus moved to `MCPInspector`), the ignore test failed (`EntrySelected()`: `['inspector'] == ['canvas']`), the editor test failed at `(120, 30)`, and the bare-harness pin failed (`['rail'] == ['canvas']`). The three-column test passed: it guards behaviour that must not change.

**Round 1 negative controls** (two scratch worktrees at 4320ce4b63, removed afterwards):
- A: `select_on_highlight` forced True, no `.mcp-one-pane-short`, no BUNDLED mirror. 5 failed, 2 passed: the 3 arrow tests (focus on `MCPInspector`), the bare pin, and the editor test at 80x22 only (raw editor 5 rows in a 3-row clip; raw result 3 of 5).
- B: `select_on_highlight` forced False, the old 12-row limit everywhere, no result-scroll rule, no N1 stops. 3 failed, 4 passed: the three-column test (no tool opened), the ignore test (`EntrySelected()`), and the editor test with exactly the expected misses: 120x30 and 127x30 stacked with the editor 2 and 1 of 8, and the result 5 of 8 at 80x24 and 3 of 8 at 80x22.
**Round 1 verification** (head 863e8fd092, run under the scratch-profile runner; the machine was at load 50-100):
- macOS, `-n 4`: the 8 files the round touched (`test_settings_tools_one_pane`, `test_settings_tools_hub`, `test_settings_category_sweep`, `test_mcp_permissions_handoff`, `test_mcp_compact_readability`, `test_mcp_inspector_compact_access`, `test_mcp_permission_reflow`, `test_mcp_server_action_ownership`): 104 passed, 4 failed. All 4 (`test_settings_registers_tools_category_and_mounts_pane` with `NoMatches: SelectOverlay`, `test_apply_navigation_context_accepts_bounded_tools_context`, `test_real_catalog_selected_row_stays_visible_after_resize`, `test_queued_action_cannot_run_in_hidden_mode_while_disarm_waits[delete]`) passed 4 of 4 when rerun serially. These are the mount races and the flaky disarm test listed in the follow-ups above.
- Linux (Docker `ubuntu:24.04`, Python 3.12, ext4 volumes, user `runner`, `-n 4`, network off): the same 8 files, 108 passed. Container and volumes removed afterwards.
- `Tests/CI` (`-n 4`): 2491 passed, 3 skipped, 3 failed. Two parakeet supervisor tests passed on a serial rerun. `test_a_stream_stopped_at_its_deadline_keeps_its_junit_and_failed_ids` fails serially here and on `origin/dev` 166adc977e (`FileNotFoundError` on the runner's scratch junit file), so it is not this branch.
- `Tests/Architecture`, serial, `--timeout=1800`: 1619 passed, 5 skipped, 1 failed: `test_backup_owner_inventory::test_every_persistence_source_symbol_has_reviewed_owner_row` (two `Widgets/Library/studio_pending.py` producers have no owner row). This branch does not touch that file or the inventory; it was not rerun on dev.
- Preflight (`PYTHON` 3.12.11, includes the CSS bundle sync check and the UI PR gate census, 3239 entries): all checks passed. `ruff_gate.py`: rc 0. `ruff --select F` on the changed files: 2 F401 in `Tests/UI/test_settings_tools_hub.py` (lines 21 and 822), both from older commits (46d6ecd976f, 2b68581f5e2), left alone.

**Review round 2** (head 34cbf8a158; a fresh reviewer, on Sonnet while the Opus weekly limit is reached). No Important findings.
- **Red-first reproduced.** The new tests on 1cd4efda2c's code gave 5 failed and 4 passed, each for its stated reason:
  - focus lands on the inspector after Down (three lists);
  - N1's stale selection switched panes;
  - the sweep found 120x30 and 127x30 stacked with the raw editor clipped, and 80x22 and the result scroll clipped.
- **Control reproduced.** Without the `select_on_highlight` assignments, the three arrow-walk tests fail and the three-column test stays green.
- **Unpinned sizes.** Measured at 110x29, 140x31, 120x43 to 120x45, 147x46, 149x27 to 160x27, 101x30, 149x40, 100x27, 100x28 and 90x40, all whole. The 30-row limit flips between 120x44 and 120x45, and the stacking cutoff between 148 and 149 columns. 81x21 paints the raw editor 2 of 3 rows, the documented limit below 80x22.
- **Minor: nothing pinned the restore.** No test left one-pane mode and checked that the lists select on highlight again. Fixed:
  - `test_leaving_one_pane_restores_select_on_highlight` goes from 80x24 to 100x30, presses Down, and asserts that the inspector follows and focus stays on the list.
  - Control: with the restore removed (`select_on_highlight` set only to False), the new test fails and the three-column test passes.
  - The sweep also pins the ADR's boundary at 127 columns: 127x46 is one pane and 127x47 is stacked.
  - The whole file at HEAD: 10 passed.
  - It is laned by node; the floor is 3,239 + 1 = 3,240.

**PR CI and the rebase (#4274, 2026-12-18).** The first PR run failed on the boot CSS budget, one parity test and dev's size ratchet; the rebase and review round 4 follow:
- **Boot CSS:** 608,637 B against the 608,090 B ratchet (ADR-097). M1's bundled mirror is cut to the hiding: five `display: none` selectors that hide the panes not shown, with no `display: block` overrides. A host without the app sheet still shows one pane, so the bare-harness pin passes, but it keeps triad sizing: full width, inspector padding and the 5-row (3 when short) raw editor and result come only from `_agentic_terminal.tcss`. In the app both apply, and the app sheet's rules win. Boot CSS is now 607,940 B. `mcp_workbench.py` is 7,060 lines; its size row is lowered from 7,079.
- **`test_mcp_forced_loading_state_stays_inside_workbench`** pinned the stacked layout at 140x42, which is one pane under this task (stacking needs 30 workbench rows, 47 terminal rows from 127 columns). It now runs at 140x48.
- **The size-ratchet red** (`local_tool_provider.py`) was dev's, fixed by #4277 (TASK-47547).
- **Rebased onto dev 9408f19d0d,** `settings_screen.py` measured 35,047 against dev's 35,041 row. Dev's file had grown to 35,030, and this branch adds 17 lines (the Tools & MCP width table, Back keeping its focus painted). Under the TASK-41630 owner rule the row is raised by those lines to 35,047.
- **Load race in two un-xfailed reflow tests.** On 9408f19d0d, the changed-test run at `-n 4` (load ~45) failed `test_real_catalog_selected_row_stays_visible_after_resize`: the selected row's clip was 0 rows high. Serially it passed 3 of 3 (dev xfails it). The test read the row after a fixed `_settle`, but after a resize the workbench re-lays out and scrolls the cursor row back a frame or more later. Both tests this task un-xfailed now read through `_wait_readable`. It waits up to 5 s for the row to read whole, asserts, settles once more and asserts again. A row that never reads still fails with the real error, and a row that reads for only a frame fails too. This pins convergence, not a frame count: a product change that brought the row back late, within 5 s, would now pass the first test. The second test scrolls the cursor in itself. The file then gave 9 passed in 3 of 3 runs at `-n 4`. That was at load ~10; it was not re-run at the failing run's load (~45). Review round 6 (Sonnet) raised the convergence and stability points and the KeyError wording; all are answered here.
- **Review round 4** (Sonnet) found no Important. Its Minor (comments did not say the copy hides but does not size) and its Nit (this file's M1 line still said "mirrored") are answered here and in the two CSS comments.

**Second rebase, onto dev e7a957f21f (2026-12-19).** Dev had raised the `settings_screen.py` row for TASK-47560 and TASK-47119 (35,046), so the ratchet table conflicted. Dev's table was taken, and this PR's rows were set from fresh measurements:
- `settings_screen.py` measures 35,063, dev's 35,046 plus this PR's 17.
- `mcp_workbench.py` measures 7,060, dev's 7,010 plus 50.
- The pre-import pass measured 427,957, dev's 427,739 plus 218, all in `settings`, with no new module. The earlier 428,037 was against dev 9408f19d0d's 427,819. The scrollbar fix below adds 8, so the pin is 427,965.

**The reflow race's root cause (2026-12-19).** After the second rebase, `test_real_catalog_selected_row_stays_visible_after_resize` failed once more in the changed-test run (`-n 4`, load ~22), even with the 5 s convergence wait. A stress probe reproduced it: 30 copies on 10 workers failed 7 of 114 runs. A trace of every reflow, reveal and table resize showed the cause:
- At 80x24 the matrix is 70x3, and its content is 71 wide against 68 usable, so a horizontal scrollbar shows. That leaves one data row.
- After the last resize back to 80x24, the rebuild's idle pass sets the new virtual size. The reveal can then run before the layout adds the scrollbar, so it scrolls for a 3-row window (`scroll_y` 64).
- The scrollbar then takes a row, and the cursor row sits under it. The table's outer size does not change, so no Resize fires and nothing reveals it again.

Fix: `MCPPermissionsTable._watch_show_horizontal_scrollbar` posts the table's existing `Resized` message ("the matrix viewport changed independently of its outer canvas"), so the canvas reflows and reveals after the next refresh. Textual's own `TextArea._watch_show_vertical_scrollbar` does the same. After the fix, 120 of 120 stressed runs passed at load 22-27.
- `test_a_new_horizontal_scrollbar_keeps_the_selected_row_visible` pins the cause deterministically: a widened Tags cell adds the scrollbar with the canvas and table sizes unchanged. It fails without the watcher (the row's paint region has height 0) and passes with it.
- `mcp_permissions_mode.py` grows 1,680 -> 1,688 (+8), raised under the TASK-41630 rule.
- Two unused imports in `Tests/UI/test_settings_tools_hub.py` (`MCPPermissionStore`, `WEB_DEEP_SEARCH_GATE_KEY`, F401, also on dev) are removed, because this PR changes that file.

**Rebase onto dev 347ab20d08 (2026-12-19).** The census block now sits beside its files' entries, with the floor bumps renumbered onto dev's floor (3332 + 3 + 6 + 1 = 3342). The pre-import pin was re-measured as paired arms: dev 347ab20d08 427,829 -> head 428,055, still +226, all in `settings`.
<!-- SECTION:NOTES:END -->
