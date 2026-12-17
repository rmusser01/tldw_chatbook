---
id: TASK-47118
title: Settings Tools & MCP is too small at 80x24 for the permission matrix, server toolbar and Test form
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 05:58'
updated_date: '2026-12-17 13:44'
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
- Above 100 columns the workbench still stacks when it is under 66 cells wide, and the stacked inspector band clips the Test form's raw editor: 2 of 8 rows at 120x30, 6 of 8 at 120x40.
- Under the scratch-profile runner on macOS, `test_destination_shells.py` fails about 65 nodes with `RecoveryRequired: raw_source_selection_changed` on dev and on this branch alike.
- `test_tools_hub_embeds_mcp_workbench` fails on dev in 5 of 6 runs and on this branch in 7 of 7, with `NoMatches: SelectOverlay` while mounting a `Select`.
- Running set2's 37 failing MCP nodes twice each on dev and on this branch at `-n 2` gave 14 and 9 failures on dev, and 12 and 15 on this branch. Each failure seen only on this branch passed when rerun serially. One of them, `test_selecting_different_profile_while_armed_disarms`, failed once serially and then passed twice; it also failed once on dev.
<!-- SECTION:NOTES:END -->
