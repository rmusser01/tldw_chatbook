---
id: TASK-47118
title: Settings Tools & MCP is too small at 80x24 for the permission matrix, server toolbar and Test form
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-14 05:58'
updated_date: '2026-12-17 09:40'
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
- [ ] #1 The owner's decision on how Settings ▸ Tools & MCP behaves at 80x24 and 100x30 is recorded, as an ADR-240 amendment or in this task's notes
- [ ] #2 At the decided sizes, these are painted whole when focused: the permission matrix rows, the server toolbar and its delete confirmation, the rail's Source select, the Tools empty-state action and the inspector's Test form. The canvas is not cut off at its right edge (today the stacked row's 40-cell minimum overflows a 38-cell grid), and the mode strip shows all four chips
- [ ] #3 The strict xfail marks TASK-47114 put on the 15 nodes are removed, and those nodes pass on macOS and in a CI-like Linux run, at the sizes they name or at the sizes the decision records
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
