---
id: TASK-47114
title: Five MCP UI files still reach the workbench through the retired MCP screen
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-14 09:51'
updated_date: '2026-12-14 06:30'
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
- [x] #2 Any red left after that is named as drift or defect and fixed or filed, with no assertion weakened
- [x] #3 Lane entries are proposed for the five files
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reach the workbench where ADR-240 (#3140) put it: one helper beside `_open` in `test_mcp_compact_readability.py` navigates the bare `mcp` route, waits for `SettingsScreen` with a mounted `MCPWorkbench`, and returns it (the TASK-47113 shape). The five files' six call sites use it.
2. Run the five files on macOS and in the CI-like Linux container. For every red left, read the failure, name it drift or defect, and find when it went red by first-parent dev merges if the cause is unclear.
3. Compact and geometry tests keep their sizes and checks. Measure the workbench's width inside the Settings detail pane at each named size; a layout that no longer fits is a product question, not a loosened test.
4. Negative controls: the base run is the control for the navigation fix; any re-pin or product fix gets its own revert control.
5. Ruff F, `ruff_gate.py`, preflight; lane proposal in the notes; file follow-ups for anything left.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All five files now reach the workbench in Settings ▸ Tools & MCP, and 37 of their 52 nodes pass (31 did at base). `test_mcp_audit_catalog_freshness.py` passes whole. The other 15 nodes fail at 80x24, and four of them also at 100x30, because the Settings pane is too small for the workbench at those sizes. That is not drift: the tests check what their names say at the sizes they name, and the shipped layout fails them. It is a product defect left by #3140 unless the owner sets a minimum size for this category, and which layout the pane should have there is the owner's call. It is filed as TASK-47118 with the measurements below, and no size, theme or assertion was changed. AC #1 stays open until that decision, so this task stays In Progress.

**AC #1 is open: the 15 nodes are strict xfails pending TASK-47118.** The coordinator decided that the drift fix lands now. Each of the 15 nodes carries `xfail(strict=True)` bound to its own failure, so the files run green (37 passed, 15 xfailed) without any assertion changing. When TASK-47118 lands, its AC #3 removes the marks.

**Bisect method.** Runs used the CI-like Linux container (`lrun.sh`, trees from `git archive`). To run the fixed test files on an older dev tree, an unreferenced commit (`commit-tree` over a temporary index) grafted the five files onto that first-parent merge. Steps were checked by hand; no `git bisect run`.

**Cause per file**

| File | Red at base | Cause | Class | Went red (Linux) |
|---|---|---|---|---|
| `test_mcp_audit_catalog_freshness.py` | 4 | `app.screen.workbench`: `SettingsScreen` has no such attribute | drift | #3140 88fe3108e5. At its first parent ce4aa4a231 all 52 nodes of the five files pass. |
| `test_mcp_compact_readability.py` | 6 | The stale `screen_name == "mcp"` wait. Behind it: (a) the purpose line is `#tools-hub-purpose` (the #3140 port renamed `#mcp-purpose`); (b) at 80x24 the rail's Source select paints its border where its label should be (2 nodes); (c) the permission matrix gets 0 rows (2); (d) the Tools empty state clips its Add server button (2) | wait and (a): drift. (b)-(d): layout, TASK-47118 | wait, (c), (d): #3140. (b): #3346 18482c1cf7, with its first parent 2dcf038cb8 green (see below) |
| `test_mcp_permission_reflow.py` | 3 | The stale wait. Behind it, at 80x24, the matrix gets 0 rows (3 nodes) | drift, then layout | #3140 |
| `test_mcp_server_action_ownership.py` | 4 | The stale wait. Behind it, `[size1]` (170x48) passes. In `[size0]` (80x24) the detail toolbar sits below the canvas's 3 rows, so the focused Edit button is not painted | drift, then layout | #3140 |
| `test_mcp_inspector_compact_access.py` | 4 | The stale wait. Behind it, at 80x24 the Test tool button is not painted. At 100x30 the 6-row inspector band shows 2 rows of the Test form's field (3-row Input, 8-row raw editor) | drift, then layout | #3140 |

**Measured geometry.** Settings figures come from a real-app probe (macOS, 4c3b1cedac plus the fix). Retired-screen figures come from a Linux probe at ce4aa4a231. The probes were deleted afterwards.

| Size | Retired MCP screen | Settings ▸ Tools & MCP |
|---|---|---|
| 80x24 | workbench 80x16: rail 16, canvas 44, inspector 20, each 16 rows; matrix 39x9 | workbench 38x7, stacked: rail 16x3; canvas 24x3, whose right 2 cells are cut because the row's 40-cell minimum exceeds the 38-cell grid; inspector band 38x4; matrix 19x0 |
| 100x30 | workbench 100x22: canvas 63x22, inspector 20x22; matrix 58x14 | workbench 58x15, stacked: canvas 42x9, inspector band 58x6; matrix 37x4 |
| 120x40 | - | 59x25 stacked; matrix 38x9 |
| 170x48 | - | 87x31 triad; matrix 46x20 |

At 80x24 the category list, the State banner (3 rows), the purpose line (3 rows) and the mode strip take the rest of the pane. Every red is at these two sizes. A temporary run with every `(80, 24)` replaced by `(100, 30)` (not committed) passed 48 and failed 4: the inspector nodes, at 100x30, with a 3-row field clipped to 2.

**The Source select (b) went red later.** With the fixed files, #3140's merge and TASK-35151's merge (#3193) both fail 13 nodes in Linux, and both purpose nodes pass. A manual first-parent bisect, 10 steps over 849 first-parent commits, puts the change at #3346, 18482c1cf7 (2dcf038cb8 green). The cause, from a Linux probe on both trees: before #3346, `_update_draft_status_widgets` rewrote the State banner for any category. Tools & MCP therefore showed the Prompts line, "State: Per-item Save/Reset | Each prompt saves and resets on its own." (2 rows). #3346 updates it only for the active category, so the pane now shows its own 3-row state. That one row took the rail from 4 rows to 3, and the Source select's label row went under the rail's border. #3346's change is correct; the layout had one row of margin.

**Changes**
- 9c69c2a3e2: `_hub_workbench(pilot)` sits beside `_open` in `test_mcp_compact_readability.py`. It navigates the bare `mcp` route, waits for `SettingsScreen` with a mounted `MCPWorkbench`, and returns it, the TASK-47113 shape. The six call sites in the five files use it. The purpose check reads `#tools-hub-purpose`.
- bb6a2a9680 and 05ba5a9753: strict xfails on the 15 nodes, from one helper, `_too_small(raises, match)`, in `test_mcp_compact_readability.py`. Each mark is `xfail(strict=True, raises=pytest.RaisesExc(<type>, match=<its own failure>))`, with the reason naming TASK-47118. Type alone would also accept any other assertion in the node (lessons, TASK-42659), so each mark also matches the message:
  - the purpose node: `AssertionError`, `assert '(Server|Local)' in`, the Source select's label check;
  - the matrix nodes: `KeyError`, `mcp-perm-table`, the paint lookup of the unpainted table;
  - the empty-state node: `AssertionError`, `assert Region\(`;
  - the server toolbar node: `KeyError`, `mcp-detail-edit`;
  - the inspector node: `AssertionError`, `Size\(width=80, height=24\)`.
  Only the server toolbar test has a size parameter, so its mark sits on `pytest.param((80, 24), ...)` and `[size1]` stays unmarked. The other tests size themselves in a loop, and every one of their nodes fails, so their mark sits on the function. The four inspector nodes fail at 80x24 first; 100x30 is in the reason. No assertion, size or theme changed.
- bb6a2a9680 also fixes the harness, `Tests/private_profile.py`. The child applies a case's xfail mark itself, so `raises=` and `strict` are checked against the real failure. The parent, though, turned the child's expected failure into a SKIP: the first marked run reported `1 skipped`. It now reports an xfail when the case carries an xfail mark, and an unmarked child xfail stays a skip, as the storage-census case pins. The pin is `test_a_marked_xfail_reports_the_childs_own_outcome[expected|unrelated|passes]` in `Tests/CI/test_private_profile_child_deadline.py`, with a real child under a strict mark. With the parent change reverted, `[expected]` fails (`Skipped is not XFailed`) and the other two pass.
- No product code changed.

**Negative controls**
- Navigation: the base run is the control, with 17 `TimeoutError` at the `"mcp"` wait and 4 `AttributeError`.
- Purpose id: `#mcp-purpose` raises `NoMatches` on the shipped pane (the macOS run before the re-pin, both themes).
- The four newly green real-app audit nodes: with `_open_audit_tool` and `_open_audit_permission` using the captured definition (`current = tool`), all 4 fail ('Search the docs.' == 'Search the refreshed catalog.'). Restored.
- The newly green `[size1]` toolbar nodes run the same assertions that fail at `[size0]`, so they are live.
- XPASS(strict): with the marked toolbar param run at 170x48, both `[size0]` nodes fail with `[XPASS(strict)] TASK-47118: ...` (macOS, on both bb6a2a9680 and 05ba5a9753).
- An unrelated error: with `_hub_workbench` waiting for the retired screen, all 15 marked nodes fail with `TimeoutError` (0 XFAIL).
- Another assertion in the same node: with the purpose-copy check made to fail, both purpose nodes fail with its own `AssertionError` instead of xfailing.

**Counts**

| Run | macOS (`-n 4`) | Linux (`-n 4`) |
|---|---|---|
| Base 4c3b1cedac | 21 failed, 31 passed | 21 failed, 31 passed (17 `TimeoutError`, 4 `AttributeError`) |
| 9c69c2a3e2 (drift fix) | 15 failed, 37 passed (also serial, 340 s) | 15 failed, 37 passed, the same 15 node ids as macOS |
| 05ba5a9753 (strict xfails) | 37 passed, 15 xfailed | 37 passed, 15 xfailed |

The harness suites (`Tests/CI/test_private_profile_child_deadline.py`, `Tests/test_private_profile_failure_report.py`, `Tests/test_private_profile_coverage.py`) give 32 passed and 3 skipped on macOS. The skips are the child-only nodes. On Linux the CI pin file and the failure-report file give 28 passed and 3 skipped (the same run as the five files: 65 passed, 3 skipped, 15 xfailed). `Tests/test_private_profile_coverage.py` cannot run in this container: at base 4c3b1cedac all 4 nodes fail alone (`FileNotFoundError` under `-p no:cacheprovider`), and beside other files 3 fail on `No module named 'pytest_cov'`.

**Lanes.** No PR lane runs any of the five files: no path in `.github/workflows` or `scripts/` names them, and `ui_pr_gate_census.txt` lists none of them. Proposed, not applied, for the UI Fast Lane census: the 37 green nodes by node id. Serial on macOS at the lane's `--timeout=180` they take 191 s. The 15 xfailed nodes join after TASK-47118, and the inspector file then joins whole.
```
# TASK-47114 (2026-12-14): red on dev since #3140 (the retired MCP route) and on
# no PR lane. The 37 green nodes; serial, macOS: 191 s (audit catalog freshness
# 77 s, server action ownership 67 s, permission reflow 36 s, compact
# readability 11 s). The 15 strict-xfail nodes join after TASK-47118.
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[disconnected-permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[disconnected-tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[removed-permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[removed-tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[replaced-permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_resolves_catalog_published_while_clearing[replaced-tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_waits_for_in_progress_catalog_publication[permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_audit_waits_for_in_progress_catalog_publication[tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_catalog_navigation_rejects_profile_change_during_row_selection[permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_catalog_navigation_rejects_profile_change_during_row_selection[tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_real_app_audit_action_renders_refreshed_definition[textual-dark-permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_real_app_audit_action_renders_refreshed_definition[textual-dark-tools]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_real_app_audit_action_renders_refreshed_definition[textual-light-permissions]
Tests/UI/test_mcp_audit_catalog_freshness.py::test_real_app_audit_action_renders_refreshed_definition[textual-light-tools]
Tests/UI/test_mcp_compact_readability.py::test_wrapped_unicode_rows_keep_filter_and_exact_action_context[False]
Tests/UI/test_mcp_compact_readability.py::test_wrapped_unicode_rows_keep_filter_and_exact_action_context[True]
Tests/UI/test_mcp_permission_reflow.py::test_child_height_change_reveals_selected_row_without_rebuilding
Tests/UI/test_mcp_permission_reflow.py::test_child_viewport_change_reflows_without_outer_resize[1]
Tests/UI/test_mcp_permission_reflow.py::test_child_viewport_change_reflows_without_outer_resize[60]
Tests/UI/test_mcp_permission_reflow.py::test_matrix_count_resize_and_filter_keep_exact_visible_action[False]
Tests/UI/test_mcp_permission_reflow.py::test_matrix_count_resize_and_filter_keep_exact_visible_action[True]
Tests/UI/test_mcp_permission_reflow.py::test_reflow_does_not_swallow_new_enter_on_retained_permission_row
Tests/UI/test_mcp_server_action_ownership.py::test_accepted_delete_keeps_its_target_across_toolbar_rebuild
Tests/UI/test_mcp_server_action_ownership.py::test_hidden_server_toolbar_cannot_dispatch_while_edit_form_is_open
Tests/UI/test_mcp_server_action_ownership.py::test_old_server_action_is_retired_before_first_detail_refresh_await
Tests/UI/test_mcp_server_action_ownership.py::test_queued_action_cannot_run_in_hidden_mode_while_disarm_waits[delete-confirm]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_action_cannot_run_in_hidden_mode_while_disarm_waits[delete]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_action_cannot_run_in_hidden_mode_while_disarm_waits[disconnect]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[connect]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[delete-cancel]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[delete-confirm]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[delete]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[disconnect]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[edit]
Tests/UI/test_mcp_server_action_ownership.py::test_queued_server_action_is_rejected_after_detail_replacement[refresh]
Tests/UI/test_mcp_server_action_ownership.py::test_server_toolbar_and_confirmation_are_fully_visible[size1-textual-dark]
Tests/UI/test_mcp_server_action_ownership.py::test_server_toolbar_and_confirmation_are_fully_visible[size1-textual-light]
```

**The 15 strict-xfail nodes** (TASK-47118):
- `test_mcp_compact_readability.py`: `test_purpose_and_both_source_labels_are_fully_painted`, `test_tool_and_state_stay_readable_through_resize_without_mutation` and `test_tools_empty_recovery_action_is_visible_when_focused`, each `[textual-dark|textual-light]`.
- `test_mcp_permission_reflow.py`: `test_real_catalog_selected_row_stays_visible_after_resize`, and `test_production_permission_reflow_converges_through_repeated_resizes[textual-dark|textual-light]`.
- `test_mcp_server_action_ownership.py`: `test_server_toolbar_and_confirmation_are_fully_visible[size0-textual-dark|size0-textual-light]`.
- `test_mcp_inspector_compact_access.py`: `test_test_form_controls_remain_reachable_through_resize`, all four.

**Verification**
- `ruff --select F`: clean on the five files, `Tests/private_profile.py` and the CI pin file.
- `Tests/lint/ruff_gate.py`: RATCHET OK (1065 ≤ 1099).
- Preflight: passed on the final tree.
- Size ratchets: no product code changed, so they do not apply.
- Lessons: one entry beside TASK-36952.3.2's in `lessons-testing-evidence.md`. TASK-35151's verification had filed these files' failures as "pre-existing env blocks" with "IDENTICAL failure lists"; at its base they were the stale wait (Linux, fd4df0a534: 17 `TimeoutError`, 4 `AttributeError`).
<!-- SECTION:NOTES:END -->
