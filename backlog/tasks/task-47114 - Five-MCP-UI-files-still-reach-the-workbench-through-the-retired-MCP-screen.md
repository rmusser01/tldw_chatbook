---
id: TASK-47114
title: Five MCP UI files still reach the workbench through the retired MCP screen
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-14 01:55'
updated_date: '2026-12-17 06:01'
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
- bb6a2a9680 and 05ba5a9753: strict xfails on the 15 nodes, from one helper, `too_small(raises, match)`. Since round 3 it lives in the light module `Tests/UI/tools_hub_layout_marks.py`, so `test_mcp_server_action_ownership.py` can mark a parameter without importing a full-app test module at collection. Each mark is `xfail(strict=True, raises=pytest.RaisesExc(<type>, match=<its own failure>))`, with the reason naming TASK-47118. Type alone would also accept any other assertion in the node (lessons, TASK-42659), so each mark also matches the message:
  - the purpose node: `AssertionError`, `assert '(Server|Local)' in`, the Source select's label check;
  - the matrix nodes: `KeyError`, `mcp-perm-table`, the paint lookup of the unpainted table;
  - the empty-state node: `AssertionError`, `assert Region\(`;
  - the server toolbar node: `KeyError`, `mcp-detail-edit`;
  - the inspector node: `AssertionError`, `Size\(width=80, height=24\)`.
  Only the server toolbar test has a size parameter, so its mark sits on `pytest.param((80, 24), ...)` and `[size1]` stays unmarked. The other tests size themselves in a loop, and every one of their nodes fails, so their mark sits on the function. The four inspector nodes fail at 80x24 first; 100x30 is in the reason. No assertion, size or theme changed.
- bb6a2a9680 also fixes the harness, `Tests/private_profile.py`. The child applies a case's xfail mark itself, so `raises=` and `strict` are checked against the real failure. The parent, though, turned the child's expected failure into a SKIP: the first marked run reported `1 skipped`. It now reports an xfail when the case carries an xfail mark, and an unmarked child xfail stays a skip, as the storage-census case pins. The pin is `test_a_marked_xfail_reports_the_childs_own_outcome[expected|unrelated|passes]` in `Tests/CI/test_private_profile_child_deadline.py`, with a real child under a strict mark. With the parent change reverted, `[expected]` fails (`Skipped is not XFailed`) and the other two pass.
- Round 3 (review), so that a strict mark is actually enforced:
  - The parent carries the same mark and calls `pytest.fail` when its child fails or XPASSes. A mark whose `raises=` is unset or accepts `Failed` therefore turned either outcome into the parent's XFAIL. This was true before this branch too.
  - `Tests/private_profile.py` now has a `pytest_collection_modifyitems(items)`, which `Tests/conftest.py` calls from its own hook. It raises `pytest.UsageError` for any `@private_profile_test` case whose xfail mark's `raises=` is unset, or could match `Failed`: `BaseException`, `Failed` itself, or an untyped `RaisesExc`. It works at collection because a check inside the call would be swallowed by the same mark.
  - The parent passes `--runxfail` to the child. Under `--runxfail` it used to report the marked node as SKIPPED, because the child still xfailed and `pytest.xfail` is a no-op in the parent.
  - The harness's xfail check is now `get_closest_marker("xfail") is not None`, and the `_as_parent` fake answers by marker name.
  - Not pinned here: `pytest>=8.4` (the suite already uses `pytest.RaisesExc`, 8.4+, and CI installs pytest unpinned, so it gets a current one). The pin touches UI dependency manifests (TASK-43230), which would send this PR through the full UI lane, so it was dropped from this branch; a manifest-only PR can add it.
- Round 4 (review round 2), fbe35dd1ea and 2ff70a2e27 (docstring):
  - Under xdist a worker's `UsageError` never reached the controller. The run ended in `INTERNALERROR … AssertionError: ('<node>', <WorkerController gw0>)` with rc=3 and no rule text. A worker now flags each refused case instead. A `tryfirst` `pytest_runtest_makereport` wrapper, imported into the root conftest beside `pytest_exception_interact`, fails the case at setup with the rule and the nodes, after the xfail plugin has run. Serial runs keep the `UsageError`.
  - The refused set is now:
    - unset, or not an exception type (a string raised `TypeError` before);
    - `object`, `BaseException`, `OutcomeException` or `Failed`;
    - a `RaisesExc` with no type (`match=` or `check=` only);
    - a tuple holding any of these;
    - a `RaisesGroup` with `allow_unwrapped=True` around one of these. pytest matches a bare exception only through that single member.
  - `raises=()` never matches anything, so it is allowed. The usage error lists the whole set.
  - The docstring says marks are read by presence, so `xfail(False, …)` and `run=False` are refused too. It also says the check runs before `-k`/`-m` deselection, and that a `raises=` naming an exception the parent itself raises (`ET.ParseError`, `OSError`, `KeyError`) could swallow it.
  - `runxfail` is read with `getattr`; the option is absent under `-p no:skipping`.
  - The xfail pins now simulate a parent without `--runxfail`, so they pass under an outer `--runxfail`. The marked-xfail pin also restores the real `pytest.xfail`, which `--runxfail` turns into a no-op in that process.
  - New pin, `test_the_root_conftest_refuses_a_masking_xfail`. It calls the root conftest's own hook with a fake private case: a serial config gets the `UsageError`, and a worker config gets the flag. It also checks that the makereport wrapper is registered.
- Round 5 (review round 3), 59e7bcda32:
  - `test_the_refusal_wrapper_is_outermost` checks that the private-profile makereport wrapper is the last hookimpl. pluggy calls the list from its end, so the wrapper runs after the skipping plugin's and after every other wrapper.
  - `test_an_xdist_worker_fails_each_refused_case_at_setup` runs a generated module with a refused `run=False` case and a refused unset-mark case, under `-n 1`. Each case reports ERROR at setup with the rule and only its own node id. The summary is exactly `2 errors`, and neither body writes its marker file. The `run=False` case run alone also exits 1.
  - Each refused case's text now names only its own node; the serial `UsageError` still lists them all.
  - A setup's own longrepr (a real error, or `[NOTRUN]`) is kept after the refusal text.
  - The docstrings note three limits: `--noconftest` runs have no check; tmpdir records the setup as passed (this matters only under `tmp_path_retention_policy="failed"`); and `--pdb` stops on a refused `run=False` case's `[NOTRUN]` first. The pin file says why it imports `_pytest.outcomes`.
- No product code changed.

**Negative controls**
- Navigation: the base run is the control, with 17 `TimeoutError` at the `"mcp"` wait and 4 `AttributeError`.
- Purpose id: `#mcp-purpose` raises `NoMatches` on the shipped pane (the macOS run before the re-pin, both themes).
- The four newly green real-app audit nodes: with `_open_audit_tool` and `_open_audit_permission` using the captured definition (`current = tool`), all 4 fail ('Search the docs.' == 'Search the refreshed catalog.'). Restored.
- The newly green `[size1]` toolbar nodes run the same assertions that fail at `[size0]`, so they are live.
- XPASS(strict): with the marked toolbar param run at 170x48, both `[size0]` nodes fail with `[XPASS(strict)] TASK-47118: ...` (macOS, on both bb6a2a9680 and 05ba5a9753).
- An unrelated error: with `_hub_workbench` waiting for the retired screen, all 15 marked nodes fail with `TimeoutError` (0 XFAIL).
- Another assertion in the same node: with the purpose-copy check made to fail, both purpose nodes fail with its own `AssertionError` instead of xfailing.
- Collection refusal: `test_an_xfail_that_could_hide_the_childs_outcome_is_a_usage_error` runs a real `pytest --collect-only` on a generated module. It has 8 cases: unset, `BaseException`, `Failed` and untyped `RaisesExc` are refused (exit 4), while `AssertionError`, a tuple, a typed `RaisesExc` and an unmarked plain test collect. With the refusal disabled, the 4 refused cases fail.
- In the real suite: with `too_small` built with `raises=None`, collecting `test_mcp_server_action_ownership.py` stops with exit 4 and names both `[size0]` nodes. Restored, it collects 17.
- `--runxfail`: `test_parent_runxfail_reaches_child_command[True-1]` fails with the passthrough removed. On the real node `test_server_toolbar_and_confirmation_are_fully_visible[size0-textual-dark]`, `--runxfail` now reports FAILED with the child's `KeyError: Button(id='mcp-detail-edit', …)`. With the passthrough removed, it reported `1 skipped`.
- Round 4, xdist: the same unset-mark control run with `-n 2`. Before: `INTERNALERROR` with rc=3 and no rule text. After: `ERROR at setup` for both `[size0]` nodes, each showing the rule and the node, 15 passed, rc=1.
- Round 4, refused set: restoring the round-3 predicate fails the `a-string`, `unwrapped-group-of-base` and `empty-tuple-never-matches` cases of the refusal pin, which now has 17 cases.
- Round 4, wiring: with the root conftest's call removed, `test_the_root_conftest_refuses_a_masking_xfail` fails.
- Round 4, `--runxfail`: without the pins' runxfail fixes, an outer `--runxfail` fails 5 pins (the storage census `[xfail-off|xfail-on|xfail_leaked-off]` and the marked-xfail `[expected|passes]`). With them, 59 passed and 3 skipped.
- Round 5, wrapper phase: with the check on `"call"`, the `-n 1` pin fails. The run gives `XFAIL test_refused.py::test_not_run - [NOTRUN] zq-notrun` and `FAILED test_refused.py::test_unset`, whose body ran.
- Round 5, `del report.wasxfail` removed: the lone `run=False` run exits 0, and the pin fails.
- Round 5, `tryfirst` removed: tmpdir's wrapper sits outside the refusal wrapper, and the ordering pin fails.

**Counts**

| Run | macOS (`-n 4`) | Linux (`-n 4`) |
|---|---|---|
| Base 4c3b1cedac | 21 failed, 31 passed | 21 failed, 31 passed (17 `TimeoutError`, 4 `AttributeError`) |
| 9c69c2a3e2 (drift fix) | 15 failed, 37 passed (also serial, 340 s) | 15 failed, 37 passed, the same 15 node ids as macOS |
| 05ba5a9753 (strict xfails) | 37 passed, 15 xfailed | 37 passed, 15 xfailed |
| 912b95f706 (round 3) | 37 passed, 15 xfailed | 37 passed, 15 xfailed |
| fbe35dd1ea (round 4) | 37 passed, 15 xfailed | 37 passed, 15 xfailed (with the pin and failure-report files: 85 passed, 3 skipped, 15 xfailed) |
| 59e7bcda32 (round 5) | 37 passed, 15 xfailed | not re-run (the five files and the marks did not change) |

Round 3 ran the five files together with the harness suites: `Tests/CI/test_private_profile_child_deadline.py` (now 37 nodes, 3 of them child-only skips), `Tests/test_private_profile_failure_report.py`, `Tests/test_private_profile_coverage.py` and `Tests/CI/test_pytest_timeout_rearm.py`.
- macOS: 86 passed, 3 skipped, 15 xfailed.
- Linux, the five files plus the CI pin and failure-report files: 75 passed, 3 skipped, 15 xfailed.
- `Tests/test_private_profile_coverage.py` cannot run in the Linux container. At base 4c3b1cedac all 4 of its nodes fail when run alone (`FileNotFoundError` under `-p no:cacheprovider`), and beside other files 3 fail on `No module named 'pytest_cov'`.
- A `--collect-only` of the whole `Tests/` tree collects 148,880 tests with exit 0, so no existing private-profile test carries a mark the new check refuses.

Round 4: the same macOS set gives 96 passed, 3 skipped and 15 xfailed; the pin file grew to 47 nodes. Under an outer `--runxfail`, the pin and harness suites give 59 passed and 3 skipped. A whole-`Tests/` `--collect-only` collects 148,890 tests with exit 0, so the wider rule refuses no existing test. A serial run with the unset-mark control still stops with exit 4 and prints the new rule text.

Round 5: the same macOS set gives 98 passed, 3 skipped and 15 xfailed; the pin file grew to 49 nodes. Under an outer `--runxfail`, the pin and harness suites give 61 passed and 3 skipped.

**Lanes.** No PR lane runs any of the five files: no path in `.github/workflows` or `scripts/` names them, and `ui_pr_gate_census.txt` lists none of them. Proposed, not applied, for the UI Fast Lane census: the 37 green nodes and the 15 strict-xfail nodes, which is every node of the five files, so the entries are the five files whole.
- The xfail nodes are on the lane for their XPASS(strict) tripwire, and so that any unrelated breakage (for example a `TimeoutError` at the navigation wait) fails the PR. They stop at their first 80x24 check and cost about 9 s each, mostly the private-profile child's start-up.
- Serial on macOS at the lane's `--timeout=180`, the 52 nodes take 331 s: 191 s green, 140 s xfail. This was measured when the 15 failed outright; they stop at the same line under the mark.
```
# TASK-47114 (2026-12-14): red on dev since #3140 (the retired MCP route) and on
# no PR lane. All 52 nodes: 37 green and 15 strict xfails pending TASK-47118,
# kept for their XPASS tripwire. Serial, macOS: 331 s (server action ownership
# 84 s, audit catalog freshness 77 s, permission reflow 67 s, compact
# readability 61 s, inspector compact access 42 s).
Tests/UI/test_mcp_audit_catalog_freshness.py
Tests/UI/test_mcp_compact_readability.py
Tests/UI/test_mcp_permission_reflow.py
Tests/UI/test_mcp_server_action_ownership.py
Tests/UI/test_mcp_inspector_compact_access.py
Tests/UI/test_mcp_inspector_guidance.py
```

A sixth file, `Tests/UI/test_mcp_inspector_guidance.py`, opens the workbench through the same `_open` helper from `test_mcp_compact_readability.py`, so this change fixes it too: 9 passed on macOS after the rebase onto dev 3645cb9dbc (2026-12-17). It is on no PR lane either, so it joins the proposed entries above.

**The 15 strict-xfail nodes** (TASK-47118):
- `test_mcp_compact_readability.py`: `test_purpose_and_both_source_labels_are_fully_painted`, `test_tool_and_state_stay_readable_through_resize_without_mutation` and `test_tools_empty_recovery_action_is_visible_when_focused`, each `[textual-dark|textual-light]`.
- `test_mcp_permission_reflow.py`: `test_real_catalog_selected_row_stays_visible_after_resize`, and `test_production_permission_reflow_converges_through_repeated_resizes[textual-dark|textual-light]`.
- `test_mcp_server_action_ownership.py`: `test_server_toolbar_and_confirmation_are_fully_visible[size0-textual-dark|size0-textual-light]`.
- `test_mcp_inspector_compact_access.py`: `test_test_form_controls_remain_reachable_through_resize`, all four.

**Verification**
- `ruff --select F`: clean on the five files, `Tests/private_profile.py` and the CI pin file.
- `Tests/lint/ruff_gate.py`: RATCHET OK (1065 ≤ 1099).
- Preflight: passed on the final tree (round 3 included).
- `ruff format`: the touched lines are in its shape. `Tests/conftest.py` has older lines ruff would reflow, and they were left alone.
- Size ratchets: no product code changed, so they do not apply.
- Lessons: one entry beside TASK-36952.3.2's in `lessons-testing-evidence.md`. TASK-35151's verification had filed these files' failures as "pre-existing env blocks" with "IDENTICAL failure lists"; at its base they were the stale wait (Linux, fd4df0a534: 17 `TimeoutError`, 4 `AttributeError`).
<!-- SECTION:NOTES:END -->
