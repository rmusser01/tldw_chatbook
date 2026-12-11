---
id: TASK-44962
title: 'test_screen_navigation teardown races: Research and Library RAG workers query pruned children, MCP deep-link tests assert the workbench before it exists'
status: Done
assignee: []
created_date: '2026-12-03 16:26'
updated_date: '2026-12-11 09:20'
labels:
  - tests
  - bug
dependencies: []
references:
  - Tests/UI/test_screen_navigation.py
  - tldw_chatbook/UI/Screens/research_workspace_screen.py
  - tldw_chatbook/UI/Library_Modules/library_rag_search_controller.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Whole-file runs of Tests/UI/test_screen_navigation.py at -n 6 lose one test in roughly 6-13% of runs on dev (5 of 80 runs on 2026-11-26, on a clean dev worktree and on dev checked out elsewhere), always one of test_research_workspace_runs_round_trip_restores_independent_context, test_search_route_round_trips_to_the_library_rag_row (teardown WorkerFailed: NoMatches), test_mcp_deep_link_with_explicit_context_lands_on_tools_hub and test_tools_settings_deep_link_with_profile_payload_lands (`assert pane.workbench is not None`). Each passes alone. Two are product races: ResearchWorkspaceScreen._refresh_source_workbench calls region.sync_receipts after `await asyncio.to_thread(list_recent)` with no mounted check, and LibraryRagSearchController._refresh_library_rag_query_status_widgets queries #library-rag-run-query after checking only the panel; Textual prunes a screen's children before its Unmount cancels the screen's workers, so a read that returns in that window raises NoMatches (in the shipped app, a quit- or navigate-away-time crash path). The deep-link pair is a test race: the hub's panel appears before its workbench is built. All exist on dev today (the Research race forced 3 of 3 on dev; re-read on dev a0005ed972, 2026-12-03: the two product paths still lack the check and both deep-link tests still assert the workbench right after the panel appears); B3 does not touch these paths and does not fix them. TASK-41905 tracks a different teardown failure of the MCP deep-link node (the workbench's canvas-delete disarm). Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Research sources refresh whose receipts read returns after the screen began unmounting ends quietly; a test that forces the read to land after the receipts list left the DOM passes, and fails with today's code
- [x] #2 The Library RAG query-status refresh does the same when the Run button or the query controls are gone mid-prune, with a forcing test of the same shape
- [x] #3 The MCP and tools_settings deep-link tests wait for the hub's workbench with a bounded poll before asserting on it
- [x] #4 Whole-file test_screen_navigation.py at -n 6 loses no test in 30 consecutive runs
- [x] #5 The two Workflows teardown races the AC#4 loop exposed end quietly: WorkflowConsoleContext.apply_context after #workflows-run-status left mid-prune, and workflows_screen._layout_panes while #workflow-panes is absent during the authoring recompose; each has a forcing test that fails with today's code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Verify the triage on dev: #3849's resume guards, the non-resume lookups still open, and the Research writes after each await.
2. AC#1: a forcing test that holds the receipts read, pops the screen and holds the receipts list's exit after it leaves the DOM, red on dev; guard every region write after an await (attached, not `_pruning`, request current); mutate each guard.
3. AC#2: forcing tests that hold a non-resume panel refresh while a mode change's recompose prunes Run or the query controls, red on dev; `query()` lookups with `is_attached`/`_pruning` returns (#3849's idiom) that report whether the controls are live, with callers stopping when not; mutate; raise the size row.
4. AC#3: bounded polls in both deep-link tests; force with a temporary compose delay.
5. Census rows, with the floor taken from the checker.
6. Measure dev's loss rate (10 runs), then AC#4's 30 runs.
7. AC#5 (added by the controller after AC#4's first loop exposed two Workflows races): forcing tests for both races, red on dev.
8. Gates.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two product races are fixed (Research sources refresh, Library RAG query-status refresh), the two deep-link tests wait for the workbench, the two Workflows guards from TASK-46101 are pinned with forcing tests, and TASK-41905 (the MCP canvas-delete disarm) is absorbed with its own task file. All forcing tests live in Tests/UI/test_screen_navigation.py. Evidence: `.worktrees/.b3-fu/d1/`.

**Mechanism.** Textual removes a subtree leaf first and marks every node `_pruning` at once; a screen's workers are cancelled only in its own Unmount, after its children are gone. A worker that resumes in that window finds its parent attached and its children removed, and a `query_one` raises NoMatches, a WorkerFailed that ends the app.

**AC#1 (Research).** The race exists on dev and this change fixes it: `_refresh_source_workbench` wrote `sync_receipts` after the receipts read with no attached check. A local `current()` check (region attached, not `_pruning`, request current) now guards all four writes after an await (`sync_receipts`, `sync_workspace`, both `clear_source_projection` branches). Test `test_sources_refresh_landing_after_the_screen_began_unmounting_ends_quietly[receipts-read|owner-read|owner-failure|owner-denied]`: red on dev 2fc70869d4, 4 failed (NoMatches `#research-source-receipts`, `#research-source-recovery`, `#research-source-list` x2); green 4; mutations M1-M4 each red on its case. It mounts the screen on a bare host app here rather than in test_research_sources_screen.py, whose other tests fail plain on dev at the profile read (the missing `bootstrap_profile` marker; exists on dev, not fixed here, TASK-46109).

**AC#2 (Library).** The race exists on dev and this change fixes it: the non-resume query-status refresh used `query_one` for the controls and Run, and its caller went on to the removed `#library-rag-source-scope`. `_refresh_library_rag_query_status_widgets` now looks both up with `query()`, returns False when either is missing, detached or `_pruning` (so it also reports a prune that starts during its own callout removals), and every panel refresh stops on False, not only the resume one. Tests `test_rag_query_status_refresh_ends_quietly_when_its_controls_left_mid_prune[run-button|query-controls]` and `test_rag_query_status_refresh_stops_when_a_prune_starts_during_its_removals`: red on dev, green here; M5-M8 red as expected (M6 had to drop both checks, since Run leaves only with its controls). #3849's resume-test wrapper passes the new return value through.

**AC#3.** A test race only; it exists on dev and this change fixes it, with the product unchanged. Both deep-link tests poll up to 30 s (wall clock) for `pane.workbench is not None` and assert with a message. Forced with a temporary 2 s sleep in `ToolsHubPanel._compose` (not committed): both pass; with the polls removed (M9) both fail `assert None is not None`.

**AC#5.** AC#5's guards landed with TASK-46101 (the d0 repair, in the same stack); this PR pins them with forcing tests. Both races exist on dev; TASK-46101 fixes them, and this PR adds no Workflows product code. `WorkflowConsoleContext.apply_context`, called from the Home active-work read's thread worker, checked only `is_mounted`, so a read returning after the screen began pruning raised NoMatches `#workflows-run-status`; `_layout_panes` ran while authoring init's recompose had set the controller but not yet mounted `#workflow-panes`. Tests `test_workflows_console_context_read_landing_mid_prune_ends_quietly` and `test_workflows_layout_before_the_authoring_panes_mount_is_quiet`: red on dev 2fc70869d4 (WorkerFailed NoMatches `#workflows-run-status` at `console_context.py`:93; NoMatches `#workflow-panes`), green on TASK-46101's guards; reverting each of those guards (M10d, M11d) turns its test red.

**TASK-41905, absorbed.** After AC#5, AC#4's loop lost 3 of 30 runs, all to the canvas-delete disarm at teardown, which AC#3's polls expose more often because both deep-link nodes now reach teardown. It exists on dev and this PR fixes it; TASK-41905's task file has the detail.

**AC#4.** Dev's loss rate first: dev 2fc70869d4 lost 0 of 30 runs (load 14-98), so the description's 6-13% did not reproduce under that day's load. On this branch: 30 consecutive whole-file runs at `-n 6`, 171 passed each, load 14-50 (pre-rebase head dd0e80a82b; an earlier sequence lost runs 28-30 to macOS EPERM on venv and basetemp files, and was restarted rather than spliced). After the review cleanup and stacking onto TASK-46101: 10 of 10, load 7-12 (5099335dd3).

**Gates.** Ratchet rows raised to measured values with the dated owner-decision comment: `library_rag_search_controller.py` 2061 -> 2070, `mcp_workbench.py` 7012 -> 7020 (TASK-41905). UI PR gate census: eight entries (three AC#1/AC#2 tests, two AC#5 tests, TASK-41905's forcing test and both deep-link nodes), floor 3192 -> 3200, the checker's count, re-counted 2026-12-11 after rebasing onto B3 101509dc77.

**Seen, not fixed here (exist on dev).** `test_mcp_server_action_ownership.py::test_server_toolbar_and_confirmation_are_fully_visible` fails 4 of 4 with a child TimeoutError on dev too (TASK-46114).
<!-- SECTION:NOTES:END -->
