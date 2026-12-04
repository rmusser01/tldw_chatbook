---
id: TASK-44962
title: 'test_screen_navigation teardown races: Research and Library RAG workers query pruned children, MCP deep-link tests assert the workbench before it exists'
status: To Do
assignee: []
created_date: '2026-12-03 16:26'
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
- [ ] #1 A Research sources refresh whose receipts read returns after the screen began unmounting ends quietly; a test that forces the read to land after the receipts list left the DOM passes, and fails with today's code
- [ ] #2 The Library RAG query-status refresh does the same when the Run button or the query controls are gone mid-prune, with a forcing test of the same shape
- [ ] #3 The MCP and tools_settings deep-link tests wait for the hub's workbench with a bounded poll before asserting on it
- [ ] #4 Whole-file test_screen_navigation.py at -n 6 loses no test in 30 consecutive runs
<!-- AC:END -->
