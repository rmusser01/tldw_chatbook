---
id: TASK-45982
title: Watchlists Read search shows the unfiltered page as search results until the reload lands
status: To Do
assignee: []
created_date: '2026-12-12 07:13'
labels:
  - bug
  - watchlists
  - ui
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`WatchlistsCollectionsScreen._supersede_items_query_intent` parks the old rows and calls `_push_items_pager_state()`, but leaves `_items_search_results_authoritative` as it was. When a search term is typed, the pane is re-seeded with the previous page's authority, so the unfiltered page, including rows the term excludes, is presented as the search result until the debounced reload commits. Found under TASK-45973: a Linux probe read `auth=True` with the unfiltered rows 0.06 s after typing. `Tests/UI/test_watchlists_content_pane.py::test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read` holds the reload back and is red on this until it is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Between typing a search term and the reload's commit, the Read pane never presents the previous unfiltered rows as search results
- [ ] #2 A test that reads the pane before the reload commits fails without the fix
<!-- AC:END -->
