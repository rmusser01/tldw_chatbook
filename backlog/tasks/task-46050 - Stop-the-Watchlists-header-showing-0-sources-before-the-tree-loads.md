---
id: TASK-46050
title: Stop the Watchlists header showing 0 sources before the tree loads
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 03:45'
updated_date: '2026-12-12 17:36'
labels:
  - watchlists
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On the All scope the centre header's summary counts `scoped_source_rows()`, which reads the tree's cached `_tree_all_source_rows`. The header is built when the Watchlists snapshot lands, and when that happens before the tree load, the summary reads "All sources (0 sources)" until the tree lands and a later refresh corrects it. A user opening Watchlists can see a false zero for a moment. Found by the local review of the TASK-45545 branch, where `test_the_all_scope_summary_is_a_single_line_in_the_header` read the false count under load.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The All-scope header summary never shows a source count the tree has not loaded yet
- [x] #2 A test reproduces the snapshot-before-tree order and fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the order with a tree load held back while the snapshot lands.
2. Leave the count out of the summary until a tree load has read the source rows.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_staging_summary_line` omits the count while the scope's rows come from a tree that has not loaded (`_tree_branches_read`: a tree load records which of the all-sources and unassigned rows it could read). The header then reads "Local Watchlists snapshot: All sources" until the tree lands. No count, rather than "loading": the same line stays true when the first tree load fails. Watchlist scopes query their rows directly and are unchanged.

The review found the same false zero one step further on: "Stage in Console" was already enabled, and would have sent `Sources: 0`. Stage now waits for the same condition (`_scope_rows_known`), which also says no on server-backed Read. The button is updated in the one step that updates the header (`_show_centre_status`), so a snapshot, a tree load, a scope move, a section switch and server Read all reach it, and the handler checks again before it sends. `test_stage_follows_the_scope_when_only_some_rows_are_known` and the server-Read test cover it.

`test_the_all_scope_summary_names_no_count_until_the_tree_has_loaded` holds the tree load until the snapshot's header is up. On dev it reads "(0 sources)". `test_a_failed_first_tree_load_still_names_no_count` covers a first load that fails.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The All-scope header no longer claims "0 sources" before the tree has loaded; it shows the count once there is one, and Stage waits for it too.
<!-- SECTION:FINAL_SUMMARY:END -->
