---
id: TASK-46050
title: Stop the Watchlists header showing 0 sources before the tree loads
status: To Do
assignee: []
created_date: '2026-12-12 03:45'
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
- [ ] #1 The All-scope header summary never shows a source count the tree has not loaded yet
- [ ] #2 A test reproduces the snapshot-before-tree order and fails without the fix
<!-- AC:END -->
