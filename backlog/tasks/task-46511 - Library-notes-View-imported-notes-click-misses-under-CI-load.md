---
id: TASK-46511
title: Library notes View imported notes click misses under CI load
status: To Do
assignee: []
created_date: '2026-12-13 01:55'
labels:
  - flaky-test
  - library
  - ci
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_library_notes_view_imported_reveals_destination.py::test_a_real_folder_import_then_view_reveals_its_first_imported_note` failed twice in a row in UI Fast Lane shard 17 on PR #4167, which changes only Watchlists code. Run 49018487769: attempt 1 (job 150776329984, 36 min shard) and attempt 2 (job 150791299820, 29 min) both failed with `AssertionError: the click on #note-import-view-notes hit nothing`. Attempt 3 passed. Another session could not reproduce it on Linux, on dev or on the PR head, with the machine idle or loaded.

The test's `_click_settled` helper waits for the button to sit in the same cells on two polls running, then calls `pilot.click`. Under CI load something still moves or covers the button between that check and the click, and the click lands elsewhere. A red here blocks unrelated PRs in the merge queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of the missed click is identified from evidence (what is under the click point when it misses), not assumed
- [ ] #2 The test no longer fails this way under CI-like load, and still fails when View imported notes does not reveal the first imported note
<!-- AC:END -->
