---
id: TASK-43040
title: A slow Library source snapshot removes the Notes list in use
status: To Do
assignee: []
created_date: '2026-11-28 23:42'
updated_date: '2026-11-28 23:42'
labels:
  - notes
  - library
  - flaky
  - tests
dependencies: []
priority: low
references:
  - tldw_chatbook/UI/Screens/library_screen.py
  - Tests/UI/test_library_notes_folder_picker_lists_every_folder.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing an intermittent folder-picker test (TASK-42940). The Library gives its source snapshot 5 seconds. When it overruns, the Notes list is replaced by "Library sources did not answer" with a Retry button, even for a reader already working in that list. The folder-picker tests fail on it under load on Windows: the wait added by TASK-42940 covers the snapshot, so it times out when the overrun starts as a picker closes (reproduced by holding one snapshot read for 6 seconds), and the earlier version of the file failed at its final tree check in a run with 6 workers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A source snapshot that overruns its deadline does not remove a Notes list the reader is already using
- [ ] #2 The folder-picker tests pass when one source snapshot read takes longer than the deadline
<!-- AC:END -->
