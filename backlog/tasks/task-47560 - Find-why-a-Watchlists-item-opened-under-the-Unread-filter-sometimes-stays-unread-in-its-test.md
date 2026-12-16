---
id: TASK-47560
title: Find why a Watchlists item opened under the Unread filter sometimes stays unread in its test
status: To Do
assignee: []
created_date: '2026-12-16 20:17'
labels:
  - watchlists
  - flaky-test
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_watchlists_items_status_filter.py::test_the_open_item_survives_a_reload_under_a_narrow_filter` opens an item under the Unread filter and first checks that opening it marked it read (`db.get_item_status(...) == "reviewed"`). That precondition fails intermittently with `'new' == 'reviewed'`. It waits with `for _ in range(60): await pilot.pause(0.05)`, a count of pauses rather than a time limit (see TASK-46080).

Seen during TASK-46630 on macOS, through the scratch-profile runner, against dev `fd49272928` (2026-12-16):
- run alone, six times each with dev's Sources pane and the TASK-46630 one swapped in between runs, it failed 4 of 6 on dev and 5 of 6 on the branch; the branch changes only the Sources pane, which the test never opens;
- in parallel runs of all Watchlists UI files it passed once on dev and failed twice on the branch.

It is not known yet whether the read mark is only slow to land or is lost.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is known: the read mark lands late, or opening the item sometimes does not mark it read
- [ ] #2 If opening the item can fail to mark it read, it always does, proven by a test that fails before the fix
- [ ] #3 The test waits for the read mark with a time-bounded wait, and passes 20 runs in a row under load
<!-- AC:END -->
