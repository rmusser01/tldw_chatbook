---
id: TASK-47544
title: Automatic turn compaction hold tests fail under machine load
status: To Do
assignee: []
created_date: '2026-12-17 21:49'
labels:
  - testing
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Chat/test_console_automatic_turn_compaction_hold.py` fails under heavy machine load. It waits through `_settle`, a fixed 8-second poll. At a load average of about 100 (2026-12-17, the PR #4218 review):
- three full runs on the branch each failed a different 3 to 5 tests;
- dev 8d2946c638 alone, run serially, failed 3 of 12.

The TASK-46522 wake test (`test_a_wake_stopped_in_the_stream_says_send_again_and_the_next_send_is_held`) uses the same helper and failed in 1 of 2 runs.

The failures are timing, not behaviour: the same tests pass at normal load. A test that fails under load gets read as a product red, as happened in that review, or teaches people to rerun until green.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The file's tests wait on the events they assert, not on a fixed wall-clock budget, or on a budget that no longer fails at a load average of 100.
- [ ] #2 The whole file passes in 10 of 10 serial runs and 5 of 5 runs at `-n 4` on a machine at a load average of at least 60, with the logs recorded.
<!-- AC:END -->
