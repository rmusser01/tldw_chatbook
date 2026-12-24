---
id: TASK-48590
title: Destination shell scope tests check before the move commits
status: Done
created_date: 2026-12-24 18:45
assignee:
- '@claude'
labels:
- test
- watchlists
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests in `Tests/UI/test_watchlists_destination_shell.py` that move the Watchlists scope on the Read tab fail on a busy machine. `test_tree_selection_sets_the_screen_scope` and `test_scope_survives_a_region_toggle` also fail when the opening tree load lands late, the race found in TASK-48473 (PR #4377). The screen is right; the tests check too early.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two named tests fail with the late tree load forced before the change, and pass under the same forcing after it.
- [x] #2 The file's other tests that move the scope on the Read tab wait for the move, and its tests that read the opening tree load wait for that.
- [x] #3 Each test still checks what it checked before.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List the tests in the file that move the scope on the Read tab.
2. Run them on dev with the tree load slowed, with the items load slowed, and with neither, to separate the causes.
3. Fix the tests and repeat.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only change. There were two causes:

- **The move had not committed.** On Read a scope move commits when its items load lands, and the tests gave it one `pilot.pause()`. All six tests that move the scope on Read now wait for `screen.tree_scope` with `Tests/Watchlists/waits.py::until`.
- **The scope named a watchlist that does not exist.** The two named tests moved to watchlist 7 in an empty database, so an opening tree load landing after the move dropped it, or reset the scope to All if it had committed. They now create a watchlist before the screen opens and move to that one. They compare the whole scope, so kind and id are still checked.

Six tests also read what the opening tree load brings, after a fixed pause. They now wait for it:

- `test_scoped_rows_follow_the_tree_scope`: the All rows.
- `test_tree_expansion_survives_a_section_switch`, `test_tree_expansion_survives_a_tree_data_reload` and `test_tree_tag_filter_survives_a_section_switch`: the rail button they press.
- `test_a_background_tree_reload_repaints_the_artifacts_scope_note` and `test_a_running_run_poll_cannot_resurrect_a_cleared_tree_scope`: the watchlist's name, which reads "Watchlist 1" until then.

The last four were found, or found to be only half fixed, in code review.

Tests that first switch to Runs, Sources or Notifications were otherwise left alone: off Read a move commits at once.

`test_tree_expansion_survives_a_tree_data_reload` also checked the rail 0.2 s after its reload, which could be before the rebuild or in the middle of it. It now waits for the new rail.

Runs (2026-12-24, dev 6d349024f3, macOS at load 110-190, loads delayed from a pytest plugin kept outside the repo):

- Opening tree read released only after the move, two named tests: both failed before the change (scope `all`), both pass after it.
- The six tests that move the scope on Read, nothing delayed: before, 5 of 6 failed, 3 on their own checks and 2 because Textual timed out while the app was starting; after, 6 of 6 passed.
- The same six with a load delayed: no failure on a test's own check after the change; 3 start-up timeouts in 12 runs.
- Opening tree read held 12 s, the four tests found in review: 4 of 4 failed before the change. After it, 4 of 4 pass with a 5 s hold. In one 12 s run the artifacts test's wait for the tree load ran out of its 20 s; it passed twice when repeated the same way, and the cause is not known.

Changed: `Tests/UI/test_watchlists_destination_shell.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
