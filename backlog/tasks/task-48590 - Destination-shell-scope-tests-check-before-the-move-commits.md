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

In CI, 92 of the file's 100 tests stopped at start-up, which hid seven more that fail for other reasons. The PR cannot merge while any of them fail, so they are fixed here too.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two named tests fail with the late tree load forced before the change, and pass under the same forcing after it.
- [x] #2 The file's other tests that move the scope on the Read tab wait for the move, and its tests that read the opening tree load wait for that.
- [x] #3 Each test still checks what it checked before, except where the app has changed on purpose since the test was written.
- [x] #4 The whole file passes in CI, as the PR's required check, so it cannot merge otherwise.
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

**Start-up.** The file lacked the module-level `bootstrap_profile` marker that the other `Tests/UI` files use, so 92 tests stopped with `RecoveryRequired("raw_source_selection_changed")`. With the marker, 7 of 100 failed in CI:

- `test_rerun_busy_state_survives_a_mounted_runs_pane_rebuild` and `test_moving_the_tree_disarms_run_actions_selected_before_the_move` used completed and running runs, but Re-run is offered only for a failed run that can be retried (5ef7f5ccd5). They now use one. No run arms both Cancel and Re-run any more, so the second test runs once for each.
- `test_external_local_check_now_paints_the_selected_run_as_checking` also needed such a run, and replaced `check_now`, which a local check no longer calls (7f1dca961e). It now replaces the operation coordinator's `accept_checks`.
- `test_rerun_reports_a_returned_failed_status` expected the stored error text, which is deliberately not shown since 5ef7f5ccd5.
- `test_subscriptions_alias_preserves_watchlists_navigation_context` had a fake `switch_screen` that left the stack alone; navigation now records the tab only when the target is on top (939dee8dc2).
- `test_bracket_toggle_preserves_loaded_sources_items_and_rules_tables` replaced `list_items`; the Read tab loads through `list_reader_items_page` (0bde972ca8).
- `test_console_briefing_inspect_navigates_shell_to_exact_loaded_row` read the table while the pane was being rebuilt.

Six more failed only locally, on a loaded machine, by checking after a fixed pause: the three create-form tests, `test_bracket_toggle_preserves_inspector_selection`, `test_a_background_snapshot_lands_in_place_without_rebuilding_the_pane` and `test_a_background_tree_reload_updates_the_first_run_copy_in_place`. They now wait. So do the other tests that open the create form or call `_wait_for_table_rows`.

Code review found that the three Runs tests above could also be undone by the Runs tab's own load, which replaces the pane's rows. They now wait for it.

Runs (2026-12-24, dev 6d349024f3, macOS at load 110-190, loads delayed from a pytest plugin kept outside the repo):

- Opening tree read released only after the move, two named tests: both failed before the change (scope `all`), both pass after it.
- The six tests that move the scope on Read, nothing delayed: before, 5 of 6 failed, 3 on their own checks and 2 because Textual timed out while the app was starting; after, 6 of 6 passed.
- The same six with a load delayed: no failure on a test's own check after the change; 3 start-up timeouts in 12 runs.
- Opening tree read held 12 s, the four tests found in review: 4 of 4 failed before the change. After it, 4 of 4 pass with a 5 s hold. In one 12 s run the artifacts test's wait for the tree load ran out of its 20 s; it passed twice when repeated the same way, and the cause is not known.
- The tests that failed in CI, on dev e8c95f5b4e at load 120-140, with Textual's 30 s start-up limit raised to 150 s from the same plugin: all pass. At the normal limit the Mac was too loaded to start the app, so the whole-file result comes from CI.

Changed: `Tests/UI/test_watchlists_destination_shell.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
