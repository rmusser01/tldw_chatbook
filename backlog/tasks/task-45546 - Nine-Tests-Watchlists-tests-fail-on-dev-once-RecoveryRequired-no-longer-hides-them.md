---
id: TASK-45546
title: Nine Tests/Watchlists tests fail on dev once RecoveryRequired no longer hides
  them
status: Done
assignee: []
created_date: 2026-12-07 22:24
updated_date: '2026-12-11 22:20'
labels:
- tests
- follow-up
- watchlists
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With Tests/Watchlists on a profile marker (TASK-45544), nine tests fail in every whole-directory run at -n 6, also after TASK-45545's mount-load and superseded-worker fixes. RecoveryRequired had masked most of them; runs_pane and pane_filter_in_place are untouched files and fail regardless. They are:
- startup_reconcile: test_the_boundary_protects_every_table_the_sweep_touches and test_a_row_created_after_the_boundary_is_never_swept (UNIQUE constraint failed: local_watchlist_runs.source_id)
- startup_reconcile_scheduler_race: test_the_sweep_still_fails_a_run_the_previous_process_stranded (timeout)
- collections_screen: test_every_watchlist_bundle_service_method_has_a_production_caller (export_opml, get_watchlist_by_name_ci and update_sources have no production caller) and test_deleting_a_watchlist_says_what_happens_to_its_sources_first (markup literal)
- runs_pane: test_runs_pane_paints_busy_rerun_and_check_now_in_place and test_runs_pane_busy_state_for_another_target_does_not_disable_selection (runs-rerun-button disabled)
- pane_filter_in_place: test_sources_pane_filters_render_the_same_rows ('[ ] AI News RSS')
- scoped_rebuilds: test_management_scope_invalidates_reader_return_to_read_failure_is_honest
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the nine is attributed from evidence to a product regression, a stale test, or a test race
- [x] #2 Product regressions are fixed at their root with a negative control, and stale tests are updated to the current behaviour with the change that moved it named
- [x] #3 All nine pass in repeated whole-directory runs
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Commit e56fe42d9a (PR #4039) attributed and fixed six of the nine. All are stale
tests against intended product changes, except the guard and scoped_rebuilds, whose
fixes were in the product:
- startup_reconcile x2 and the scheduler race now use distinct sources for
  post-boundary rows, as the unique active-run index from b40e4c60e0 requires.
- The bundle-service guard: `get_watchlist_by_name_ci` was dead since 1bba027f55
  replaced its last caller with `create_with_sources(if_exists="return_existing")`,
  which also matches by casefold. The method was removed. The guard counts bound
  methods passed as call arguments (`export_opml`), but not bare attribute reads.
- The delete-watchlist prompt reads the painted text, as 88ae92a234 renders it
  literally.
- scoped_rebuilds expects the Read pane to stay visible with its retry banner. That
  behaviour came in through the conflict resolution of the a62d92f590 merge. The
  pane's empty state is now hidden beside the banner.

Still failing in every run: runs_pane x2 and pane_filter_in_place.

The last three are stale tests too, re-pinned in commit "re-pin the last three
TASK-45546 reds to the shipped panes":
- runs_pane x2: 5ef7f5ccd5 offers Re-run only for a failed run whose failure
  is retryable (`project_watchlist_failure(...)["retry_capable"]`). Both
  busy-state tests now start from a failed run with
  `failure_category: connection_failure`, not a plain completed one.
- pane_filter_in_place: 3c1b55f3ca prefixes each Sources name cell with its
  selection marker, so the expected rows read `"[ ] AI News RSS"`.

Whole-directory runs of Tests/Watchlists at -n 6 under load (15-46), four
times after these fixes: none of the nine failed, apart from one
`test_the_sweep_still_fails_a_run_the_previous_process_stranded` timeout. Its
cause is new and outside Watchlists: a connection open raised
`HelperUnavailableError` (private SQLite helper closed without a reply), so
the check never reached its fetch. A 64-run probe reproduced it 6 times, all
from that error, and passed the rest. It is filed as TASK-45990. The
unique-index failure this task fixed did not recur.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
