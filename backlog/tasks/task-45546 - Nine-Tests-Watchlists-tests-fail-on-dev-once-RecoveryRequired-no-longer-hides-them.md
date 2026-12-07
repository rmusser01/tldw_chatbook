---
id: TASK-45546
title: Nine Tests/Watchlists tests fail on dev once RecoveryRequired no longer hides
  them
status: To Do
created_date: 2026-12-07 22:24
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
- [ ] #1 Each of the nine is attributed from evidence to a product regression, a stale test, or a test race
- [ ] #2 Product regressions are fixed at their root with a negative control, and stale tests are updated to the current behaviour with the change that moved it named
- [ ] #3 All nine pass in repeated whole-directory runs
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
