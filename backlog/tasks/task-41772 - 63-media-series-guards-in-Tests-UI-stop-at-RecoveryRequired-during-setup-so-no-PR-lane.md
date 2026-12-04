---
id: TASK-41772
title: "63 media-series guards in Tests/UI stop at RecoveryRequired during setup, so no PR lane can run them"
status: Done
assignee: ['@claude']
created_date: 2026-11-18 16:14
updated_date: '2026-11-29 06:20'
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
priority: medium
references:
- Tests/UI/test_library_ingest_analyze_skipped.py
- Tests/UI/test_library_media_trash.py
- Tests/UI/test_library_media_return_settlement.py
- Tests/UI/test_library_media_reader_match_nav_t22209.py
- Tests/UI/test_library_media_reader_no_change_sync_t22208.py
- Tests/UI/test_library_media_reader_scroller_resolution.py
- Tests/UI/test_library_media_side_by_side.py
- Tests/UI/test_library_media_bulk_delete_real_db.py
- Tests/UI/test_library_entry_compose_once.py
- Tests/UI/test_library_media_viewer_speaker_rename.py
- Tests/UI/test_library_reader_press_scope_t22228.py
- Tests/UI/test_library_canvas_sync_defects.py
- Tests/UI/test_library_crit8_polish_media.py
- scripts/ui_pr_gate_census.txt
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Phase 4 media lane PR (branch `arch/p4-lanes-media`, round 0 on dev 47a05413cb and fix round 1 on dev 908e9840aa, 2026-11-18) puts on the UI PR gate every test that the TASK-36952.3 slices retargeted or added and that passed every run. The runs used a CI-like venv and the lane's serial flags. 63 of those retargets could not join: each fails in `_build_test_app()` -> `load_settings()` with `RecoveryRequired: raw_source_selection_changed`, in every discovery run. Round 0 found 40 of them in its six files (it first said 43, counting three scroller tests no slice touched); fix round 1 found 23 more among the 32 retargets in 11 further files.

They build the app under the per-test profile without the `bootstrap_profile` or `@private_profile_test` marker that every app-building census file carries. The lane PR therefore treats them as red in CI too. `lessons-testing-evidence.md` (TASK-34982) records a gated UI test failing in UI Fast Lane this way. No CI run has confirmed it for these tests: no lane runs them, and nightly last ran on 2026-09-27. Locally, the series could check them only through a temporary private-profile marker probe.

The 63, by file (slice that retargeted them in brackets):
- **`test_library_ingest_analyze_skipped.py` (3.5), 13:**
  - `test_a_structural_change_during_a_no_fallback_repaint_still_repaints`
  - `test_analyze_outcome_reports_a_raised_exceptions_own_message`
  - `test_analyze_skipped_action_absent_without_a_ready_provider`
  - `test_analyze_skipped_action_appears_with_skipped_items_and_ready_provider`
  - `test_analyze_skipped_run_paints_per_item_outcomes_on_their_own_rows`
  - `test_auto_skipped_ids_are_resolved_not_left_actionable_forever`
  - `test_clear_finished_prunes_the_stale_outcome_for_a_reused_media_id`
  - `test_import_run_that_dies_with_the_screen_names_the_import_run`
  - `test_press_over_a_mixed_set_auto_skips_already_analysed_and_notifies`
  - `test_press_over_an_entirely_already_analysed_set_notifies_and_runs_nothing`
  - `test_pressing_analyze_skipped_does_not_toggle_media_select_mode`
  - `test_pressing_analyze_skipped_runs_the_worker_over_exactly_those_ids`
  - `test_second_analyze_skipped_press_while_running_gets_the_existing_notice`
- **`test_library_media_trash.py` (3.3, 3.4), 10:**
  - `test_media_trash_back_generation_fences_late_reactivated_completion`
  - `test_media_trash_compact_status_folds_after_two_readable_rows`
  - `test_media_trash_disabled_browse_controls_name_mutation_interlock`
  - `test_media_trash_entry_requests_one_independent_initial_page`
  - `test_media_trash_focus_recovers_after_suppressed_canvas_sync`
  - `test_media_trash_footer_advertises_the_restore_and_delete_keys`
  - `test_media_trash_geometry_four_sizes_paints_all_fixed_controls`
  - `test_media_trash_render_retry_matches_recoverable_browse_authority`
  - `test_media_trash_unmount_fences_inflight_restore_completion`
  - `test_trash_status_fold_recaps_the_list_so_actions_stay_inside`
- **`test_library_media_return_settlement.py` (3.1, 3.3, 3.7), 10:**
  - `test_authoritative_content_revision_clamps_once_and_labels_outcome`
  - `test_deadline_uses_one_current_geometry_fallback_and_never_requeues`
  - `test_existing_request_rejects_live_signature_drift`
  - `test_first_frame_media_stage_projects_adaptive_compact_without_legacy_class`
  - `test_live_user_row_focus_fences_earlier_queued_geometry`
  - `test_old_media_deadline_cannot_cancel_new_prompts_list_focus_arm`
  - `test_real_compact_transition_floors_prechange_owner_geometry`
  - `test_same_size_recompose_projects_media_stage_without_reconciliation`
  - `test_trash_return_capture_is_frozen_control_receipt_from_normal_media`
  - `test_viewer_return_capture_is_frozen_receipt_from_normal_media`
- **`test_library_media_side_by_side.py` (3.3, 3.7), 9:**
  - `test_compact_media_pager_receipt_and_empty_states_remain_contained`
  - `test_compact_media_stale_and_retry_actions_remain_truthful`
  - `test_compact_media_viewer_back_follows_single_page_clamp`
  - `test_compact_media_viewer_back_survives_targeted_reorder`
  - `test_full_success_bulk_delete_focuses_undo_and_enter_restores`
  - `test_media_reader_back_keeps_a_retained_row_after_origin_removed`
  - `test_media_resize_focus_restore_yields_to_newer_user_focus`
  - `test_media_trash_compact_pane_priority_survives_page_and_filter_refresh`
  - `test_receipt_dismiss_clears_the_failed_undo_copy_too`
- **`test_library_media_bulk_delete_real_db.py` (3.2, 3.3), 6:**
  - `test_bulk_delete_write_is_visible_to_a_fresh_reader_and_receipt_matches`
  - `test_contended_write_never_paints_a_success_receipt`
  - `test_long_lived_reader_connection_can_miss_the_write_the_receipt_reports`
  - `test_rail_media_count_returns_to_the_restored_total_after_undo`
  - `test_retry_paints_a_new_reason_every_time_the_refresh_fails`
  - `test_rows_still_open_while_the_page_sits_behind_the_stale_gate`
- **`test_library_media_reader_scroller_resolution.py` (3.6), 3:**
  - `test_capture_progress_resolves_the_real_scroller_and_snapshots_its_offset`
  - `test_mode_change_restore_lands_synchronously_on_the_laid_out_body`
  - `test_restore_progress_resolves_the_real_scroller_and_applies_the_saved_offset`
- **`test_library_media_reader_match_nav_t22209.py` (3.6), 2:**
  - `test_match_navigation_takes_no_document_pass_per_click`
  - `test_multi_megabyte_document_match_navigation_timings`
- **`test_library_media_reader_no_change_sync_t22208.py` (3.6), 2:**
  - `test_image_item_traversal_wall_time_probe`
  - `test_no_change_traversal_builds_no_preview_and_copies_no_content`
- **`test_library_entry_compose_once.py` (3.6), 2** (19 cases with the parameters):
  - `test_automatic_entry_worker_composes_screen_once_and_routes_in_place`
  - `test_stale_media_detail_cannot_project_after_route_switch`
- **`test_library_media_viewer_speaker_rename.py` (3.6), 2:**
  - `test_a_later_viewer_sync_keeps_the_new_name`
  - `test_a_rename_for_another_item_leaves_the_loaded_detail_alone`
- **`test_library_reader_press_scope_t22228.py` (3.7), 2:**
  - `test_resize_off_the_media_route_does_not_resolve_the_media_layout`
  - `test_resize_on_the_media_route_still_carries_the_focus_intent`
- **`test_library_canvas_sync_defects.py` (3.1), 1:** `test_media_type_filter_keeps_selected_id_in_step_with_the_canvas`
- **`test_library_crit8_polish_media.py` (3.7), 1:** `test_bulk_delete_confirm_copy_wraps_in_the_real_items_pane_floor`

Round 0's files also hold test functions that stop the same way but that no slice touched: 24 in Trash, 25 in return-settlement, 5 in t22209, 1 in t22208 and 3 in scroller_resolution.

`test_trash_status_fold_recaps_the_list_so_actions_stay_inside` is also listed in TASK-34000.100 (only in open PR #3423), which records it failing on its own assertion ("Long status never folded.") once it runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the 63 tests gets the profile setup it needs (a marker or a fixture) and no longer stops at RecoveryRequired during setup
- [x] #2 Each of them that then passes 3 of 3 in a serial run with the UI lane's flags is in scripts/ui_pr_gate_census.txt, with the census floor raised to match and the shard budget checked
- [x] #3 Any of the 63 that still fails after the setup fix has its failure recorded, with its own task or fix named
<!-- AC:END -->

## Implementation Plan

1. Give each of the 63 tests `@pytest.mark.bootstrap_profile`, the marker the three files already use on other nodes (per node, so the files' gated sandbox tests keep their profile).
2. Run the 63 (84 cases) at `-n 4`; sort what still fails into test drift (fix in the test) and product faults (record, report).
3. Run the passing ones 3 times serially with the UI lane's flags, and add them to the census tail with the floor and the shard budget checked.

## Implementation Notes

**All 63 tests (84 cases) run, pass and are on the UI PR gate.** No product code changed, and none of the failures was a product fault.

**Setup (AC#1).** Each of the 63 carries `@pytest.mark.bootstrap_profile`, put on the test and not on the module, so the files' other gated tests (20 in Trash alone) keep the per-test sandbox. Before: 84 of 84 cases failed with `RecoveryRequired: raw_source_selection_changed` (triage run T2-8, dev 2df861ec7d). With the marker alone: 79 passed, 5 failed (`-n 4`, load 10-20), and none of the 5 was that error.

**The five that failed, all test drift (AC#3):**

| test | cause | fix |
|---|---|---|
| `test_automatic_entry_worker_...[skills-size0]` | stale 60x20 expectation | TASK-41774 |
| `test_no_change_traversal_builds_no_preview_and_copies_no_content`, `test_image_item_traversal_wall_time_probe` | they released every detail fetch at once after the key presses, but the last row's fetch starts after the selection debounce, so nothing ever released it | wait for that fetch first (`_wait_for_detail_call`), as the t22207 sibling does |
| `test_trash_status_fold_recaps_the_list_so_actions_stay_inside` | with no item open the Items pane takes the Reader's columns (task-32217), so at 235 the status is 132 wide and the 135-character copy (142 painted, with "· Retry") fits two rows: nothing to fold | the copy is three times as long. TASK-34000.100 (open #3423) lists the same test |
| `test_contended_write_never_paints_a_success_receipt` | it held `transaction(immediate=True)` on the event loop's thread; storage admission is kept per thread and task, so the app's own config reads raised `RecoveryRequired('operation_provenance_invalid')` | the second instance holds the slot on its own thread (`_writer_slot_held`) |

**Waits that held before the press was handled.** Serial run 3 of the 63 failed `test_rail_media_count_returns_to_the_restored_total_after_undo` (`assert 1 == 0`, load 9-12): it waited for "no bulk delete in flight", which is also true before the Undo press is handled. `test_retry_paints_a_new_reason_every_time_the_refresh_fails` had the same shape ("not loading"). Both now wait for something only the handled press produces. With both presses planted 0.3 s late, the old waits failed both (the Undo one with the same assertion as run 3) and the new ones passed.

The first scan for more of these compared only adjacent statements, so it missed a press followed by one `pilot.pause()`. Review 1 found five in `test_library_ingest_analyze_skipped.py`: `..._paints_per_item_outcomes_on_their_own_rows`, `..._does_not_toggle_media_select_mode`, `..._over_a_mixed_set_auto_skips_already_analysed_and_notifies`, `..._reports_a_raised_exceptions_own_message` and `test_auto_skipped_ids_are_resolved_not_left_actionable_forever` waited for `analyze_running is False`. They now wait for the run's recorded outcomes as well (`_run_settled`). With the five presses dropped, all five go red ("the run never settled"); with the five presses 0.3 s late, the old waits failed four of the 14 tests (the fifth passed without its press) and the new file passes 14 of 14.

**What the second scan covered.** All 84 cases with every `Button.press` planted 0.3 s late, and every `_wait_for_condition` and `_wait_for_selector` logged when it held on its first check within those 0.3 s. On the code before the fix it named those five waits and one helper, `_open_pending_viewer_return` (`test_library_media_return_settlement.py:702`, five tests); after it, only the helper, whose next line waits for the return settlement itself. It sees only presses made through `Button.press` and waits made through those two helpers.

Nine of the 84 fail under that plant after the fix, and none is this shape:
- five read after one `pilot.pause()` with no wait, so a late press can only fail them: `test_pressing_analyze_skipped_runs_the_worker_over_exactly_those_ids`, `test_press_over_an_entirely_already_analysed_set_notifies_and_runs_nothing`, `test_import_run_that_dies_with_the_screen_names_the_import_run`, `test_rows_still_open_while_the_page_sits_behind_the_stale_gate`, `test_media_type_filter_keeps_selected_id_in_step_with_the_canvas`. The first three are the rest of review 1's seven;
- `test_resize_off_the_media_route_does_not_resolve_the_media_layout` is the same with two pauses;
- in three the planted press or the next query meets a control that was replaced meanwhile: `test_clear_finished_prunes_the_stale_outcome_for_a_reused_media_id`, `test_bulk_delete_confirm_copy_wraps_in_the_real_items_pane_floor`, `test_media_trash_compact_pane_priority_survives_page_and_filter_refresh`.

They are left as they are. All nine passed every unplanted run; in the two analyze-skipped ones that were timed, `pilot.pause()`'s idle wait returned 60-80 ms after the press was handled (load 12-16).

**One more, seen under the same plant (load 24).** `test_rail_media_count_returns_to_the_restored_total_after_undo` read the rail's painted row at once and got `''` (`'Media (3)' in ''`): the row was between mounts. It passed in the other planted run with those reads, and in every unplanted one since the Undo fix. Its three painted reads now wait for the count (`_wait_for_painted_media_count`).

**One more, red on Linux (PR CI, 2026-11-29).** `test_media_trash_entry_requests_one_independent_initial_page` failed once with "Trash entry request never reached the service". The applied scope is set before the page repaints; the repaint replaces `#library-media-trash-open` and then moves focus, so the Enter could be lost. With that repaint planted late (eight delays, 0 to 0.3 s, one run each), the old focus-and-Enter was red with the same message at 0.01 and 0.02 s; the new steps (wait for the painted scope line, `press()` the mounted opener, wait for the Trash status) passed all eight. The test checks the request's scope; the opening Enter has its own test, `test_media_trash_focus_initial_success_and_empty_fallback`, which is not one of the 63 and runs on no lane.

**Negative controls** (temporary edits, reverted): without the re-cap call in `_update_status_fold`, the fold test goes red on `actions=... bottom 50 <= 49`; with `immediate=False` in the slot holder, the contended test goes red on `('local:media:2',) == ()`.

**Lane (AC#2).** Serial, with the lane's flags (`--timeout=180 --durations=0 --durations-min=0 --tb=short`): 84 of 84 in runs 1 and 2 (163 s at load 22-7, 179 s at 7-10), 83 of 84 in run 3 (188 s at load 9-13; the Undo race above). After its fix the whole bulk-delete file passed 3 of 3 (6 tests, 13-16 s). One more run of all 84 in census order, in a venv built from the lane's dependency line (pytest 9.2.0): 84 passed, 219 s, load 8-17.

The census gains 63 entries at the tail, one per function, and the floor goes from 2832 to 2895, the measured count. `test_automatic_entry_worker_composes_screen_once_and_routes_in_place` (18 cases, 35-41 s) is one entry, over the 30 s entry budget: its case ids come from a lambda, which the census checker refuses to list one by one. It sits on shard 25, the lightest.

**Shard budget.** Replayed over nightly run 46130124918 (one run, all 42 UI logs), each new entry charged its slowest time over the three serial runs (203 s in all; 231 s with the lane-venv run) and then 2.6 times that:
- heaviest shard 16.7 pytest min before and after (shard 20, +2 s of local time), or 16.8 at 2.6 x 231 s;
- shard 25 gains the most (5.8 to 6.6, or 8.0 at 2.6x); every other shard gains 0.0-0.4 min.

Shards 4, 20, 26 and 32 are over the header's 13.0 min in that run without this change, so a re-deal is a separate decision.

Files: the 13 test files named above, `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`.
