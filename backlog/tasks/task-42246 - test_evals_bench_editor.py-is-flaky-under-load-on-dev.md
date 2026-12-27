---
id: TASK-42246
title: "test_evals_bench_editor.py is flaky under load on dev"
status: Done
assignee:
  - '@claude'
created_date: 2026-11-22 00:17
updated_date: 2026-12-25 19:30
labels:
- follow-up
- tests
- evals
priority: low
references:
- Tests/UI/test_evals_bench_editor.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the recompose stream (round 19). `Tests/UI/test_evals_bench_editor.py` (the stream's list gave `Tests/Evals/`) fails intermittently under machine load on dev. Not reproduced here; no node or failure message was reported, so the first step is to find which nodes flake.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The flaking nodes are named, with the failure each shows under load and how it was reproduced (for example a loaded `-n 4` run repeated)
- [x] #2 The cause of each red node is named and fixed
- [x] #3 The file passes five repeated runs at `-n 4` under load on a branch carrying the fix, with the load recorded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the file on dev under load and record which tests fail and how.
2. Trace one failing test to find what the click and the form were doing.
3. Make the file's shared harness wait for the pane rebuild and the layout after it.
4. Run the file five times at `-n 4` under load.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The change is in the test harness only: `EvalsHarness.run_test` in `Tests/UI/test_evals_bench_editor.py`. No app code and no assertion changed.

**Which nodes (AC #1).** One run without xdist of the file on dev at load 82 to 113 gave 22 failed, 58 passed. The failures were `NoMatches` for a form or Inspector widget, or an assertion that Save or a target button had had no effect:

- readiness and Inspector: `test_probe_preview_renders_leading_space_markers`, `test_ready_target_renders_the_readable_label_ready`, `test_blocked_target_renders_owner_problem_and_next_action`, `test_continuation_renders_under_its_target_row_with_whitespace_markers`, `test_markup_hazard_continuation_renders_literally_without_crashing`, `test_empty_continuation_renders_nothing_extra`, `test_long_continuation_is_truncated_with_an_ellipsis`, `test_estimate_shows_call_count_and_time_and_no_cost_for_local_targets`, `test_bench_with_duplicate_target_id_composes_without_raising`, `test_steered_target_row_with_a_markup_hazard_prefix_does_not_crash`
- form and Save: `test_save_persists_every_field_and_reselects_the_bench`, `test_trailing_newline_after_the_last_probe_does_not_persist_an_empty_probe`, `test_top_k_parse_failure_renders_the_pinned_callout_and_keeps_typed_state`, `test_prompt_mode_switch_revalidates_targets_and_names_the_offending_target`, `test_save_without_touching_the_checkbox_preserves_capture_continuations_flag`, `test_is_dirty_flips_true_independently_for_each_scalar_field`, `test_is_dirty_is_false_when_probes_textarea_exactly_matches_loaded_probes`
- targets: `test_remove_target_row_and_save_persists_the_removal`, `test_duplicate_add_is_rejected_inline_with_the_pinned_text`, `test_zero_models_state_offers_create_target_and_stages_it`, `test_staged_target_edits_survive_unsaved_name_and_probe_text`, `test_capture_continuations_checkbox_survives_a_targeted_targets_section_rebuild`

Which nodes fail changes from run to run; every test that selects a bench and pauses once is exposed.

**Causes (AC #2).** `test_save_without_touching_the_checkbox...`, traced over 15 repeats on dev, failed 8 times.

1. `EvalsScreen.select` rebuilds the panes in a worker, and one `pilot.pause()` can return before the form is mounted (`NoMatches`, 1 of the 8) or before it is laid out (7 of the 8). A click on a widget with no position lands at 0,0, on the Home tab, so Save was never pressed. The typed text was still in the form: no edit was lost.
2. Staging a target scrolls the form one or two refreshes later (`_keep_create_control_in_view`). Save moved two rows between the click reading its position and the click landing. This showed only after the first cause was fixed (1 of 24 repeats of `test_add_from_picker_stages_a_row_and_save_persists_it`).

`pilot.pause()` in this harness now waits for the selection worker, then until two refreshes in a row leave every button in place. It gives up after 30 s with a `TimeoutError` and returns at once if the app has crashed. The two bench tests in `Tests/Library/test_library_notes_canvas_pending_lookup.py` use the same fixture and get the same wait.

**Runs (AC #3).** Five runs in a row at `-n 4` on the final code, with those two Library tests added: 82 passed each time. The one-minute load at the start was 68, 85, 65, 61 and 67. Before that, at load 87 to 122, four of five runs passed; the fifth is the separate failure below. The file merged with the version in PR 4146, which changes it too, passed 81 of 81.

A separate failure turned up once in the runs before those: `bootstrap_creation_unsettled`, raised while the app started, before any form existed. It has the signature that TASK-45970 traced to a marker another process leaves in the shared system temp folder. My run script shared that folder; each of the five runs above had its own `TMPDIR`. That the marker came from another session is an inference from TASK-45970: the marker was gone when I looked.
<!-- SECTION:NOTES:END -->
