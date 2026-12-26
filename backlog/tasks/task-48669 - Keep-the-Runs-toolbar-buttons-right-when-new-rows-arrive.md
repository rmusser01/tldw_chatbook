---
id: TASK-48669
title: Keep the Runs toolbar buttons right when new rows arrive
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 22:00'
updated_date: '2026-12-24 22:00'
labels:
  - watchlists
  - bug
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists Runs tab offers Re-run only for a failed run whose failure can be retried, and Cancel only for a running run. That holds when a run is selected. When new rows arrive while a run is selected (Refresh, or the tab's own load), the toolbar is rebuilt from a second, older rule: Re-run becomes available for a completed or non-retryable run, and Cancel goes dead on a running one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After new rows arrive, Cancel is available for a selected running run and for no other status.
- [x] #2 After new rows arrive, Re-run is available for a selected failed run only when its failure can be retried, and not for a running or completed run.
- [x] #3 When Re-run is offered on selection does not change.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a test that selects a run, assigns a new `runs` list, and checks both buttons for running, completed, retryable-failed and non-retryable-failed runs.
2. Move the button rule into one method that both `RunsPane.compose()` and `RunsPane._update_action_buttons()` use.
3. Run the pane, run-detail and Watchlists shell run tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`RunsPane.compose()` and `RunsPane._update_action_buttons()` now both read one method, `_action_button_state()`, so the Runs toolbar follows the same rule however it is drawn. The rule itself is the one `_update_action_buttons()` already had.

**Cause.** `runs` is a `recompose=True` reactive. A refresh assigns `runs` and then `selected_run`; the watchers repaint the old buttons first, and the rebuild then replaces them with whatever `compose()` yields. `compose()` had its own copy of the rule, from before commit 5ef7f5ccd5 limited Re-run to retryable failures.

**Tests.**
- `test_new_rows_keep_the_selected_runs_action_buttons` covers four runs. Without the fix the running, completed and non-retryable cases fail; the retryable case passed before and still does.
- `test_local_rerun_uses_source_id_and_inert_name` and `test_server_rerun_uses_job_id_and_display_name` pressed Re-run on runs with no failed status, which only worked because of this defect. They now use a retryable failed run.
- `test_mounted_server_run_deep_link_reseeds_server_rerun_identity` in the Watchlists shell file relied on the defect too: its failed run had no failure category. It now has a retryable one.
- `test_runs_pane_disables_rerun_without_backend_target` used runs that had not failed, so it no longer tested the missing target. It now starts from a retryable failed run.
- `test_a_running_run_poll_cannot_resurrect_a_cleared_tree_scope` failed once here for another reason: it put rows in the pane without waiting for the tab's own load, which can replace them. With that order forced it fails with and without this change, and passes with the `_open_runs_tab` wait its neighbours use, so it now uses it.
- Plan step 3: the pane file and the shell tests that use the Runs pane pass. Six run-detail tests fail with and without this change, because their fake service lacks `list_reader_items_page`; the rest of that file was not run to the end.
- Checked in the running app: with new rows arriving, the buttons stayed right for a running, a completed and a non-retryable run.

**Not covered.** The once-a-second progress update (`apply_run_progress`) also left the buttons stale when a selected run finished. That is a different path and has its own task.

**Files.** `tldw_chatbook/UI/Watchlists_Modules/runs_pane.py`, `Tests/Watchlists/test_watchlists_runs_pane.py`, `Tests/UI/test_watchlists_destination_shell.py`. The User Guide already says when Re-run is available; it does not mention Cancel run.
<!-- SECTION:NOTES:END -->
