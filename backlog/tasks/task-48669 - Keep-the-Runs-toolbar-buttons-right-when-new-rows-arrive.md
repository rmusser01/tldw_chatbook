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

**Not covered.** When a run finishes while it is selected, the once-a-second progress update (`apply_run_progress`) repaints the row and the detail but not the buttons, so Cancel stays available until the next redraw. That is a separate path and was left alone.

**Files.** `tldw_chatbook/UI/Watchlists_Modules/runs_pane.py`, `Tests/Watchlists/test_watchlists_runs_pane.py`. The User Guide already describes this behaviour.
<!-- SECTION:NOTES:END -->
