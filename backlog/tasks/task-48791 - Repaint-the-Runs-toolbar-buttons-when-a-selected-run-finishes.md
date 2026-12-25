---
id: TASK-48791
title: Repaint the Runs toolbar buttons when a selected run finishes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 23:55'
updated_date: '2026-12-24 23:55'
labels:
  - watchlists
  - bug
priority: medium
dependencies:
  - TASK-48669
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the run selected in the Watchlists Runs tab finishes, its row and detail update by themselves but the toolbar does not. Cancel stays available on a run that is over, and Re-run stays unavailable after a failure that can be retried, until the user selects something else or refreshes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When the selected run stops running, Cancel becomes unavailable without a new selection or a refresh.
- [x] #2 When the selected run fails in a way that can be retried, Re-run becomes available; for a completed or non-retryable run it does not.
- [x] #3 Another run finishing does not change the buttons of the selected run, and the update does not rebuild the table.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with a test that applies a progress update to a selected running run and checks both buttons.
2. Repaint the buttons from the existing rule where the progress update changes the selected run.
3. Check it in the running app by finishing a selected run.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`RunsPane.apply_run_progress()` now calls `_update_action_buttons()` when the updated run is the selected one. It writes `selected_run` with the watcher suppressed, so nothing else repainted the buttons. The rule is unchanged and still lives only in `_action_button_state()`.

`test_a_progress_update_repaints_the_selected_runs_action_buttons` covers a selected run that completes, fails retryably and fails non-retryably, plus an unselected run that fails. Without the fix the first three fail.

Checked in the running app: a selected run was finished in the database with no key press or click. Cancel went off for a retryable failure and for a completed run, and Re-run came on only for the failure.

**Limit, not changed here.** The progress update stops one minute after a run is selected (`run_poll` ticks 60 times). A run that finishes later keeps its old row, detail and buttons until the user refreshes or selects again.

**Files.** `tldw_chatbook/UI/Watchlists_Modules/runs_pane.py`, `Tests/Watchlists/test_watchlists_runs_pane.py`.
<!-- SECTION:NOTES:END -->
