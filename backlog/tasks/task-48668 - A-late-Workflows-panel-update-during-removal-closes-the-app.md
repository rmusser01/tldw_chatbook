---
id: TASK-48668
title: A late Workflows panel update during removal closes the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 21:50'
updated_date: '2026-12-25 03:10'
labels:
  - ui
  - workflows
  - bug
dependencies:
  - TASK-41501
priority: medium
references:
  - tldw_chatbook/UI/Workflows_Modules/console_context.py
  - Tests/UI/test_screen_navigation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console region of the Workflows tab reads its status on a worker thread and then updates its labels. If the app exits, the user leaves the tab, or the region is removed at that moment, the labels are already gone and the update raises `NoMatches: No nodes match '#workflows-run-status'`. That failed worker closes the app.

It also makes `test_overlapping_navigate_requests_complete_in_fifo_order`, which gates pull requests, fail at random on a loaded machine. TASK-41501 fixed the same problem for the Workflows and Schedules screens, but not for the panels inside Workflows. Found while testing TASK-48530.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Console-region update that lands while the region, its screen or the app is going away is dropped without raising
- [x] #2 The other Workflows panels with the same gap drop late updates too
- [x] #3 A quick test covers all three ways of leaving and fails without the fix
- [x] #4 The two TASK-41501 removal tests and the overlapping-requests test pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a small app test that sends an update on every event-loop step through exit, `switch_screen` and `remove()`; confirm it fails on dev.
2. Move the check TASK-41501 added to `WorkflowsScreen` into a function the panels can share, and use it in `apply_context`.
3. Check every other thread or deferred update in `Workflows_Modules`; fix only those with the same cause.
4. Run the navigation and Workflows tests, then preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Textual removes a widget's children before the widget's own Unmount, and `is_mounted` never turns False again, so checking `is_mounted` alone lets a late update query controls that are gone. A screen switch or a `remove()` marks the whole subtree `_pruning` first. An app exit sets `_exit` first, which makes every widget read as detached, and prunes later. The check TASK-41501 added to `WorkflowsScreen` tests for both, so it covers all three.

- That check is now `controls_live()` in `Workflows_Modules/library.py`. `WorkflowsScreen._controls_live()` calls it, with the same behaviour as before.
- `WorkflowConsoleContext.apply_context` uses it. This is the reported crash.
- Two more updates had the same gap and use it too: `WorkflowRunPanel.refresh_view` (deferred at mount and called by the run session) and the callback `WorkflowEditor.restore_view` defers. Textual runs deferred callbacks on whichever screen is current, so both could run after the user left the tab.
- `WorkflowsScreen._render_authoring` stops quietly if the screen or the app goes away while the editor form is being rebuilt. The rebuild waits for its mounts, and carrying on raised `NoMatches` or `MountError`. On a live screen those errors still raise.
- `WorkflowsScreen._open_choice` and `_run_saved` checked only `is_mounted` and now use `_controls_live()`. An answer that arrives after the user left touches nothing, and a run prepared after they left opens no confirmation over the next tab.
- Left alone: the paged chooser's worker looks up its controls before it waits, and the source picker's callback runs on the setup dialog's own message loop, which stops before its controls go.

**Tests.** `Tests/UI/test_workflows_updates_during_removal.py` sends an update on every event-loop step through each way of leaving, for each of the three panels, and checks that an update did land after the controls were gone. On dev e8c95f5b4e all nine cases failed with `NoMatches`; with the fix all nine pass. The file is on the UI pull-request lane (floor 3391 to 3392). It also checks that a live panel still shows the update.

`Tests/UI/test_workflows_editor.py` covers the interrupted rebuild (removal and exit), a late chooser answer and a late run confirmation. All four cases failed before their fix and pass with it. Breaking the check on purpose is caught: without the `_pruning` half six of the nine removal cases fail, without the `is_attached` half the rebuild-on-exit case fails, and a check that always says no fails all nine.

**Review.** A local review on Opus found the interrupted rebuild, the two `is_mounted` checks, the missing live-panel check and a wrong statement about app exit in these notes. All are changed as described here. It found no case where a panel in use would miss an update. It also pointed out two older bugs with other causes, which are being handled separately: a terminal resize during the first visit, and Retry reporting a failure.

**Runs** (2026-12-24, macOS, load 50-90):
- The overlapping-requests, exit-fence and tab-storm tests pass. The two TASK-41501 removal tests timed out during set-up in one run and passed on a rerun.
- Nine Workflows test files, branch against dev dec03fe2b7: 11 of 162 failed on the branch, 12 on dev. Five failed only on the branch. `test_raw_edits_reconcile_values_schema_and_summaries_without_synthetic_edits` fails on dev too when repeated: it reads the form one poll too early. The other four passed 3 of 3 repeats on both sides.
- After the review changes: the removal and editor files gave 78 passed, 1 failed; the navigation, mount and run tests gave 66 passed, 2 failed. The failures are `test_incomplete_field_is_repairable_across_fresh_screens` (extract_text) and two cases of `test_setup_error_identifies_field_and_preserves_inputs`. Repeated three times, all three passed every time on the branch. On the base commit 7160e61f4b the first failed twice and the note-title case once; the workflow-inputs case passed there too, so it has not been seen failing without this change. It fails the same assertion as the note-title case.
- Both size-limit files, the UI lane census tests and `preflight.sh` pass.
<!-- SECTION:NOTES:END -->
