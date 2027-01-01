---
id: TASK-54431
title: Home's Upcoming Calendar can go blank when a visit interrupts its refresh
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 17:00'
labels:
  - ui
  - home
  - console
  - bug
  - flaky-test
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_first_run_wizard_stray_navigation.py::test_navigation_resumes_once_the_wizard_leaves_the_stack` fails now and then in the required check, and each failure costs a queued pull request a rerun of about two hours. It failed in CI in two ways, both of which trace back to the app:

- `WaitForScreenTimeout` (runs 52282578865, 52147468023, and the nightly run 52267752740 on `dev`). Returning to Home restarts its calendar refresh. If the previous refresh is replacing its rows at that moment, the interruption also stops the rows being removed, and the new rows are never shown.
- `NoMatches: TraceCallRecoveryCallout` (run 52267752740, a nightly run on `dev`). Quitting while Console is still being built can end the app with an error.

The test also raced itself: cancelling setup opens Console, but the test asked for Settings before that request had been made, so Console replaced Settings again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A calendar refresh interrupted while it replaces its rows still ends with the new rows shown
- [x] #2 Quitting or leaving while the recovery cards in Console's center region are being built raises nothing
- [x] #3 The wizard test waits for the Console that cancelling setup opens, then checks that Settings opens and is the active screen
- [x] #4 Deterministic tests cover #1 and #2 and fail without the fixes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce CI's timeout on unchanged code by changing only when the first calendar load returns.
2. Shield the calendar's row replacement from the exclusive worker's cancellation.
3. Use the shared `is_retired` check in Console's recovery region.
4. Order the wizard test's two navigations; repeat it; run preflight and the Ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two app bugs and one race in the test, all fixed.

- `HomeCalendarUpcomingWidget.sync_state` now shields the removal and mount of its rows. Before, Home's exclusive refresh worker could be cancelled inside `remove_children()`, which also cancelled the message pumps of the rows being removed. Pilot then waited 30 seconds for them, and for a user Upcoming stayed blank, because the state was already recorded as shown.
- `ProviderContinuationTranscriptRegion.sync_recovery`, and `on_mount` of its two callouts, return early when the widget is retired (`is_retired`, TASK-48847). Textual mounts no children once the app is exiting, so the lookup raised `NoMatches`.
- The wizard test waits for the Console that cancelling setup opens before it asks for Settings, and now also checks the active screen. No limit was raised, no sleep added and no assertion removed.

Evidence: a probe that only changes when Home's first calendar load returns. On unchanged `dev`, all 6 runs in which the refresh was cancelled during the removal failed with CI's timeout; the 4 other runs passed. With the fix the same cancellation happened in 6 of 10 runs and all 10 passed. The new widget tests fail without the fixes. They build the recovery cards only; the local Opus review read the mount handlers of the rest of Console's center region and found no other unguarded lookup.

Files: `Widgets/Home/home_calendar_upcoming.py`, `UI/Console_Modules/provider_continuation_recovery.py`, their two test files, the wizard test and `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
