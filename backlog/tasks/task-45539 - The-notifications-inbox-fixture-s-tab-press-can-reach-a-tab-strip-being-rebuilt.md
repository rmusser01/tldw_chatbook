---
id: TASK-45539
title: The notifications inbox fixture's tab press can reach a tab strip being rebuilt
status: Done
created_date: 2026-12-07 20:08
labels:
- tests
- follow-up
- flaky
priority: medium
updated_date: 2026-12-07 20:35
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-07 nightly (run 47790030458) failed test_inbox_corrupt_store_reports_load_failure: the inbox fixture waited 15 s for the first inbox load after pressing the Notifications tab. Locally that wait timed out in 4 of the first 7 whole-file runs, then in none of 9 traced runs of the original fixture. When it completed, the load took 0.10-0.26 s. A captured failure showed the section still 'items', no worker started, and a different #wl-tab-notifications instance than the one pressed: every workbench rebuild replaces the tab strip, and one rebuild had landed after the press, but which rebuild dropped it was not captured. Separately, the mutation tests' activate helper failed 2 of 18 local runs with NoMatches on the action button: the pane is recompose=True on both its list and its selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The inbox fixture switches to the Notifications section even when its first tab press is lost
- [x] #2 A first press that is dropped on purpose is absorbed by the fixture, and the original single-press fixture fails under the same drop
- [x] #3 Each mutation test finds its action button even when the inbox pane is recomposing
- [x] #4 Repeated whole-file runs under load pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the first load and capture state when the fixture's wait times out.
2. Retry the tab press until the section switches; wait for the action button before capturing it in activate.
3. Prove the retry with a deliberately dropped first press, against the fixed and the original fixture.
4. Run the whole file repeatedly in parallel.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only fix in Tests/UI/test_notifications_inbox_responsiveness.py.

- New `press(screen, selector)` helper: waits for the control to be mounted, then presses it.
- Fixture: presses the current #wl-tab-notifications through `press` until active_section is 'notifications' (15 s bound, AssertionError naming the section on timeout), then waits for the load as before. A captured timeout on the original showed section 'items', no workers, and a replaced tab button. The completed load takes 0.10-0.26 s, so the 15 s wait was never short.
- activate(): waits for the action button to exist, then reads the current pane and button. NotificationsPane recomposes on both notifications and selected_notification, so the button can be absent for a moment (NoMatches in 2 of 18 local runs). The three refresh-button presses use `press` for the same reason.

Evidence:
- Negative control: a patch that swallows the strip's first Pressed. The fixed fixture passes; the original fails.
- 9 whole-file runs (3 parallel x 3 rounds, load 20-50), and 6 more after the review-round helper: all 12 passed each time. The drop control passes on the final code too.
- Not shown: the natural lost press did not recur in 138 later fixtures, fixed or traced original, so which rebuild drops it is still unknown. The retry covers any cause that leaves the section unswitched. TASK-45540 tracks finding that rebuild in the product.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
