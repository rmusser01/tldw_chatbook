---
id: TASK-45542
title: Three UI tests asserted before a timer, a snapshot or a 0.4 s carry window
  settled
status: Done
created_date: 2026-12-07 20:49
labels:
- tests
- follow-up
- flaky
priority: medium
updated_date: 2026-12-07 20:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 12-07 nightly (run 47790030458) failed three UI tests that pass alone. test_library_character_repair asserted focus after one 50 ms pause, but the dialog restores focus from a 10 ms timer once its worker ends. test_library_empty_state_reports_empty_with_next_action read the Library landing as soon as the canvas mounted, before the source snapshot replaced 'Notes (…)' with counts; it also failed on the 12-05 nightly. test_a_run_status_flip_that_moves_no_marker_still_reuses_the_build counts rebuilds across an explicit sync and a poll tick, and a carried build older than CONSOLE_TICK_BUILD_CARRY_MAX_AGE_SECONDS (0.4 s) is refused by design, so a stall on a loaded host reads as a rebuild.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The repair test waits, bounded, for focus to land on the refresh button
- [x] #2 The empty-state test reads the landing only after the source counts are shown
- [x] #3 The carry-reuse tests pin what a reuse keys on independent of host stalls, while the age limit keeps its own test
- [x] #4 Each fix has a forced-delay or load reproduction that fails before it and passes after it, or says why none exists
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Instrument each failing assertion and reproduce under CPU load or a forced delay.
2. Classify each as a test or product race from the captured state.
3. Make each test wait on its cause, without weakening its assertion.
4. Re-run under load and run each whole file.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only.

- `Tests/UI/test_library_character_repair.py`: after Confirm, the test waits, bounded at 100 x 0.05 s, for `app.focused is refresh`, then asserts as before. Captured: 1 of 12 node runs under `yes` load had focus None at 50 ms and on refresh at 1 s. `_apply_owned` (`library_character_repair_controller.py` ~507-512) restores focus via `set_timer(0.01, refresh.focus)`. Forced delay: with that timer set to 0.3 s, the original test failed 2 of 2 parametrized cases and the fixed one passed 2 of 2.
- `Tests/UI/test_destination_visual_parity_correction.py`: the empty-state test re-reads the landing, bounded, until "Notes (0)" shows, then asserts as before. The landing (`library_screen.py` ~14393) reads "Notes (…)" until `_library_loaded`. CPU load alone did not reproduce it. A 1 s delay in `list_notes` reproduced CI's exact message; that test failed before the fix and passed after it.
- `Tests/UI/test_console_run_tick_workspace_carry.py`: `_count_builds`, used by every reuse test, sets `CONSOLE_TICK_BUILD_CARRY_MAX_AGE_SECONDS` to 3600 s. Those tests pin what a reuse keys on, and the 0.4 s age limit keeps its own test in the same file. This one never failed on its own: 8 whole-file runs at load ~47 were green, with the carry 7-21 ms old. A 0.5 s sleep between the explicit sync and the poll tick reproduced CI's `assert 1 == 0` and passed with the fix. The stall is the inferred cause; CI left no state to confirm it. The file's push-outside-the-tick and fingerprint tests are left as they are. A stall makes the carry be refused, so the tick rebuilds, and each test's asserted outcome still holds. A stall can skip the reuse those tests guard, but it cannot fail them.

Evidence: 6 bounded runs of the repair and empty-state nodes under `yes` load (12 busy processes) all passed. The three whole files together: 169 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
