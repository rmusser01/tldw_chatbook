---
id: TASK-43298
title: "The Console screen's own sync puts back the run inspector's state under five navigation tests that inject theirs"
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 15:55'
updated_date: '2026-11-29 16:10'
labels:
  - console
  - inspector
  - tests
  - follow-up
dependencies:
  - TASK-42462
priority: medium
references:
  - Tests/UI/test_console_inspector_navigation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_inspector_navigation.py::test_structural_run_recompose_restores_same_stable_action_id` failed in the UI lane of pull request #3575 on Linux ("Timed out waiting for approval action focused before structural recompose", run 46291294957, job 141440738214). That pull request changes neither the test, its helper nor the inspector, and the test also fails on `dev` on Windows: alone, 3 of 4 runs on `dev` `3b7af8cd64`.

**Why.** A red test in the required UI lane blocks every pull request it lands on, and this one is red by chance. TASK-42462 repaired a focus-history race in the same tests a week earlier; this is a second race it did not cover. Four other tests in the file inject run-inspector state the same way and are exposed to it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of the CI failure of `test_structural_run_recompose_restores_same_stable_action_id` is recorded with the evidence that shows it
- [x] #2 A screen push made on purpose between a test's injection and its next step fails `dev`'s version of that test with CI's message and leaves the repaired test passing
- [x] #3 The five tests that inject run-inspector state keep every assertion they had
- [x] #4 The five tests pass in repeated runs and the CI-failing test passes when starved of processor time; whatever else fails in the file is recorded with its message and its result on clean `dev`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Log every call of `ConsoleRunInspector.sync_state` during the stock test, with the product frames that made it, until a failing run is caught.
2. Make the failure deterministic: make the screen's own push on purpose between the test's injection and its focus step, on `dev`'s test and on the repaired one.
3. Repair the tests, not the product: give a test that injects state sole control of the inspector's state for its duration.
4. Run the five tests repeatedly, the whole file on both trees, and the CI-failing test starved of processor time.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause: a test race.** The Console screen pushes its own state into the run inspector whenever it syncs the control bar. A probe that logged every `ConsoleRunInspector.sync_state` call showed 8 to 15 such pushes in the seconds after mount, from five callers: the config-sync render (`ChatScreen._sync_console_control_bar_under_config`), a hooks refresh, the credential-readiness poll, the identity-surfaces sync and the coalesced control-bar sync (the last four through `inspector_data._sync_console_pending_display`). In three passing rounds the last push came 1.7 to 2.0 s before the test injected its own state. In the failing round the pushes were still arriving, and one landed 30 ms after the test's second injection: it carried the screen's real state (no enabled action), rebuilt the inspector, and the approval button the test was waiting on was gone. CI's message is the same thing one step earlier, with the push landing between the first injection and the focus step. `_open_inspector` stops the transcript sync timer for this very reason; that timer is one source of several.

**Shown on purpose.** A control made the screen's own push (the two statements at the end of `_sync_console_control_bar_under_config`) between the test's first injection and its focus step. On `dev`'s test: the push rebuilt the inspector and the test failed with CI's exact message, 2 of 2. On the repaired test: the push changed nothing and the test passed, 2 of 2.

**Repair.** `_own_run_inspector_state(inspector)` shadows the mounted inspector's `sync_state` with a no-op and returns the original bound method. The five tests that inject run-inspector state take it right after fetching the inspector and make their ten injections through the returned callable: `test_navigation_focuses_first_enabled_visible_control_in_nonoverflow_target`, `test_run_boundary_focus_never_leaks_to_sibling_group_control`, `test_structural_run_recompose_restores_same_stable_action_id`, `test_structural_control_and_boundary_removal_recovers_without_stale_reentry` and `test_run_sync_preserves_in_place_offsets_then_structural_shrink_clamps`. No assertion, wait or timeout changed. Product code is untouched: the screen putting its own state back is correct behaviour, and it was the tests' made-up state that could not survive it.

**Checks (Windows 10, branch on `dev` `d7bab8ee25`).**
- The five tests together (7 cases): all passed in three runs of three.
- The CI-failing test alone, pinned to one logical processor shared with two busy loops: 8 passed of 8. Before the repair, starved the same way: 3 failed of 6 on pull request #3575's code (2 with CI's message) and 4 of 6 on `dev` `3b7af8cd64` (3 with CI's message); the others failed opening the rail, see below.
- Whole file, twice on each tree at the same commit. Repaired: 37 and 38 passed of 40. `dev`: 37 and 37. `test_structural_control_and_boundary_removal_recovers_without_stale_reentry`, one of the five, failed once on `dev` ("Timed out waiting for removed boundary recovery to outer body") and in none of five runs on the branch.

**Still failing in this file, on `dev` too, and not touched here.**
- `test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset`: every run on both trees (TASK-24705).
- `test_persistent_malformed_owner_drains_recovery_with_outer_fallback`: 2 of 2 whole-file runs on the branch, 1 of 2 on `dev` (TASK-43140, repaired in pull request #3823).
- `test_disappearing_target_recovers_next_then_previous_and_keeps_outside_focus`: alone, 2 failed of 4 on `dev` and 1 of 4 on the branch ("Timed out waiting for next recovery target").
- `test_outer_hint_slot_stays_but_copy_blanks_at_scroll_end`: alone, 3 failed of 4 on `dev` and 1 of 4 on the branch (`assert '' == '▼ more sections — scroll'`).
Neither of the last two injects run-inspector state, and neither was looked into.

**Not verified.** No run on Linux yet: this pull request's CI is the first. Under starvation the stock test also failed once on each tree with "Inspect rail never opened" (the click that opens the rail), before the repair; that is a different step and was not looked into.

**Files.** `Tests/UI/test_console_inspector_navigation.py`; `backlog/docs/lessons-testing-evidence.md` (one lesson).
<!-- SECTION:NOTES:END -->
