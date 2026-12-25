---
id: TASK-48976
title: Fix workspace tree cursor tests that a late Console refresh can break
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 21:15'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four pushes in `Tests/UI/test_console_workspace_tree_cursor_layout.py` give a live Console a hand-built workspace tree without telling the screen's own builder. The next Console refresh puts the first tree back, so a test can fail at random, or pass without checking what it says it checks. TASK-42148 fixed the same race in another file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The race is shown by forcing real refreshes, and each affected test fails before and passes after under them
- [x] #2 Tests that passed with their pushed state gone now assert that it is there
- [x] #3 The file's tests can run on dev, against a visible workspace tree
- [x] #4 No assertion is removed, no sleep is added and no limit is raised
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force one real refresh after every push, and separately one at every pause.
2. Hold each pushed state in the screen's builder with `_hold_workspace_state`.
3. Check with negative controls that each hold and each new assertion is needed.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change in one file. Users cannot hit the race: in the app the tree only shows what the screen's builder returns.

**The race.** `_console_with_probe_tree` makes the builder return the first tree, and four tests later push another one. One real `ChatScreen._sync_console_workspace_context` after such a push puts the first tree back (seen in a trace of every push). Each push now goes through `_hold_workspace_state`.

| Test | Forced refresh, before | After |
|---|---|---|
| `test_tree_tooltip_stays_correct_across_width_changes` | fails | passes |
| `test_tooltip_target_removed_by_projection_push_is_not_served_stale` | fails | passes |
| `test_projection_content_changes_still_reach_the_allocator` | passes with its tree gone | passes, and asserts the tree is there |

Forced two ways: one refresh after every push, and one at every `pilot.pause()`. Without their holds, the pushes of `replacement` and `grown` fail on the new assertions.

**Found on the way, and needed for the above.**
- Every test here that mounts the Console failed on dev in setup with `RecoveryRequired("raw_source_selection_changed")` (the TASK-45911 class). No PR or dev lane names this file, so nothing showed it. Added the `bootstrap_profile` marker.
- The Workspaces section has started collapsed since 7cfe6b21c2, so the tree was hidden at 0x0 and the two tooltip tests failed with nothing forced. `_console_with_visible_probe_tree` opens it first. It is separate from the shared helper because `test_console_workspace_action_menu.py` imports that one and toggles the section itself.
- The allocator test passed with no push at all, on reconciles left over from its setup. The setup now waits for a quiet Console and an idle rail; without a push the test now fails. Any push requests an allocation pass, so the test shows that a push reaches the allocator, not that growth alone does.
- The same wait covers a Console worker still running when the setup returns: before, the two cursor-move counting tests failed with `allocation_runs: 1`.

**Not affected.** The teardown, scoped-reconcile and tooltip-memo tests pass under both kinds of forcing. The three tests that count reconciles pass with one late refresh; with a refresh at every pause they fail, because they count the forced refreshes themselves (60, 80 and 8, one per pause). A real refresh that starts inside their counting window could still add one.

**Evidence** (macOS, load 50-170, scratch profile, on dev 7c141bbab4): all 9 pass with nothing forced and with one late refresh. The forcing probe is a throwaway pytest plugin and is not committed.

**Left alone.** With the marker applied, `test_console_workspace_action_menu.py` and `test_console_rail_reflow_hover_budget.py` have three failures each, the same tests with and without this change.
<!-- SECTION:NOTES:END -->
