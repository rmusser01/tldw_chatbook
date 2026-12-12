---
id: TASK-38204
title: >-
  Tests: a state pushed straight into the Console Conversations tray is
  overwritten by the Console's own startup syncs
status: Done
assignee: []
created_date: '2026-10-30 08:38'
labels:
  - tests
  - console
  - flaky
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tray tests that push a hand-built state straight into ConsoleWorkspaceContextTray (sync_state) and then pause once flake under host load: the Console's own deferred startup syncs land after the push and replace the state, so the tray re-renders the real rows. Measured 2026-10-30 with a probe of Tests/UI/test_console_workspace_tray_recompose_guard.py::test_a_structural_change_still_recomposes (push sections=(), one pause, expect no rows): 2 of 32 runs failed on dev ff815f8559 and 3 of 32 on the TASK-33622.6 branch, both with a new row instance and the tray state back at 1 section. The overwriting calls were ChatScreen._sync_console_workspace_context via _sync_native_console_chat_ui (worker, idle callback, and the recovered-images loader) and the workspace files-availability snapshot refresh. The same family made test_zero_result_workspace_search_stays_editable_and_initializes_without_echo flaky in the TASK-33622.6 review. A flaky pin hides real regressions and costs reruns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Tray tests that push a state directly wait until the Console's startup syncs have settled (or suppress them) before pushing, so the pushed state is the one rendered
- [x] #2 test_a_structural_change_still_recomposes passes 32 of 32 consecutive runs under the plain command on a loaded host
- [x] #3 The settle helper is shared, not copied per test file
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `_settled_tray` in `Tests/UI/test_console_workspace_tray_recompose_guard.py` still settles with four fixed `pilot.pause()` calls, and measure the structural test there (32 runs).
2. Replace the fixed pauses with the shared, bounded `_wait_for_console_quiet` (`Tests/UI/console_rail_section_helpers.py`, built on the screen's `console_pending_startup_work()`, TASK-42475). `_settled_tray` is already imported by `test_console_tray_read_aware_recompose.py`, so both files get it.
3. Per lessons-testing-evidence (TASK-42148), a quiet wait alone does not cover a files-availability refresh started after it; where the structural test checks its pushed state after an await, also hand that state to the screen's builder with the existing `_hold_workspace_state` helper.
4. Show the structural test 32 of 32 and the whole file repeatedly at `-n 2`, and a deterministic negative control for the hold.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Test-only change in `Tests/UI/test_console_workspace_tray_recompose_guard.py`.

- `_settled_tray` no longer settles with four fixed `pilot.pause()` calls. It waits, bounded at 15 s, with the shared `_wait_for_console_quiet` (`Tests/UI/console_rail_section_helpers.py`): the screen's `console_pending_startup_work()` (TASK-42475) empty on two polls in a row. No new helper; `test_console_tray_read_aware_recompose.py` imports `_settled_tray`, so its four tests get the same wait.
- `test_a_structural_change_still_recomposes` also hands its pushed state to the screen's builder with the existing `_hold_workspace_state` (`test_console_workspace_context_rail.py`, TASK-42148). The lessons doc records that a quiet wait alone misses a files-availability refresh started after it (a state build after the 1 s cache expires), and this is the one test here that checks its pushed state after an await.

Evidence (Windows, private-profile runner, `-n 2`, host CPU about 73% busy from other sessions, 2026-12-11, base origin/dev 647f3e6484):
- With the change: `test_a_structural_change_still_recomposes` 32 of 32, twice (quiet wait only, then the final version); the whole file 10 times, 100 passed; `test_console_tray_read_aware_recompose.py` 3 times, 12 passed.
- The old four-pause version could not be made to fail here: 32 of 32 on dev's file under the same load. Probes that held a cold read inside the first native sync for 0.6 s did not land it late either: the hold ended about 4 s before the push, because the mount wait before the pauses already outlasts it. So there is no red-on-dev run for the quiet wait.
- Negative control for the hold (scratch test, not committed): after the settle and the push, a production `_sync_console_workspace_context` call (what a late startup sync or availability refresh does) put the real row back in 3 of 3 runs without the hold, and left the pushed empty tray in 3 of 3 with it.

AC #2 is met as written, but it does not tell the versions apart on this host: dev's file also passed 32 of 32.

Not changed: `test_console_workspace_context_rail.py` keeps its own `_wait_for_console_startup_settled`, a near-copy of `_wait_for_console_quiet` (0.05 s polls instead of 0.02 s); merging the two is outside this task. The `_settled_tray` helpers in `test_console_rail_filter_typing.py` and `test_console_send_transition_layout_requests.py` mount the tray in a bare test app with no Console startup work, so they are not this race.
<!-- SECTION:NOTES:END -->
