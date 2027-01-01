---
id: TASK-48180
title: Workbench mode and command strips raise MountError when a sync lands after quit starts
status: Done
assignee:
  - '@claude'
created_date: '2026-12-21 18:18'
updated_date: '2026-12-21 19:21'
labels:
  - workbench
  - console
  - flake
  - shutdown
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_first_run_wizard_stray_navigation.py::test_navigation_resumes_once_the_wizard_leaves_the_stack` failed once under load (`-n 4`, load average about 60) on PR 4257's rebased head. The test body passed. At `run_test` teardown a Console sync worker (`_sync_native_console_chat_ui` -> `_sync_console_workbench_state`) was still running, and `ModeStrip.sync_modes` raised `MountError: Can't mount widget(s) before ModeStrip(id='console-workbench-mode-strip') is mounted`. The error came back as a `WorkerFailed`. Run serially, the test passed.

This is the shutdown window that TASK-41500 recorded in `backlog/docs/lessons-textual.md`. Once `App._exit` is set, Textual's `is_attached` is False for every node, and `Widget.mount` raises for a node that is not attached. Console's sync mounts new children in three widgets without checking for that: the shared Workbench `ModeStrip` and `CommandStrip`, and the top action row of `ConsoleControlBar`, which the same sync updates first. When quit starts during a sync, any of them can end the worker on this error.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A mode strip or command strip given a new chip or button while the app is exiting mounts nothing and raises nothing.
- [x] #2 A strip or bar that skipped a sync this way records nothing as pushed, so a later sync of the same snapshot to that widget still applies it.
- [x] #3 The Console control bar's top action row given a changed set of actions while the app is exiting mounts nothing, raises nothing and keeps its previous actions.
- [x] #4 A regression test fails with the same MountError when any one of the guards is removed, and passes with all of them.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a test that mounts both strips in a small app, sets `app._exit`, syncs one new chip and one new button, and asserts nothing mounted or raised. Then clear `_exit` and check that the next sync mounts them.
2. In `ModeStrip.sync_modes` and `CommandStrip.sync_actions`, return before `mount` when the strip is not attached. The synced-state marker stays unset, so the next sync redoes the work.
3. Review round 1: give `ConsoleControlBar.sync_actions` the same guard, move the strips' guard ahead of every child change, and lane the test file.
4. Review round 2: make each skipped snapshot drop one child as well as add one, so the tests also fail when a guard sits after the removals.
5. Review round 3: replace the helper with a plain attachment check, and make the bar test's id reader skip pruning buttons.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ModeStrip.sync_modes`, `CommandStrip.sync_actions` and `WorkbenchFrame._sync_panes` (in `tldw_chatbook/UI/Workbench/workbench_widgets.py`) return before they change any child when the strip, or the pane region, is not attached.
- Every real caller syncs a mounted strip, so a detached one is exiting, removed or not yet mounted. A strip that is not yet mounted has no children, and its compose reads the modes or actions the sync just stored.
- A skipped sync removes nothing, writes nothing to the button-id map and records no churn.
- `_synced_modes` and `_synced_actions` keep the previous push, so the task-15452 equality check does not skip a later sync of the same snapshot.
- That holds per widget. Console's `_push_console_control_state_if_changed` still records its last state after a widget skipped, so Console does not push the same snapshot again. Today the only detached cases on a live screen are exit and permanent removal, so nothing needs that push.
- Nothing in production builds a `WorkbenchFrame` (only Console builds the two strips). The frame's pane region gets the guard too, for consistency.

`ConsoleControlBar.sync_actions` (`tldw_chatbook/Widgets/Console/console_control_bar.py`) runs earlier in the same Console sync. When the visible top actions change on a detached row, it now returns before removing anything and puts its previous actions back.

`Tests/UI/test_workbench_widgets.py` is now laned whole in the UI PR gate, so the strips' test runs on PRs. The census floor goes from 3,338 to 3,339.

**Tests.**
- `test_strips_mount_nothing_once_the_app_is_exiting` (in `Tests/UI/test_workbench_widgets.py`) covers the two strips and the frame's pane region.
- `test_top_actions_mount_nothing_once_the_app_is_exiting` (in `Tests/UI/test_console_control_bar_recovery_height.py`) covers the control bar.
- The strips test sets `app._exit` around three syncs, one per widget. Each snapshot drops one child and adds another. The bar test sets it around one sync that drops all five fallback buttons and adds one.
- Both then check that no child started pruning, nothing mounted, the button-id map and synced markers did not move, and the bar kept its actions. Finally they clear `_exit` and check that the same snapshots now apply.

**Negative controls (2026-12-21, re-run on the round-3 guards, branch based on dev 0c3af114d5).** Removing one guard at a time fails its test with that widget's own `MountError`:
- `ModeStrip(id='modes')`
- `CommandStrip(id='actions')`
- `Vertical(id='workbench-pane-region')`
- `Horizontal(id='console-control-action-row')`

Three late placements fail the no-pruning check: the mode strip's guard just before `mount`, the command strip's after `_build_button` writes the id map, and the bar's after its removal loop.

**Verified (2026-12-21, dev 0c3af114d5).** The branch was then rebased onto dev 87eb18e611, whose two commits touch none of these files. Review round 4 re-ran the three test files on the rebased head (47 passed).
- Both test files and `Tests/UI/test_console_projection_restyles.py` pass after round 3 (47 passed).
- `Tests/UI/test_console_projection_restyles.py`, `test_console_run_tick_layout_requests.py` and `test_provider_context_display_controls.py` pass, and so do `Tests/Architecture/test_module_size_ratchet.py` and `test_screen_size_ratchet.py`. With the two test files above that is 324 passed, run after round 1.
- Preflight passes on the round-2 head; round 3 changed no census or derived file (3,339 entries against the 3,339 floor, mypy ratchet OK). So do `ruff --select F` and `Tests/lint/ruff_gate.py`, the selection CI's lint job runs (993 findings, all at or under baseline).
- Two files fail at app bootstrap with `RecoveryRequired: raw_source_selection_changed`, the same way on a clean dev checkout, and neither is in the UI PR gate:
  - `Tests/UI/test_lab_mode_strip.py` (three tests). Lab and Research use `DestinationModeStrip`, not these strips.
  - `Tests/UI/test_console_draft_sync_equality_gate.py` (nine tests).

**Observation, not changed here.** When the visible top actions change, `ConsoleControlBar.sync_actions` removes every action button and mounts a fresh set in the same tick. A new set that shares an id with the old one would raise `DuplicateIds`, because Textual still holds the removed button. Console always passes the same six top-action ids, so that path does not run with overlapping ids today. The new test uses an id that does not overlap.

**Observation, not changed here.** The strips count a child that is still pruning as existing, both before this change and after. A snapshot that re-adds an id removed earlier in the same tick would not mount it, yet would record it as pushed. Nothing reproduces this today.
<!-- SECTION:NOTES:END -->
