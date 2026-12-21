---
id: TASK-48180
title: Workbench mode and command strips raise MountError when a sync lands after quit starts
status: Done
assignee:
  - '@claude'
created_date: '2026-12-21 18:20'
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

This is the shutdown window that TASK-41500 recorded in `backlog/docs/lessons-textual.md`. Once `App._exit` is set, Textual's `is_attached` is False for every node, and `Widget.mount` raises for a node that is not attached. The shared Workbench strips mount new chips and buttons without checking for that. Every destination that syncs them from a worker (Console, Lab, Research, Evals) can end on this error when quit starts during a sync.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A mode strip or command strip given a new chip or button while the app is exiting mounts nothing and raises nothing.
- [x] #2 A strip that skipped a sync that way still mounts the new chips or buttons on its next sync once the app is live.
- [x] #3 A regression test fails on the unguarded strips with the same MountError and passes with the guard.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a test that mounts both strips in a small app, sets `app._exit`, syncs one new chip and one new button, and asserts nothing mounted or raised. Then clear `_exit` and check that the next sync mounts them.
2. In `ModeStrip.sync_modes` and `CommandStrip.sync_actions`, return before `mount` when the strip is not attached. The synced-state marker stays unset, so the next sync redoes the work.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both strips now return before `mount` when the strip is not attached (`tldw_chatbook/UI/Workbench/workbench_widgets.py`). The fix sits in the shared widget, not in the Console caller, so every destination that syncs these strips is covered. Returning early leaves `_synced_modes` and `_synced_actions` unset, so a later sync on a live app is not skipped by the task-15452 equality check.

`test_strips_mount_nothing_once_the_app_is_exiting` (in `Tests/UI/test_workbench_widgets.py`) sets `app._exit` around one sync of each strip, then clears it and syncs again. Without the guard it fails with `MountError: Can't mount widget(s) before ModeStrip(id='modes', ...) is mounted`, the same error as the flake. With the guard it passes.

Verified on dev 0c3af114d5:
- `Tests/UI/test_workbench_widgets.py`, `test_research_mode_strip.py`, `test_console_projection_restyles.py` and the two size-ratchet files pass.
- `Tests/UI/test_lab_mode_strip.py` has three failures (`RecoveryRequired: raw_source_selection_changed`). They fail the same way on a clean dev checkout and are not in the UI PR gate.
<!-- SECTION:NOTES:END -->
