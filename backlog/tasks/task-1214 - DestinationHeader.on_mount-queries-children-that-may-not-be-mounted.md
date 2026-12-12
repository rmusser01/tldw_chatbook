---
id: TASK-1214
title: DestinationHeader.on_mount queries children that may not be mounted
status: Done
assignee: []
created_date: '2026-07-28 14:45'
updated_date: '2026-12-12 02:00'
labels:
  - bug
  - ui
  - workbench
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DestinationHeader.on_mount calls sync_state, which query_one()s #workbench-header-title, #workbench-header-subtitle and #workbench-header-status. Those are the header's own compose() children, and on a busy frame they are not mounted yet, so query_one raises NoMatches out of on_mount. Reproduced intermittently (roughly 1 run in 3) against the Console destination header, #console-workbench-header, while running an unrelated Speech test suite that mounts the full app. Pre-existing on dev; not introduced by the Speech redesign branch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mounting a DestinationHeader never raises NoMatches from on_mount, under repeated runs
- [x] #2 The header still shows its title, subtitle and status once mounted
- [x] #3 A regression test mounts the header and fails on the unguarded version
- [x] #4 A RecoveryCallout (the header's sibling in the Console shell, same on_mount -> sync_state shape) never raises NoMatches from on_mount when it is removed before its children mount, shown by a regression test that fails on the unguarded version
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm `DestinationHeader.on_mount` -> `sync_state` -> unguarded `query_one` is still the shape on origin/dev.
2. Find the ordering that leaves `on_mount` without children on Textual 8.2.8 and force it in a test (no reliance on load).
3. Make `sync_state` hold the state when the children are absent (compose builds them from `self.state`, `on_mount` syncs again) without changing the task-15452 / TASK-36012 gating.
4. Put the tests in a new file (open PR #4009 edits `Tests/UI/test_destination_headers.py`).
5. (PR #4112 review) Give `RecoveryCallout.sync_state`, the header's sibling in the Console shell, the same guard and the same forced-order tests (AC #4).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause, read from Textual 8.2.8: `mount()` registers the header at once; its own message loop later dispatches `Compose` (mounts the children) and then `Mount` (`MessagePump._pre_process`). `Widget.mount` returns an empty `AwaitMount` when the header is `_pruning` or `_closing`, so a header removed (or an app exiting) between the two steps runs `on_mount` with no children, and `query_one` raised `NoMatches` into `App._handle_exception`. A caller's `sync_state` before `Compose` hit the same lookup.

Fix (`tldw_chatbook/UI/Workbench/workbench_widgets.py`): `sync_state` still adopts `self.state` and still updates only the Statics whose copy changed, but looks all of them up first; on `NoMatches` it returns without recording `_synced_state`. `compose()` already builds the Statics from `self.state`, and the `on_mount` sync then applies the copy and the status / density / empty-subtitle classes. The SimpleNamespace doubles in `Tests/UI/test_workbench_widgets.py` keep their call counts.

Test: new `Tests/UI/test_destination_header_mount_order.py` (not `test_destination_headers.py`, which open PR #4009 edits). It forces the orderings: `host.mount(header)` then `header.remove()` before `Compose` (the `on_mount` path), and `host.mount(header)` then `header.sync_state(new)` before `Compose` (title, subtitle, chip text and classes must show the new state once mounted), plus a normal mount and re-sync.

Verified on base `82280a724f` (origin/dev): unfixed, 2 of 3 fail with `NoMatches: No nodes match '#workbench-header-title'`, the first raised from `DestinationHeader.on_mount` -> `sync_state`; fixed, 3 of 3 pass, and 30 of 30 with the file run 10 times at `-n 2`. `Tests/UI/test_workbench_widgets.py` (the sync_state doubles) passes. The full-app header files (`test_destination_headers.py`, `test_destination_header_compact_floor.py`, `test_lab_mode_strip.py`, `test_lab_frame.py`, `test_schedules_workbench.py`, ...) fail on this Windows machine with `RecoveryRequired: raw_source_selection_changed`; three of them were run alone on unchanged origin/dev and failed with the same counts (8, 7, 3), and the two other failing nodes (`test_warm_send_transitions_lay_out_no_same_size_rail_widget`, `test_folded_screens_box_owning_destination_in_nav`) fail on origin/dev too, so Linux CI is the evidence for those files. Ruff gate, markup check and `Tests/Architecture/test_module_size_ratchet.py` pass.

Review follow-up (PR #4112, AC #4): `RecoveryCallout` had the same `on_mount` -> `sync_state` -> unguarded `query_one` shape, and in the Console it is the header's sibling under `#console-shell`, mounted in the same `mount_all` (`schedules_workbench.py` mounts one too), so fixing only the header could just rename the flake. Its `sync_state` now resolves the title, body and action children right after the equality gate and returns on `NoMatches` without recording `_synced_state`. Its `compose()` builds empty Statics, so the `on_mount` sync is what fills them. The same test file gained `test_recovery_callout_pruned_before_its_compose_mounts_without_raising[hidden|visible]` and `test_recovery_callout_state_pushed_before_compose_shows_once_mounted`. On base `647f3e6484` with only the header fixed, all three fail with `NoMatches: No nodes match '#workbench-recovery-title'`; with the guard the file passes 6 of 6, and 60 of 60 over 10 repeats at `-n 2`; `test_workbench_widgets.py` passes (24 in total with the new file). Had the header's early return recorded the state, its pre-compose test's text assertions would still pass (its `compose()` uses `self.state`), but its class assertions catch it, because `compose()` never sets the status, density or empty-subtitle classes and the `on_mount` sync would be skipped as equal (checked by mutation: `has_class("status-running")` fails); its docstring says so.

Same shape, left alone on purpose: `WorkbenchPane.sync_state`, `StateBlock.sync_state` and `WorkbenchFrame._sync_panes`. `WorkbenchFrame` (which composes them) is never instantiated in production, so they are test-only paths.

Residual, not in scope here (found in the PR #4112 review, follow-up task being filed): `TraceCallRecoveryCallout` (`UI/Console_Modules/provider_continuation_recovery.py`, `on_mount` -> `sync_recovery` -> `query_one("#console-trace-title")`) has the same unguarded shape. Mounted then removed before its Compose, it raised `NoMatches '#console-trace-title'` in 3 of 3 probe runs. It is composed in the Console transcript region at startup and on every region swap, so it is the likely next name for this flake.
<!-- SECTION:NOTES:END -->
