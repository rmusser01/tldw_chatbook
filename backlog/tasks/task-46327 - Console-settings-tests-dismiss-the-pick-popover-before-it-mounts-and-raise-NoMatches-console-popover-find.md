---
id: TASK-46327
title: "Console settings tests dismiss the pick popover before it mounts and raise NoMatches #console-popover-find"
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`_pick_through_console_change` in `Tests/UI/test_console_session_settings.py` (line 1859-1885 on origin/dev 87e7233194) presses Change, polls until `app.screen` is the `ConsoleModelPopover`, and dismisses it at once. A pushed screen can be current before its `on_mount` has run. If it is dismissed in that gap, the popover's `on_mount` (`Widgets/Console/console_model_popover.py:922-930`) still runs and its `query_one("#console-popover-find", Input)` raises `NoMatches`.

Seen twice on each side (TASK-35902's branch and dev) in whole-file runs during TASK-35902's investigation, 2026-12-12. It affects `test_console_settings_are_isolated_between_native_tabs` (line 10533) and `test_console_settings_modal_result_stays_bound_to_opening_session` (line 9270).

TASK-38961 fixed the same race in the endpoint-discovery tests by waiting for `#console-popover-find` to mount. TASK-46307 tracks the general case of widgets that look up children from `on_mount` without a guard; the popover's `on_mount` has that shape too.

Source: TASK-35902 investigation, 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The helper waits until the popover is mounted (for example until `#console-popover-find` exists) before dismissing it
- [ ] #2 The two tests no longer raise `NoMatches '#console-popover-find'` in repeated whole-file runs under the load that showed it, with the counts recorded
- [ ] #3 The tests still fail if Change does not open pick mode or the pick does not land
<!-- AC:END -->
