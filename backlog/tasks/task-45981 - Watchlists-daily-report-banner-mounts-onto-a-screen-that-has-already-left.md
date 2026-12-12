---
id: TASK-45981
title: Watchlists daily-report banner mounts onto a screen that has already left
status: Done
assignee: []
created_date: '2026-12-12 07:13'
labels:
  - bug
  - watchlists
  - ui
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`WatchlistsCollectionsScreen._resolve_daily_report_banner` (5a7c1c38ba, TASK-21513) awaits `list_briefing_schedules` on a thread, then calls `self.mount(banner, ...)` without checking that the screen is still attached. If the user leaves Watchlists while the schedule read is in flight, the worker fails with `MountError` ("Can't mount widget(s) before WatchlistsCollectionsScreen ... is mounted"). Found under TASK-45973: two `Tests/UI/test_watchlists_destination_shell.py` nodes that leave the screen after 0.1 s (`test_centre_hosts_the_tab_strip`, `test_the_selected_object_block_sits_above_console_actions`) each failed once at -n 4 under load above 29 with `WorkerFailed: MountError`, and passed 3 of 3 serially. Attributed by reading; not reproduced on demand. The file joins the UI lane only after this is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Watchlists while the banner's schedule read is in flight mounts nothing and raises nothing
- [x] #2 A test holds the schedule read open, leaves the screen, releases it, and fails without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Textual's `is_attached` turns False as soon as `app._exit` is set, and `mount` raises `MountError` on a node that is not attached unless the node is already closing or pruning. Popping the screen sets pruning, so `mount` returns quietly then. The failure needs the app to be exiting: the test leaves `run_test` (or the user quits) while `list_briefing_schedules` is still on its thread, and the worker resumes before shutdown cancels it.

**Fix.** `_resolve_daily_report_banner` returns without mounting when the screen is no longer attached after the read.

**Test.** `Tests/Watchlists/test_watchlists_demo_banner.py::test_banner_resolution_after_the_screen_detached_mounts_nothing` removes the banner, makes the screen report not attached, and runs the worker body. Without the fix it fails with `MountError: Can't mount widget(s) before WatchlistsCollectionsScreen(...) is mounted`, the message TASK-45973 saw. With the fix it passes. A first draft that popped the screen passed without the fix, because `mount` returns early on a pruned screen.

**Checks.** On dev 87e7233194:
- Both banner test files at -n 4: 8 passed.
- This change's dev smoke selection, 8 targets: 77 passed.
<!-- SECTION:NOTES:END -->
