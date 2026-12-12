---
id: TASK-45981
title: Watchlists daily-report banner mounts onto a screen that has already left
status: To Do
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
- [ ] #1 Leaving Watchlists while the banner's schedule read is in flight mounts nothing and raises nothing
- [ ] #2 A test holds the schedule read open, leaves the screen, releases it, and fails without the fix
<!-- AC:END -->
