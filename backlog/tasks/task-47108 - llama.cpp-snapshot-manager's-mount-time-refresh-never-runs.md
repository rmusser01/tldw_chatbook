---
id: TASK-47108
title: llama.cpp snapshot manager's mount-time refresh never runs
status: To Do
assignee: []
created_date: '2026-12-14 03:16'
labels:
  - llm-management
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Widgets/llamacpp_snapshot_manager.py` calls `request_refresh()` at the end of `on_mount` (:147). In Textual 8.2.8 `is_mounted` is still False during `on_mount`, and `request_refresh` returns early when the widget is not mounted, so the call does nothing. TASK-45983's review confirmed this with a probe. The manager therefore shows whatever the service last told it until something else refreshes it: a service notification, `_screen_reentered` (on ScreenResume, which bumps `stack_updates`), or `LLM_Management_Window._show_view` (:2340-2343). A test for AC #1 must tell the mount-time refresh apart from those two paths. This may bear on TASK-45972's refresh-counter assertions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Opening the Models screen refreshes the snapshot manager once, shown by a test that fails before the fix
- [ ] #2 The intended mount-time behaviour is stated, and no test counts a refresh that never happened
<!-- AC:END -->
