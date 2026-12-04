---
id: TASK-43115
title: A visited screen may block backups for the rest of the session
status: To Do
assignee: []
created_date: '2026-11-30 03:10'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - backup-recovery
  - navigation
dependencies:
  - TASK-41049
priority: medium
references:
  - tldw_chatbook/Backup_Recovery/unsaved_editors.py
  - tldw_chatbook/UI/Navigation/screen_state_store.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two readings from TASK-41049's code review, neither run live:
- `_retained_editors` refuses any kept screen snapshot it has no contract for, and every screen's snapshot is kept on leaving it. Visiting Logs, Lab or Schedules may then block every backup until the app restarts.
- `ScreenStateStore.restore` keeps the entry it hands out, so a Settings draft that was left, reopened and saved may still read as unsaved until Settings is left again.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The notes say, from the running app on a scratch profile, which screens block a backup after being visited
- [ ] #2 A screen with nothing to save does not block a backup after it was visited, shown red first
- [ ] #3 A saved Settings draft no longer reads unsaved through a kept snapshot, shown red first or shown not to happen
<!-- AC:END -->
