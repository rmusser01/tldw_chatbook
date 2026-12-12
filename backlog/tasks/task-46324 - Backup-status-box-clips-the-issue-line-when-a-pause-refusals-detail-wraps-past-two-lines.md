---
id: TASK-46324
title: Backup status box clips the issue line when a pause refusal's detail wraps past two lines
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - backup-recovery
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
This applies once PR #4126 (TASK-43700) lands; dev does not have the detail line yet.

The Backup screen's status is one `Static` capped at five rows (`BackupRestoreScreen #backup-status { height: auto; max-height: 5; padding: 0 2; }`, `UI/Screens/backup_restore_screen.py:66` on origin/dev 87e7233194). `_refresh_status` (line 1992+) builds it from the state line, then any path, profile and recovery-operation lines, then one `message (code)` line per issue. PR #4126 inserts the app's refusal detail just above the issues.

At 80 columns a detail that wraps to three or more rows pushes the issue line, which carries the code, out of the box:
- #4126's stranded hands-free copy is 154 characters, three rows at about 76 columns, and the speech issue line is 83 characters, so 1 + 3 + 2 = 6 rows;
- an unsaved-work detail grows with each unsaved item named, and its issue line is 112 characters.

The clipped line is the one that says what to do and carries the code a user would report.

Source: local review of PR #4126 (TASK-43700), 2026-12-12. Close this if #4126 is abandoned, or fixes it before merge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 At 80x24, a refused Backup with the longest shipped refusal detail shows the whole issue line, code included, or lets the user scroll to it
- [ ] #2 Statuses that fit today look the same
- [ ] #3 A test at 80 columns with that detail fails on #4126's head and passes with the fix
<!-- AC:END -->
