---
id: TASK-44942
title: Backup review hides the cause of backup_operation_failed
status: To Do
assignee: []
created_date: '2026-12-03 21:00'
labels:
  - backup-recovery
  - diagnostics
priority: low
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Backup & Restore, Create backup ▸ Review runs `_preview_sources` (`UI/Screens/backup_restore_screen.py`). Any `OSError`, `ValueError` or `RuntimeError` it raises goes through `RecoveryService.issue_code`, which turns every code it does not recognise into the generic `backup_operation_failed`, and nothing records the original exception. The user sees "Review the selected file and local folders, then try again" with no way to learn what failed.

TASK-44900's live verification hit this. On an isolated scratch profile the Review failed this way with and without the new run-log directory present, and the cause could not be found from the app, its log or the screen.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a backup Review fails with a code the service does not recognise, the exception class and a bounded, path-free reason are recorded in the diagnostic log
- [ ] #2 No local path, credential or file content reaches that record or the screen
- [ ] #3 A test raises an unmapped error during Review and finds the recorded reason
<!-- AC:END -->
