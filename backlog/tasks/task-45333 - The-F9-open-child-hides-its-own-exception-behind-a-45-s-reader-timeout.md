---
id: TASK-45333
title: The F9 open child hides its own exception behind a 45 s reader timeout
status: To Do
assignee: []
created_date: '2026-12-06 22:15'
labels:
  - follow-up
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the open child's script in `Tests/ProductionApp/test_backup_restore_end_to_end.py` raises inside `async with app.run_test(...)`, `__aexit__` can hang on a live screen. The reader then times out at 45 s with an empty log, and the backup service records only `backup_operation_failed`. That made TASK-45332 undiagnosable from CI logs and cost a Linux container session to find. The same `ready(isinstance(app.screen, X))` followed by `query_one` pattern may race elsewhere.
<!-- SECTION:DESCRIPTION:END -->

Racing sites to check (from review; no code changed for them yet):
- [ ] `Tests/Backup_Recovery/test_portrait_performance_restore.py:134-139`: the ChatScreen wait before `_start_character_context_chat`
- [ ] `Tests/Backup_Recovery/test_mcp_recovery_catalog.py:57-58` and `test_mcp_recovery_publication.py:67-68, 196-197` (a settle step narrows the window)
- [ ] `Tests/Backup_Recovery/test_mcp_recovery_controls.py:64-67`
- [ ] `Tests/Backup_Recovery/test_first_run_restore.py:55-60, 64-68`
- [ ] `Tests/Backup_Recovery/test_first_note_backup.py:93-96, 112-115`
- [ ] `Tests/ProductionApp/test_backup_restore_end_to_end.py:227` (`#backup-data-mode` right after `press('#backup-open-create')`, no wait)

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An exception in the open child's script reaches the test failure message with its traceback, instead of a reader timeout
- [ ] #2 The other `ready(isinstance(app.screen, X))` then `query_one` pairs in the child-process backup tests are checked, and any that can race wait for the queried widget
<!-- AC:END -->
