---
id: TASK-45333
title: The F9 open child hides its own exception behind a 45 s reader timeout
status: To Do
assignee: []
created_date: '2026-12-06 22:40'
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

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An exception in the open child's script reaches the test failure message with its traceback, instead of a reader timeout
- [ ] #2 The other `ready(isinstance(app.screen, X))` then `query_one` pairs in the child-process backup tests are checked, and any that can race wait for the queried widget
<!-- AC:END -->
