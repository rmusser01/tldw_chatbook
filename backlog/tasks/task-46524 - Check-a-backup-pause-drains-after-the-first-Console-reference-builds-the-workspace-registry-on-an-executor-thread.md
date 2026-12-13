---
id: TASK-46524
title: Check a backup pause drains after the first Console @-reference builds the workspace registry on an executor thread
status: To Do
assignee: []
created_date: '2026-12-13 18:49'
labels:
  - backup-recovery
  - console
  - workspaces
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45910 in tests; not yet checked in the running app.

The Console reference preparation (`run_preparation_read`) uses `run_in_executor(None, …)` without `run_finite_local_worker`, so it can build the process-wide `workspace_file_roots._default_registry_instance` on a default-executor thread. In TASK-45910, that thread's `tldw_chatbook_workspaces.db` handle stayed open after the read; later reads on other executor threads left no open handle. A backup's local pause waits until no non-startup storage lease is live anywhere in the process (`storage_admission._LocalPause.drain`).

If that executor-thread handle holds a lease in a running app, a backup started after the first @-reference could never finish pausing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test builds the registry through a Console @-reference expansion on an executor thread and then starts a local pause: the pause drains, or the test names what retires the handle first
- [ ] #2 If the pause cannot drain, the handle is retired at its owner (the registry or the preparation read), with a test that fails before the change
<!-- AC:END -->
