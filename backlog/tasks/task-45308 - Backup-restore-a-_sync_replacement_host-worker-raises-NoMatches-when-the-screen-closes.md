---
id: TASK-45308
title: 'Backup restore: a _sync_replacement_host worker raises NoMatches when the screen closes'
status: To Do
assignee: []
created_date: '2026-12-06 08:30'
labels:
  - follow-up
  - backup-recovery
dependencies: []
priority: low
references:
  - tldw_chatbook/UI/Screens/backup_restore_screen.py
  - Tests/Backup_Recovery/test_later_rollback_credential_ui.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 32 (ci stream, TASK-43760 fix round 1, 2026-12-06). The f9 later-rollback node `Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review` failed once, at load 85-107 (extra busy loops on top of other sessions), with the job's flags (`-n 4 --timeout=300`). The later child reached `later_body_complete`, then Textual raised `WorkerFailed: Worker raised exception: NoMatches("No nodes match '#backup-root-0' on BackupRestoreScreen()")` as `app.run_test()` closed, so `later_app_closed` never printed and the child exited 1. The traceback ends in `BackupRestoreScreen._sync_replacement_host` (`tldw_chatbook/UI/Screens/backup_restore_screen.py`, the `self.query_one(f"#backup-root-{index}", Input)` line). The next run of the same node at load 62-75 passed (head 1266e4f22c). The test's own waits did not time out; the failure is not a wait.

`_sync_replacement_host` queries a fixed set of widgets (`#backup-later-restart-note`, `#backup-root-{index}`, and others) with no mounted check. It is called from `_restore_requirements_ready` (which checks `is_mounted`), from the summary handler after `is_mounted` is checked, and from the form rebuild around line 2348, which runs after awaits that can span an unmount. Which call raised was not captured; the traceback printed only the method.

Why it matters: workers here use Textual's default `exit_on_error=True` (no worker in this file overrides it), so in the real app an unhandled worker exception ends the app with that error, not only a test run. The window is a screen closing while a summary or requirements update is in flight.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A restore-screen update that is in flight when the screen closes ends quietly: no `NoMatches` from `_sync_replacement_host`, whichever call site it comes from
- [ ] #2 A test closes the screen between an inspection summary being accepted and `_sync_replacement_host` running, and is shown red on `NoMatches` before the fix, green after
- [ ] #3 The f9 later-rollback node passes 3 of 3 at load 80 or more with its job's flags
<!-- AC:END -->
