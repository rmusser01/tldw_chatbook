---
id: TASK-45309
title: 'Thirteen BackupRestoreScreen tests fail on dev: nine stale test doubles and four child-process or screen assertions'
status: To Do
assignee: []
created_date: '2026-12-06 11:00'
labels:
  - follow-up
  - backup-recovery
  - tests
dependencies: []
priority: medium
references:
  - Tests/Backup_Recovery/test_recovery_release_gate.py
  - Tests/Backup_Recovery/test_first_note_backup.py
  - Tests/ProductionApp/test_backup_restore_composition.py
  - Tests/ProductionApp/test_backup_restore_end_to_end.py
---

## Description

Thirteen tests that mount or drive `BackupRestoreScreen` fail the same way at the base (fu-r31-devcheck) and at the round-32 ci head, so they are dev reds, not regressions. No backlog task covers them (TASK-41125 covers other files). They were found while comparing the 22 BackupRestoreScreen test files by node id, run at the base with `--tb=short`, 2026-12-06.

## Evidence, grouped by first error line

1. **Doubles missing `summary`/`issue_message` (8 nodes, `test_recovery_release_gate.py`).** The screen now calls `service.summary(...)` and `service.issue_message(...)`; the file's `Service` double has neither.
   - `AttributeError: 'Service' object has no attribute 'issue_message'`: `test_ui_displays_backup_availability_separately_and_disables_create`, `test_ui_replacement_and_later_refuse_before_reading_new_passwords`, `test_ui_password_clear_preserves_only_current_worker_association[False|True]`, `test_ui_replacement_password_clear_preserves_only_current_worker_association[False|True]` (the last four also end in `WorkerFailed` and `assert 0 == 1`), and `test_ui_password_clear_preserves_current_worker_refusal_message` (`assert 'release_capability_unavailable' in 'Backup started; progress is shown at the top...'`, after the same worker error).
   - `AttributeError: 'Service' object has no attribute 'summary'`: `test_cli_replacement_refuses_before_confirmation_and_new_password`.
2. **`SimpleNamespace` used where a mapping is read (1 node).** `test_capability_wrappers_select_actual_write_and_authority_roots`: `AttributeError: 'types.SimpleNamespace' object has no attribute 'items'`.
3. **Child-process script assertions in a scratch profile (3 nodes).** The child exits 1 on an `AssertionError`: `test_first_note_backup.py::test_first_run_note_creation_can_capture_live_backup` (child line 129, `AssertionError: ('07375b6f-...', 'First note live backup', '')`, then `assert 1 == 0`); `test_first_note_backup.py::test_saved_closed_library_note_can_handoff_to_recovery` (same child-assert shape); `test_backup_restore_composition.py::test_mounted_isolated_restore_uses_reviewed_local_destination_slots` (child line 80 bare `AssertionError` after "checkpoint: isolated terminal ... succeeded", `assert 1 == 0`).
4. **Screen text mismatch (1 node).** `test_backup_restore_end_to_end.py::test_f9_created_archive_restores_and_opens_through_actual_controls[encrypted_credentials]`: `AssertionError:` followed by the rendered screen dump, which shows "No operation started" where the test expects the restore review.

## Acceptance Criteria

- [ ] Each of the 13 nodes passes at dev, or is removed or rewritten with a stated reason where the behaviour it pins no longer exists.
- [ ] Doubles in group 1 and 2 follow the real service surface, so a new service method the screen calls fails one place, not eight.
- [ ] The 22 BackupRestoreScreen files show no red at dev by node id, compared against the base.
- [ ] Groups 3 and 4 name their cause in the task notes (product change or test drift) before any product code changes.
