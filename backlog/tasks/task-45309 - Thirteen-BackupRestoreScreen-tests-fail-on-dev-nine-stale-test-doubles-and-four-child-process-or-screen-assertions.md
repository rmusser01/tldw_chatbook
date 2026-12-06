---
id: TASK-45309
title: 'Thirteen BackupRestoreScreen tests fail on dev: nine stale test doubles and four child-process or screen assertions'
status: Done
assignee:
  - '@claude'
updated_date: '2026-12-06 18:05'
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

- [x] Each of the 13 nodes passes at dev, or is removed or rewritten with a stated reason where the behaviour it pins no longer exists.
- [x] Doubles in group 1 and 2 follow the real service surface, so a new service method the screen calls fails one place, not eight.
- [x] The 22 BackupRestoreScreen files show no red at dev by node id, compared against the base.
- [x] Groups 3 and 4 name their cause in the task notes (product change or test drift) before any product code changes.

## Implementation Plan

1. Re-measure the 23 test files that mount BackupRestoreScreen at the base (13 reds, matching this task).
2. Groups 1-2: derive the doubles from the real `RecoveryService`; build CLI args with the real parser; give the plan a real `Inventory`.
3. Groups 3-4: name each cause with evidence, then fix the test (no product change is needed).

## Implementation Notes

No product code changed; all 13 reds were test drift.

- **Groups 1 and 2** (`test_recovery_release_gate.py`), revised after review: the double is `_ServiceDouble`, a plain class that does NOT subclass `RecoveryService` (the first cut, a subclass with a no-op `__init__`, left every un-overridden method real, so a new screen call did real I/O). It holds the I/O-free defaults once for the surface the screen and CLI restore path read: real `issue_code`/`issue_message`, `summary` (the real key set, empty values; the CLI restore path reads `group_scope`, `profile_ids` and `data_groups` from it, so the earlier `{}` was not the real shape), `current`, `current_requirements`, `pending_operations`, `recovery_copies`, `profiles`. Any other name raises `AssertionError("RecoveryService double has no ...")` from `__getattr__`. `test_service_double_matches_real_surface` pins every public default to a `RecoveryService` member with the same parameter names, kinds and defaults. The per-test `issue_code` lambdas and `summary`/`current` overrides are gone (the real `issue_code` serves every test). The CLI test also had a stale `SimpleNamespace` args object (`args.group` missing once `--group` landed), so it now uses `launcher._parser().parse_args(["restore", ...])`. The group 2 test passed `SimpleNamespace()` as `RestorePlan.target`; it now passes a real `Inventory`.
  - Mutations (each reverted): (a) a temporary `self.service.close()` in `BackupRestoreScreen._show_mode` failed 9 tests with `RecoveryService double has no 'close'`; (b) a default `invented_name` on the double failed the surface test (`invented_name is not on RecoveryService`), and renaming `summary`'s parameter failed it too; (c) temporary `profiles()`/`pending_operations()`/`recovery_copies()` calls in `_show_mode`, with `bootstrap.default_bootstrap_root` replaced by a raising tripwire, left every screen test green; the only two tripwire hits are the two tests that build the real `RecoveryService`, red with or without the mutation.
  - Group 4's absent-store shape is already pinned after 39ecd9565c: `Tests/Backup_Recovery/test_inventory_unused_owners.py::test_installed_owner_inventory_contract` (absent `db.agent_runs` is `unused`) and `test_finite_db_retirement.py::test_app_retention_never_creates_an_absent_runs_db`. No end-to-end assertion added.
- **Group 3a** (`test_first_note_backup.py`, 2 nodes): the child pressed `tab` after the title and typed the body. Probe: focus after that Tab was `#library-note-keywords`, because the keywords input has sat on the Tab ring between title and body since 65a1437183 (#2702, 2026-09-15; task-32642 AC#3). The note saved with an empty body (live DB `''`, version 2). The test now focuses `#library-note-body` itself. Product behaviour (keywords on the Tab ring) is intended.
- **Group 3b** (`test_backup_restore_composition.py`): the fixture's config root was a plain directory root with the file under it. Probe through `resolve_destinations`: the root maps to `config_target`, so the file landed at `config/config.toml/config.toml`. `staging._config_targets` only climbs back to the parent for `synthetic` roots, as real config roots are. The fixture now sets `synthetic=True` on that root. The test also expected the stale slot layout (the slot kind is `profile_base`; config and data are made beneath it), so it now enters one base and asserts `base/config/config.toml` and `base/data`. `git log -S` shows the `profile_base` and `synthetic` code unchanged since b5251e9a6e (2026-09-16), so I cannot show a commit where this node last passed.
- **Group 4** (`test_backup_restore_end_to_end.py[encrypted_credentials]`): "No operation started" is only the screen dump the pty harness prints. The failing assertion is the bare child-script line 190 (`any(item.owner=='db.agent_runs' and item.status=='included' ...)`); the child script's line 1 is the `OPEN_CHILD=` assignment, which shifts numbering by one. Probe: `db.agent_runs` was `unused` because `agent_runs.db` did not exist. The test relied on `_perform_change_review_retention()` creating that store, which 39ecd9565c (2026-10-19, TASK-34100.16.1) removed on purpose (a created store voided a Review with `scope_changed`). The test now creates the store with `AgentRunsDB(path).close()` before the retention pass.

Evidence: red at base `d28094d420` (13 nodes, `$FU/r33b-base-reds.txt`), green after the change. Child-process nodes were run alone with `-p no:xdist` in the wrapper's scratch profile; the failures reproduced there and were fixed there, so no isolation cause exists. Lanes: `test_recovery_release_gate.py` and `test_backup_restore_end_to_end.py` run in `backup-recovery-qualification.yml`; `test_first_note_backup.py` and `test_backup_restore_composition.py` are in no named lane.
