---
id: TASK-47104
title: A bound profile's user name change commits then every start refuses
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 00:04'
updated_date: '2026-12-14 06:37'
labels:
  - backup-recovery
  - config
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Replace restore, the profile is bound, and its data root is the user directory itself (`replacement._first_user_data_root`). The app's own config writers can still change that directory's selector:
- `config_binding.preserve_owned_binding` advances a bound profile's fingerprint on an app-owned write.
- Settings ▸ Advanced's raw TOML editor saves through `replace_cli_config_snapshot`, which uses the same writer.

Neither path refuses a change to `[general] users_name` (or `[paths] data_dir`).

The result, reproduced in a CI-like Linux container by TASK-47102's review:
- the write commits;
- the post-save refresh raises `ConfigPostCommitError`, caused by `RecoveryRequired('config_directory_selection_changed')`, so the user sees "saved, but refresh failed";
- the profile stays bound, and the new user directory is never created;
- every later start refuses with `config_directory_selection_changed`.

A user who restores with Replace and then renames themselves in the Advanced editor is locked out of the app.

Reproduction (two child processes, isolated HOME/XDG dirs and `TLDW_CONFIG_PATH`, as in `Tests/TTS/test_loose_voice_finite_operations.py`'s `_SETUP`):
1. Write a config with `[general] users_name="default_user"`; create `default_base_data_dir()/default_user` with one file in it.
2. Register a namespace whose roots are the config file and that user dir (`admission_authority(...).register`), then `bind_profile` the config to it.
3. Import `tldw_chatbook.config`; `get_user_data_dir()` is the bound user dir.
4. Call `config.replace_cli_config_serialized` with the same text but `users_name="alice"`. It raises `ConfigPostCommitError` (cause `config_directory_selection_changed`); the file on disk says alice; the profile is still bound; `data/alice` does not exist.
5. A fresh process importing `tldw_chatbook.config` refuses with `RecoveryRequired('config_directory_selection_changed')`.

Not yet checked: whether `replacement._register_publication_parents` can enroll the base data dir after a Replace into a renamed profile. If it can, the default-root case refuses earlier, at the ADR-127 lock in HOME (`storage_scope_not_enrolled`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test changes users_name (and data_dir) on a bound profile through the app's config writers and fails before the fix
- [x] #2 The app either refuses that change before anything is committed, with copy that says why and what to do, or reconciles the binding so the next start succeeds; which of the two is decided against ADR-127 and the recovery ADRs (an owner decision if they do not settle it)
- [x] #3 No path leaves a committed config that every later start refuses
- [x] #4 The base-data-dir enrolment question in the description is answered with evidence
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Decision (AC2): refuse. Evidence gathered first, on a real CLI Replace (native package, default data root):
- Reconcile by refreshing the binding (enrol the new folder) is ruled out by ADR-126's startup contract (`backlog/docs/backup-recovery-startup.md`:70-71 "Explicit mapping refresh and existing-binding replacement require a later owner protocol", :94-95 "No config edit silently remaps storage. Scope-aware binding refresh belongs to the later configuration owner work") and by `preserve_owned_binding`'s own contract ("never enroll or choose storage").
- Reconcile by leaving the binding stale (commit without advancing the fingerprint, so the next process is unbound) does not give a working start: after a real Replace, a config whose fingerprint no longer matches makes every config import refuse `replacement_identity_unverified` (`activation.replacement_data_identity` needs a current binding; config.py imports it at module level). It would also drop the Replace's later rollback (ADR-126 decision 8), which needs the same binding.
- So the only outcome the ADRs leave is to refuse before anything is written.

Steps:
1. Failing test first (child processes, isolated HOME/XDG/TLDW_CONFIG_PATH): bind a config to its user directory as a Replace does, change users_name or data_dir through the Advanced editor's writer, the raw writer and the settings writer; assert nothing is written (config, binding, `.bak`) and a fresh process still starts on the restored folder. Controls: a write that keeps the folder still saves and advances the binding.
2. Fix at the one place every app writer passes through (`config._commit_serialized_cli_config_unlocked`), plus an early check in `_replace_cli_config_serialized` so a refused editor save does not overwrite the `.bak`. The predicate lives in `config_binding`: bound selector and a changed `profile_paths.user_data_dir` selection.
3. Advanced editor: a typed refusal with copy that says what happened and what to do; draft kept.
4. Negative controls: revert the fix, show the failures, restore.
5. Answer AC4 from the real-Replace probe; preflight, ruff, ratchets; notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Root cause.** Every app config writer ends in `config._commit_serialized_cli_config_unlocked`, which runs `config_binding.preserve_owned_binding`. For a bound profile that advanced the binding's fingerprint to the new bytes without asking whether those bytes still select the folder the binding enrols. A Replace enrols the user directory itself (`replacement._first_user_data_root`), so a new `users_name` or `data_dir` committed, the refresh failed in `config_participants.verified_user_data_directory` (`config_directory_selection_changed`), and the next start failed there too, with the binding now matching the new file.

**Decision: refuse (AC2).** Settled by ADR-126's contract plus evidence, so no owner question:
- Refreshing the binding to enrol the new folder needs "a later owner protocol" (`backlog/docs/backup-recovery-startup.md`:70-71) and "No config edit silently remaps storage" (:94-95); `preserve_owned_binding` itself says "never enroll or choose storage".
- Committing without advancing the fingerprint (the profile falls back to unbound) does not give a working start. On a real CLI Replace, a config the binding no longer matches makes every config import refuse `replacement_identity_unverified` (`activation.replacement_data_identity`, run by `config.py` at import, needs a current binding; activation.py:654). It would also lose the Replace's later rollback (ADR-126 decision 8, lines 178-182; `activation.py`:687 and `later_rollback.py`:900 need the binding).
- ADR-127 (lines 37-41) puts default-root profile-directory creation under the lock in HOME, outside a Replace's roots, so creating the new folder would itself be refused (`storage_scope_not_enrolled`).

**Fix.**
- `config_binding.refuse_data_folder_change(selected, read_current, proposed)`: for a bound selector, raises `profile_paths.DataFolderBound` (a `ValueError`) when `profile_paths.user_data_dir` of the proposed text differs from the current one. An unbound selector returns at once, without reading the file.
- `config.py` calls it in `_commit_serialized_cli_config_unlocked` (all writers) and early in `_replace_cli_config_serialized`, so a refused editor save leaves the `.bak` alone. `config.ConfigDataFolderBoundError` is the public alias. The generic writers already turn the exception into a False return (`before_replace`); `persist_cli_config_for_shutdown` catches `ValueError`.
- Settings ▸ Advanced: "Not saved: this profile was restored from a backup and is tied to its data folder, so changing [general] users_name or [paths] data_dir would stop the app from starting. Set them back to their saved values, then Save again. Draft kept." (The status Static is `markup=False`.)
- A deliberate simplification is marked `ponytail:`. A bound profile whose roots include the base data dir and that sets an explicit `data_dir` could admit a rename (`test_bound_config_companions` creates such a folder), and this refuses it too. If that case ever matters, test the new folder against the roots, as `verified_user_data_directory` does.

**AC3, writers checked.** Every write of the config file goes through `_commit_serialized_cli_config_unlocked`: the raw editor (`replace_cli_config_snapshot`), `replace_cli_config_serialized`, `replace_cli_config`, the literal transaction behind `save_setting(s)_to_cli_config`/`delete_settings_from_cli_config`/theme writes, `replace_revisioned_settings_section_to_cli_config`, `insert_absent_cli_config_bool`, `persist_cli_config_for_shutdown`, `migrate_config_file_if_needed` and the encryption lifecycle (`_commit_encryption_change_unlocked`, `_restore_previous_config_unlocked`). `_write_serialized_config_artifact_unlocked` writes only `.bak` and snapshot files. No migration touches `users_name` or `data_dir`, and no UI other than the raw editor writes them.

**AC4: can `_register_publication_parents` enrol the base data dir after a Replace into a renamed profile?** No, in the routes tried. A temporary probe (not committed), a real CLI Replace from the native package at the default data root (`test_replacement_publication_scopes._REPLACE`), showed:
- Same name: the bound roots are the user dir, its members, the config and the manual parent; the base data dir is not among them.
- Renamed (`--profile-name carol`) with data still mapped under the current user dir: refused at review, `owner_relocation_unverified`.
- Renamed with data mapped under the absent `data/carol`: `_register_publication_parents` refused with `replacement_destination_parent_required` (replacement.py:1484). The nearest existing ancestor is the base data dir, which overlaps the user dir the first binding already enrolled. Nothing was published, no pending fence remained, and the profile still started on `default_user`.
- Not exercised: a first binding whose current user dir holds no included items (`_first_user_data_root` returns None, replacement.py:1111-1118), as on a profile with no data yet. Then no data root is enrolled, the overlap check does not fire, and by code reading the base data dir can be registered as a `replacement.destination.*` root. That profile would then hit the HOME lock (`storage_scope_not_enrolled`) on a later rename, but an app write can no longer get there: a folder change on a bound profile is refused before it is written.

**Evidence.**
- `Tests/Backup_Recovery/test_config_binding_writes.py::test_bound_profile_data_folder_change_is_refused_unwritten` runs child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`, and a Replace-shaped binding (config file plus user dir). Six writer routes (editor name, editor `data_dir`, raw, mapping, setting name, setting `data_dir`) must leave the config, the binding and `.bak` unchanged and create no folder, and a fresh process must start on the restored folder. Two controls (editor edit, theme setting) must save and advance the binding.
- `Tests/UI/test_settings_raw_draft.py::test_bound_data_folder_refusal_says_why_and_what_to_do` pins the copy.
- Base: 6 refusal routes and the UI test fail (`ConfigPostCommitError`, `RecoveryRequired`, or "refused write changed the config"); both controls pass. With the fix all 9 pass. Negative control, run on the first cut and again on the final commit (product files put back to c8bc58a247): the same 7 fail and the 2 controls pass; then restored. On the final commit those files plus `test_bound_config_companions.py`, `test_config_persistence_owner.py`, `test_config_raw_snapshot.py` and `test_config_delete_settings.py` pass: 127 passed.
- The rest of `test_config_binding_writes.py` and `test_bound_config_companions.py` pass (48 tests).
- A sweep of the 20 test files that drive these writers, run on the first cut of this fix (same check, with the helper and exception class then in config.py; they moved out to keep config.py inside its ratchet row) (config persistence/migrations/delete/raw snapshot/private bootstrap, the agent tools upgrade, the Settings hub and theme actions, the Wizards config restore and voice step, the retained-config and sibling-capture recovery files): 2095 passed, 2 failed. The two failures (`test_settings_configuration_hub.py::test_settings_storage_check_reports_invalid_config_path` and `::test_settings_config_path_validates_env_override`, both about an unsafe `TLDW_CONFIG_PATH`) fail the same way with the product files at the base commit, so they predate this change.
- The other tests in `test_settings_raw_draft.py` error in their shared `raw_profile` fixture (`raw_source_selection_changed`) before reaching any changed code; the same file is listed red on dev in TASK-47113. The new UI test does not use that fixture.
- Checks: `./scripts/preflight.sh` passed; the serial Tests/Architecture guards (module size ratchet, layer direction, backup owner inventory, persistent diagnostic inventory, profile-owned paths, undefined module globals, recovery entrypoints) pass: 429 passed, 1 skipped; `ruff check --select F` is clean on the changed files, `Tests/lint/ruff_gate.py` reports RATCHET OK, and config.py measures 9,263 lines, exactly its ratchet row, so no row changed. The repo's `/verify` live-TUI recipe was not run: it launches the app against the real `~/.config/tldw_cli` profile, which this task's safety rules forbid. The copy is pinned by the unit test above.

**Files.** `tldw_chatbook/Backup_Recovery/config_binding.py`, `tldw_chatbook/Backup_Recovery/profile_paths.py`, `tldw_chatbook/config.py` (+10 lines, inside its 9,263-line ratchet row), `tldw_chatbook/UI/Settings_Modules/settings_advanced_config.py`, the two tests, `Docs/User_Guide/settings.md`, `backlog/docs/backup-recovery-startup.md`, and a lesson in `backlog/docs/lessons-testing-evidence.md`. A fixture binding said "unbound" starts work; a real Replace said they refuse.

**Follow-up.** TASK-47119: the `[database] *_db_path` keys have the same shape. A path outside a bound profile's binding saves (True), then the database refuses to open (`storage_scope_not_enrolled`).
<!-- SECTION:NOTES:END -->
