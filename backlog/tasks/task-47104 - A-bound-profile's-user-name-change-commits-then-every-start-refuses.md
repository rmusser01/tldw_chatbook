---
id: TASK-47104
title: A bound profile's user name change commits then every start refuses
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 16:04'
updated_date: '2026-12-17 01:05'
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
- [x] #3 No path leaves a committed config that every later start refuses (scope: the data-folder keys, `[general] users_name` and `data_dir` under `[paths]` or `[Paths]`; the other managed location keys, such as `[database] *_db_path`, are TASK-47119)
- [x] #4 The base-data-dir enrolment question in the description is answered with evidence
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Decision (AC2): refuse. Evidence gathered first, on a real CLI Replace (native package, default data root):
- Reconcile by refreshing the binding (enrol the new folder) is ruled out by ADR-126's startup contract (`backlog/docs/backup-recovery-startup.md`:70-71 "Explicit mapping refresh and existing-binding replacement require a later owner protocol", :94-95 "No config edit silently remaps storage. Scope-aware binding refresh belongs to the later configuration owner work") and by `preserve_owned_binding`'s own contract ("never enroll or choose storage").
- Reconcile by leaving the binding stale (commit without advancing the fingerprint, so the next process is unbound) does not give a working start: after a real Replace, a config whose fingerprint no longer matches makes every config import refuse `replacement_identity_unverified` (`activation.replacement_data_identity` needs a current binding; config.py imports it at module level). It would also drop the Replace's later rollback (ADR-126 decision 8), which needs the same binding.
- So refusing before anything is written is the interim the contract settles. Whether an explicit rebind should exist later is an open owner decision (TASK-47120).

Steps:
1. Failing test first (child processes, isolated HOME/XDG/TLDW_CONFIG_PATH): bind a config to its user directory as a Replace does, change users_name or data_dir through the Advanced editor's writer, the raw writer and the settings writer; assert nothing is written (config, binding, `.bak`) and a fresh process still starts on the restored folder. Controls: a write that keeps the folder still saves and advances the binding.
2. Fix at the one place every app writer passes through (`config._commit_serialized_cli_config_unlocked`), plus an early check in `_replace_cli_config_serialized` so a refused editor save does not overwrite the `.bak`. The predicate lives in `config_binding`: bound selector and a changed `profile_paths.user_data_dir` selection.
3. Advanced editor: a typed refusal with copy that says what happened and what to do; draft kept.
4. Negative controls: revert the fix, show the failures, restore.
5. Answer AC4 from the real-Replace probe; preflight, ruff, ratchets; notes.

Review round 4 (PR #4249 merge-gate review):
6. Refuse a relative `data_dir` on a bound profile unless spelled as the current text spells it (its folder depends on the working directory).
7. Factor the start's association test (`verified_user_data_directory`) into one helper and use it in the save check with the binding record's roots, so a folder change the bound roots admit (an isolated restore's parent) saves; drop the `ponytail:` ceiling.
8. Run the editor's early check on the dumped text that will be written.
9. Reword the `preserve_owned_binding` docstring on ordering; update the copy and docs; negative controls for each change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Root cause.** Every app config writer ends in `config._commit_serialized_cli_config_unlocked`, which runs `config_binding.preserve_owned_binding`. For a bound profile that function advanced the binding's fingerprint to the new bytes without asking whether those bytes still select the folder the binding enrols. A Replace enrols the user directory itself (`replacement._first_user_data_root`). So a new `users_name` or `data_dir` committed, the refresh failed in `config_participants.verified_user_data_directory` (`config_directory_selection_changed`), and every later start failed there too, with the binding now matching the new file.

**Decision (AC2).** Refusing is the interim, settled by the contract; an explicit rebind is an open owner decision (TASK-47120).
- **Settled:** ADR-126's startup contract rules out a silent reconcile. `backlog/docs/backup-recovery-startup.md` lines 70-71 say "Explicit mapping refresh and existing-binding replacement require a later owner protocol". The same paragraph says "No config edit silently remaps storage", and `preserve_owned_binding` says it will "never enroll or choose storage".
- **Unbinding is not a way out.** Committing without advancing the fingerprint, so the profile falls back to unbound, does not give a working start. On a real CLI Replace, a config the binding no longer matches makes every config import refuse `replacement_identity_unverified`: `activation.replacement_data_identity`, run by `config.py` at import, needs a current binding (activation.py:654). It would also lose the Replace's later rollback (ADR-126 decision 8, lines 178-182; `activation.py`:687 and `later_rollback.py`:900 need the binding).
- **The new folder could not be created anyway.** ADR-127 (lines 37-41) puts default-root profile-directory creation under the lock in HOME, outside a Replace's roots, so it would itself be refused (`storage_scope_not_enrolled`).
- **Open:** whether to build the "later owner protocol" (a user-confirmed rebind or move), to retire the binding once the restore is accepted (which also changes the installation identity, since the activation witness supplies `CLI_APP_CLIENT_ID`), or to accept that a restored profile's folder never changes. Bindings are never removed today, and renaming through a Replace is refused too. That is TASK-47120 (`owner-decision`).

**Fix.**
- `preserve_owned_binding` already holds the binding. After its authority check (`check_authority()`) and preimage check, and before it yields the write precondition, it compares `profile_paths.user_data_dir` of the current and proposed text (`config_binding._refuse_moved_folder`). If the folder would change to one no bound root admits (round 4: the start's own test, `profile_paths.bound_folder_root`), or the text sets a new relative `data_dir`, it raises `profile_paths.DataFolderBound`, a `ValueError`, so nothing is written or published. Inside `preserve_owned_binding` a changed authority or preimage reports first, as the more specific cause; the raw replacement's early check (next bullet) runs before `preserve_owned_binding`, so for the editor routes a data-folder refusal comes before both. A pending recovery record never reaches it: admission refuses that write first (`recovery_pending`, file unchanged, probed 2026-12-14). Its public alias is `config.ConfigDataFolderBoundError`.
- `_replace_cli_config_serialized` also calls `config_binding.refuse_data_folder_change` before it writes the `.bak`, on the dumped text it will write (round 4), so a refused editor save keeps the previous backup. That is the only place the binding is read twice in one write.
- The generic writers already turn the exception into a False return, logging `phase=before_replace, error_type=DataFolderBound`. `persist_cli_config_for_shutdown` catches `ValueError`.
- Settings ▸ Advanced (copy as of round 4): "Not saved: this profile was restored from a backup, and it starts only on a data folder the restore covers. This save would select a folder outside it ([general] users_name or [paths]/[Paths] data_dir), or a relative data_dir, which depends on the folder the app is started from. The app would then refuse to start. Restore the values that select the current folder, then Save again. Draft kept." The status Static is `markup=False`.
- A write that keeps the folder saves, for example `users_name = "default user"` (the folder `default_user`), or a `data_dir` spelled with `~` or a trailing `/`.
- Rounds 1-3 compared the whole folder, a simplification marked `ponytail:` that also refused folders the bound roots admit. Review round 4 removed it: the new folder is tested against the roots.

**AC3: writers checked** (scope: the data-folder keys; the other managed locations are TASK-47119). Every write of the config file goes through `_commit_serialized_cli_config_unlocked` and therefore `preserve_owned_binding`:
- the raw editor (`replace_cli_config_snapshot`), `replace_cli_config_serialized` and `replace_cli_config`;
- the literal transaction behind `save_setting(s)_to_cli_config`, `delete_settings_from_cli_config` and theme writes;
- `replace_revisioned_settings_section_to_cli_config`, `insert_absent_cli_config_bool`, `persist_cli_config_for_shutdown` and `migrate_config_file_if_needed`;
- the encryption lifecycle (`_commit_encryption_change_unlocked`, `_restore_previous_config_unlocked`).

`_write_serialized_config_artifact_unlocked` writes only `.bak` and snapshot files. No migration touches these keys, and no UI other than the raw editor writes them. Edits made outside the app are not covered; after a Replace they lock out every start (TASK-47121).

**AC4: can `_register_publication_parents` enrol the base data dir after a Replace into a renamed profile?** No, in every route tried. The evidence is a temporary probe, not committed: a real CLI Replace from the native package at the default data root (`test_replacement_publication_scopes._REPLACE`).
- **Same name:** the bound roots are the user dir, its members, the config and the manual parent. The base data dir is not among them.
- **Renamed (`--profile-name carol`), data still mapped under the current user dir:** refused at review with `owner_relocation_unverified`.
- **Renamed, data mapped under the absent `data/carol`:** `_register_publication_parents` refused with `replacement_destination_parent_required` (replacement.py:1484). The nearest existing ancestor is the base data dir, and it overlaps the user dir the first binding had already enrolled. Nothing was published, no pending fence remained, and the profile still started on `default_user`.
- **Not exercised:** a first binding whose current user dir holds no included items (`_first_user_data_root` returns None, replacement.py:1111-1118), as on a profile with no data yet. Then no data root is enrolled and the overlap check does not fire; by code reading, the base data dir can be registered as a `replacement.destination.*` root. That profile would then hit the HOME lock (`storage_scope_not_enrolled`) on a later rename. App writes can no longer get there, because a folder change on a bound profile is refused first.

**Evidence.**
- **The test:** `Tests/Backup_Recovery/test_config_binding_writes.py::test_bound_profile_data_folder_change_is_refused_unwritten` runs child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`, a Replace-shaped binding (config file plus user dir), and the idle-CPU wait (TASK-41117).
  - Seven routes must be refused with nothing written (config, binding, `.bak`), and a fresh process must start on the restored folder: editor name, editor `data_dir`, raw, mapping, setting name, setting `data_dir`, legacy `[Paths]`. The settings routes must also log `error_type=DataFolderBound`.
  - Four bound writes that keep the folder must save and advance the binding: editor edit, theme setting, `default user`, and `data_dir` via `~` plus a trailing `/`.
  - An unbound rename must save and start on the new folder.
- **The copy:** `Tests/UI/test_settings_raw_draft.py::test_bound_data_folder_refusal_says_why_and_what_to_do` pins it.
- **Final commit:** 27 passed (all of `test_config_binding_writes.py` plus the UI test). After review round 2 moved the check behind the authority and preimage checks, the binding-writes, companion and UI copy files ran again: 52 passed.
- **Controls, each restored afterwards:**
  - (a) Product files put back to c8bc58a247: the 7 refused routes and the UI test fail; the 5 saving cases pass.
  - (b) Early call removed: only editor name, editor `data_dir` and raw fail, all on "refused write replaced the backup".
  - (c) Fold removed: only mapping, setting name, setting `data_dir` and legacy `[Paths]` fail. Controls (b) and (c) ran again after the move, with the same results.
  - (d) The comparison made to cover the whole config (over-refusal): the 4 bound saving cases fail.
  - (e) The check run for unbound profiles too: only the unbound rename fails.
- **Wider run of the 20 files that drive these writers, on the first cut of this fix** (same check; the helper and exception class then lived in config.py): 2095 passed, 2 failed. The failures are `test_settings_configuration_hub.py::test_settings_storage_check_reports_invalid_config_path` and `::test_settings_config_path_validates_env_override`, both about an unsafe `TLDW_CONFIG_PATH`. They fail the same way with the product files at the base commit, so they predate this change.
- **The rest of `test_settings_raw_draft.py`:** its tests error in their shared `raw_profile` fixture (`raw_source_selection_changed`) before reaching any changed code, with or without this change. The new UI test does not use that fixture.

**Refused save, then Create backup (review round 3 probe).** A refused config save leaves a flag set, and this predates the branch. When the exception crosses the config operation, `config_participants.operation` (lines 507-511 and 545-550) sets `config._CONFIG_PERSISTENCE_ERROR = "config_operation_failed"`, and only the next successful publish clears it (`config._publish_runtime_config_unlocked`). This happens for every refused route: `DataFolderBound` from the editor routes, `ConfigSnapshotConflictError`, and the settings writers. The settings writers return False, but their writer is a nested guarded operation, so it sets the flag too. Probed: a refused `save_setting_to_cli_config("general", "users_name", "alice")` on a bound profile left `config_operation_failed`, and a following successful theme save cleared it back to None. `raw_participants._RawParticipant.drain` reports the config participant not ready while the flag is set. It does not block a backup:
- **Code trace:** `_RawParticipant.drain` has no production caller; only tests call participant `drain`, and `participants.require_participant_coverage` is unused in production. Create backup drains through `storage._LocalPause.drain` (`runtime_maintenance.py`: `monitor_app` loop and `_require_storage_coverage`), which never reads the flag. The only other reader is the Console projection's change detection (`config_sync._projection_inputs`), which only triggers a re-render.
- **Probe 1** (child processes, isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`, 2026-12-14): a refused `DataFolderBound` editor save on a bound profile, and a refused `ConfigSnapshotConflictError` save on an unbound one, both left the flag at `config_operation_failed`, and it stayed set after a backup attempt. That minimal profile's backup stopped at review (`review_required`) in the no-refusal control too, so it says nothing about blocking.
- **Probe 2** (the live-app harness `test_recovery_service._LIVE_BACKUP` on the native package, temporary test file not committed): a refused `ConfigSnapshotConflictError` save was made on the running app, and the flag was confirmed at `config_operation_failed`. Create backup then ran through `monitor_app`'s runtime maintenance and succeeded with a verified archive holding the captured note. The flag was still set afterwards.
- `DataFolderBound` sets the same flag value through the same operation path (probe 1), so it has the same outcome.
- No task filed. The stale flag is cosmetic as far as traced.

**After the rebase onto dev `9ce034a4ec` (2026-12-16, head `e7d13b227d`, CI-like through run.sh).** #4215 fixed the `raw_profile` fixture's dev red, so the whole of `test_settings_raw_draft.py` now runs.
- Light-job selection (9 targets, including that file and `test_config_binding_writes.py`, plus `Tests/CI`): 2594 passed, 0 failed.
- `scripts/preflight.sh` and `Tests/lint/ruff_gate.py`: both rc 0.
- Whole `Tests/Architecture`, serial: 1612 passed, 2 failed. Both failures are dev's own, fixed by #4247 (Workflows owner-inventory rows) and #4248 (UI app-lookup pin).

**Review round 4 (PR #4249 merge-gate review, 2026-12-16; fix 33b3130197).** No Critical or Important findings; every Minor and Nit is fixed.
- **Minor 1, relative `data_dir`.** It passed the check and then every start from another working directory refused, because `profile_paths.lexical_path` resolves it against the writer's working directory. Now, on a bound profile, a write whose effective `data_dir` (`[paths]`, else `[Paths]`, after `~` expansion) is relative is refused unless the current text spells it the same way (`config_binding._refuse_moved_folder`). `profile_paths.data_dir_setting` is the one lookup, also used by `data_base`. New case `relative_data_dir`: written from HOME as `.local/share/tldw_cli`, then the start runs from the repo root.
- **Minor 2, isolated profiles over-refused.** The start's association loop is now `profile_paths.bound_folder_root(roots, folder, config)`. `verified_user_data_directory` calls it with `state.companion_roots`; the save check calls it with the binding record's `roots`. Both come from the same profile row (`bootstrap._binding` returns it; `config_participants` copies its roots into `companion_roots`), so the two cannot drift. A changed folder that a bound root admits saves; one no root admits raises `DataFolderBound`. An unchanged folder is not tested, as before. The `ponytail:` comment is gone.
  - Replace is unchanged. Its roots are the user dir, its members, the config and the manual parent, so a new `users_name` or an outside `data_dir` has no admitting root, and the seven refused routes still refuse.
  - By the same test (code reading, not run), a `data_dir` nested inside a Replace's user folder is admitted at start, because the user dir is then a parent, and now saves too.
  - New case `isolated_rename` in `test_owned_config_write_preserves_only_verified_binding`, on the `_SERVICE_ISOLATED` harness. `users_name = "alice"` saves, the binding follows, and a fresh `--recovery-profile` start opens `data/alice` and creates it.
- **Nit 1.** `_replace_cli_config_serialized` now runs the early check on `dumps_cli_config(persisted)`, the exact text the commit writes. New case `editor_escape`: `users_name = "default\u001buser"` gives raw folder `default_user` but written folder `defaultx1buser`.
- **Nit 2.** The `preserve_owned_binding` docstring and the Fix bullet above now say that the authority and preimage precedence holds inside `preserve_owned_binding`, and that the editor's early check runs before it.
- **Copy and docs.** The Advanced refusal now says the save "would select a folder outside" what the restore covers, "or a relative data_dir". It keeps "The app would then refuse to start", which is now true whenever it is shown (for the relative case, a start from another working directory). `settings.md` (Advanced Config) covers Replace, isolated and relative separately. `First_Run_Setup.md` says an isolated profile can rename and its data stays in the old folder. `backup-recovery-startup.md` matches.
- **Red before the fix (head 9c2aec64c6).**
  - `editor_escape` failed on "refused write replaced the backup" (outcome `DataFolderBound`).
  - `relative_data_dir` saved.
  - `isolated_rename` failed on "installed settings write did not succeed" (logged `error_type=DataFolderBound`).
- **Negative controls on the fix, each reverted afterwards.**
  - (f) The whole-folder comparison put back in `_refuse_moved_folder`: only `isolated_rename` fails; 28 of the file's 29 tests pass.
  - (g) The relative clause off: only `relative_data_dir` fails (saved); 13 of the 14 bound-folder cases pass. With that case also expected to save, the start from the repo root refused `config_directory_selection_changed`, the reviewer's lockout.
  - (h) The early check back on the raw text: only `editor_escape` fails, on the backup; 13 of 14 pass.
- **Runs (run.sh, CI-like, `-n 4`, load 35-65).**
  - `test_config_binding_writes.py` and `Tests/UI/test_settings_raw_draft.py`: 56 passed.
  - Those two files plus 20 covering files (`test_recovery_service`, `test_replacement_publication_scopes`, the seven companion files, `test_config_participant_lifetimes`, `test_participants`, `test_gate_reads_look_now`, `test_first_replacement_binding`, `test_registered_root_removed`, `test_default_profile_selection`, `test_data_dir_posture_window`, `test_selected_owner_finish`, `test_f9_replacement_workflow`, `Tests/test_user_data_dir_posture_window`, `Tests/test_user_data_dir_memo_perf07`): 278 passed, 11 failed, all on timeouts or UI timing.
  - Re-run alone (serial), 8 of the 11 pass. The other 3 are `test_complete_cli_replacement_admits_mapped_sources[True|False]` and `test_first_binding_uses_independently_discovered_current_profile[abort]`. Paired serial runs at 9c2aec64c6 and at this head failed the same 3, identically: an asyncio `TimeoutError` at the child's line 48.
  - `ruff check --select F` on the changed files, `Tests/lint/ruff_gate.py`, `scripts/check_markup_interpolation.py`: all clean.
  - `Tests/Architecture/test_module_size_ratchet.py` (serial): 217 passed. `config.py` stays at 9,262 lines.
  - `scripts/preflight.sh`: rc 0.
  - Whole `Tests/Architecture`, serial, in two runs. The first was stopped after its 300 s timeouts in `test_persistent_diagnostic_inventory.py`; that file and the 27 after it, re-run with `--timeout=2400`, gave 478 passed, 2 skipped. The 62 files before it gave 2 failures, named by re-running the first 14 files (250 passed, 2 failed): `test_app_string_lookup_census[UI]` (pin 1309, measured 1308) and `test_backup_owner_inventory::test_every_persistence_source_symbol_has_reviewed_owner_row` (9 Workflows and audio-notification rows). These are dev's two reds noted above, fixed by #4248 and #4247, and they touch no file of this change.

**Files.**
- `tldw_chatbook/Backup_Recovery/config_binding.py` and `tldw_chatbook/Backup_Recovery/profile_paths.py`.
- `tldw_chatbook/config.py`: +9 lines, inside its 9,263-line ratchet row.
- Round 4: `tldw_chatbook/Backup_Recovery/config_participants.py` (the association loop moved to `profile_paths.bound_folder_root`).
- `tldw_chatbook/UI/Settings_Modules/settings_advanced_config.py`.
- The two tests.
- `Docs/User_Guide/settings.md` (Advanced Config) and `Docs/User_Guide/First_Run_Setup.md` (Restore a backup ▸ known problems: never edit a Replace-restored config.toml outside the app).
- `backlog/docs/backup-recovery-startup.md`.
- A lesson in `backlog/docs/lessons-testing-evidence.md`: a fixture binding said a stale fingerprint starts unbound; a real Replace refuses every start.

**Follow-ups.**
- TASK-47119: the other managed location keys (`CONFIG_LOCATION_KEYS`). A `[database] *_db_path` outside the binding saves, then the database refuses to open.
- TASK-47120: owner decision between an explicit rebind, retiring the binding once the restore is accepted, and a fixed folder.
- TASK-47121 (high): an edit outside the app to a Replace-restored config refuses every start.
<!-- SECTION:NOTES:END -->
