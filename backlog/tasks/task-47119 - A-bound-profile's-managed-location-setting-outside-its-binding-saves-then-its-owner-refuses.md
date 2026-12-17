---
id: TASK-47119
title: >-
  A bound profile's managed location setting outside its binding saves, then its
  owner refuses
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 06:21'
updated_date: '2026-12-17 20:48'
labels:
  - backup-recovery
  - config
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47104. That task refuses a change of a bound profile's data folder (`[general] users_name`, `data_dir` under `[paths]` or `[Paths]`) before it is written. The other managed location keys have the same shape, and that fix does not cover them. They are the catalogue in `Backup_Recovery/config_adapter.py` `CONFIG_LOCATION_KEYS`, minus the two `data_dir` keys:
- every `[database] *_db_path` (`profile_paths.DATABASE_PATHS`);
- `notes.sync_directory` and `console.workspace_root`;
- `llm_management.model_download_dir` and `embedding_config.model_cache_dir`;
- the TTS voice directories: `CHATTERBOX_VOICE_DIR`, `KOKORO_VOICE_BLENDS_DIR`, `voice_samples_dir` and `HIGGS_VOICE_SAMPLES_DIR` under `app_tts`, `HiggsSettings`, `global_tts_settings`, the `local_*` provider tables, and the top-level key.

A profile restored with Replace is bound to the folders its config selected. The config writers (Settings ▸ Storage for the database paths, the raw editor for all of them) can still save one of these locations outside those folders, and the binding follows the write.

Reproduced for one key on 2026-12-14 at c8bc58a247 plus the TASK-47104 change, in child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`. The setup was as in `Tests/Backup_Recovery/test_config_binding_writes.py::_BOUND_FOLDER`.
- `config.save_setting_to_cli_config('database', 'chachanotes_db_path', <outside>/notes.db)` returns True.
- A fresh process then cannot open that database: `CharactersRAGDB(config.get_chachanotes_db_path(), ...)` raises `CharactersRAGDBError` caused by `storage_scope_not_enrolled`.

The other families are not reproduced. They are listed because the recovery code treats them as the same kind of managed location (`CONFIG_LOCATION_KEYS`, used by `destinations.py` and `detached_layout.py` to map and check them on restore). Whether each one stops a start, or only its owner (sync, workspace, model download, a TTS backend), is the open question.

`test_config_binding_writes.py`'s `outside_path` case pins today's behaviour for `database.media_db_path` on purpose: the write succeeds and `acquire_storage(outside)` refuses.

Not yet checked: whether a full app start (`python -m tldw_chatbook.app`) refuses or degrades for each family, and which locations the app opens at start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each key family above (database paths, notes sync, console workspace, model download and cache dirs, TTS voice dirs), evidence from a real child-process app start shows whether a value outside a bound profile's binding stops the start or disables only its owner
- [x] #2 Each family that stops the start, or leaves its owner unusable with no way back in the app, is refused before anything is written, with copy that says why and what to do, or is reconciled under ADR-126; a test with a negative control pins each
- [x] #3 The `outside_path` case in test_config_binding_writes.py pins the refusal unwritten (config bytes and binding record unchanged, the exception type, the copy), with a negative control
- [x] #4 Pins show that a `subscriptions_db_path` outside the binding is refused, a custom path inside the binding saves, an unrelated write saves while a stored database path is already outside, and the way back (outside to inside) saves and the next fresh start admits it
- [x] #5 The User Guide (Settings ▸ Data & Privacy ▸ Storage) describes the refusal and the families that only degrade
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Evidence per family, using real headless app starts (`TldwCli` with `run_test`) in child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`. The profile is bound as a Replace binds it (config file plus user dir). Each key is written outside the binding through the app's own writer (`save_setting_to_cli_config`). Record whether the start completes, whether the owner works, and whether Settings opens and reverting through the app's writer (Settings ▸ Storage's `SettingsConfigAdapter.save_sections` for database paths) restores the owner on the next start.
2. Decide per family against AC2. A family that stops the start, or leaves its owner unusable with no in-app way back, is refused by extending TASK-47104's single check in `config_binding`. One that only degrades its owner, with a working in-app way back, stays as it is, with the evidence recorded.
3. Pin the decision in `test_config_binding_writes.py`'s `outside_path` case, with a negative control.
4. Gates: binding-writes, companion and UI copy tests; the serial Architecture guards; preflight, ruff F and ruff_gate. Follow-ups from 47122.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Outcome (review round 1, 2026-12-17).** The database-path family is now refused. On a bound profile, a config write that would move any `[database]` path in `profile_paths.DATABASE_PATHS` outside the binding's enrolled storage, set a new relative one, or set a value that is not a path, is refused before anything is written (the last since review round 2). Every app writer refuses it: the settings writers (`save_setting_to_cli_config`, Settings ▸ Storage's `SettingsConfigAdapter.save_sections`) and the Advanced raw editor. The other families stay as they are: they only degrade their owner, and the app has a way back for each. Round 0 concluded that no family needed refusing; the review showed that was wrong for the database paths.

**Why the database family is refused (AC2).** Two of its keys stop the start. The review wrote each key outside the binding on a real isolated restore (`_SERVICE_ISOLATED`) and built `TldwCli()` in a fresh process. `subscriptions_db_path` and `scheduled_tasks_db_path` fail in the constructor with `RecoveryRequired('storage_scope_not_enrolled')`: `app_service_wiring.py` builds `SubscriptionsDB` (~2611) and `ScheduledTasksDB` (~2711) with no guard, and `app_entry.py` builds the app outside any handler. Every launch then dies before any UI. The other keys construct, but their owners are not opened (TASK-47122). Round 0 had sampled only four keys.
- Re-run here on 2026-12-17 at the branch head, iterating all 16 `DATABASE_PATHS` keys on the same real isolated restore (a temporary probe mode, not committed). With the new refusal, all 16 outside writes are refused. Saved as an older build saved them (the refusal patched out for that one write), only those two keys fail `TldwCli()`, with the traceback `app.py __init__` → `app_service_wiring.py:2611` → `SubscriptionsDB` → `storage_admission._scope` → `storage_scope_not_enrolled`. All 16 ways back (an explicit path inside the user folder) save, and the next `TldwCli()` constructs.
- The whole family is refused, not just the two keys. A list of two would go stale with every new database, and the other 14 owners are unusable outside the binding anyway (they degrade with no message, TASK-47122).
- A value saved by an older build still stops the start for those two keys, and so does a path inside the binding whose folder does not exist (`PrivatePathError` `unsafe_parent: missing_parent`, found by review round 2's probe). That is TASK-47540, not this task, and it is a total lockout: editing a restored profile's config.toml by hand makes it refuse every start (TASK-47121) or drop off Restored profiles, so there is no way back.

**How it refuses.**
- `config_binding._refuse_moved_storage` runs after `_refuse_moved_folder`, from both places that check already runs: `preserve_owned_binding` (every owned write) and `refuse_data_folder_change` (the raw replacement's early check, before its backup).
- The scope is the start's own. `storage_admission.binding_scope` was factored out of `_scope`: the binding's roots through `effective_roots`, then the selector. Both admission and the write check test a path against it with `_contains_capture_path`. They find that path differently, though: a start reads the value through the `config` getters (`custom_database_input`, which reads a non-string as `str(value)`), the check through `profile_paths.database_path`. They agree on an absolute string. The two kinds of value where they would not agree, a relative spelling and a non-string, are refused when changed without a scope check.
- Each key is read from the current and the proposed text as a start would read it: a non-string value as itself, a relative spelling as its spelling and resolved path, anything else as its resolved path. A key whose reading changed is refused if it is now a non-string (`not_a_path`), a relative spelling (`relative`; it resolves from the folder the app starts in, as `data_dir` in TASK-47104), or a path outside the scope (`outside`). An unchanged reading always saves, so an unrelated write still saves on a profile whose value is already outside, and so does the way back. A stored relative path respelled absolute is a changed reading, so it gets the scope check (review round 2, nit 6). A string that does not resolve (an ill-typed section, or a spelling `database_path` refuses) is not this check's business: its owner refuses it, bound or not.
- `profile_paths.StoragePathBound(ValueError)` sits beside `DataFolderBound`, exported as `config.ConfigStoragePathBoundError`. Its arguments are the setting names, never a path. `reasons` maps each to `outside`, `relative` or `not_a_path`. The profile folder is an attribute, used only in UI copy. Logs carry only `error_type=StoragePathBound` (`phase=before_replace`).
- The settings writers report every failure as False, so `config_binding.take_storage_path_refusal()` returns, once and on the writer's own thread, the refusal `preserve_owned_binding` recorded. Settings ▸ Storage's save worker takes it once before it writes, to drop any refusal an earlier write left on the reused executor thread, and again right after a False (review round 2). Each run of `preserve_owned_binding` clears the last one too. The channel lives in `config_binding`, not `config.py`, because `config.py` sits at its size budget (9263 lines; the export alias is its one new line).

**Copy.** On both surfaces: "Not saved: a backup Replace was started on this profile, or an isolated restore created it, and that keeps its databases inside the folders the restore covered. <reasons> Choose an absolute path in a folder that already exists inside this profile's folder (<user data folder>), or keep the current one, then Save again." `<reasons>` holds one sentence per reason that applied, in this order: "This save would put <names> outside them.", "This save would give <names> a relative path, which depends on the folder the app is started from.", "This save would set <names> to a value that is not a path." "A folder that already exists" is there because an inside path whose folder is missing also stops the start (TASK-47540); this task adds no existence check.
- Settings ▸ Storage names the fields by their labels ("Media DB"), sets this copy as the result line, and raises a notification. Both have markup off, and the result line now sets `markup=False`, because the folder is a path.
- The Advanced raw editor names `[database] <key>` and appends "Draft kept." Its status is already `markup=False`.
- The brief suggested "restored from a backup". The copy uses TASK-47104's wording instead, because a Replace binds before publication and an aborted Replace stays bound, so "restored" is not true of every bound profile.
- No other app surface writes a `[database]` path.

**Corrected evidence table.**

| Family (keys) | Start | Owner | In-app way back | Decision |
|---|---|---|---|---|
| Database paths (all 16 `DATABASE_PATHS` keys) | `subscriptions_db_path` and `scheduled_tasks_db_path` stop it; the other 14 complete (real isolated restore, review probe and the re-run above) | Not opened (`storage_scope_not_enrolled`) | Writing a path inside the user folder saves, and the next start opens it (all 16) | **Refused** before writing |
| `notes.sync_directory` | Completes | Not storage. Three readers, none of which admits it as storage: legacy-migration input (`notes_sync_legacy.py`); the Library pickers' fallback start folder (`library_browse_location.py:77`, task-32251), validated and opened only as a picker folder; and its presence, not its location, decides whether the Notes Sync runtime starts at boot (`app_service_wiring.py:605`, `:942`) | Not needed | Kept |
| `console.workspace_root` | Completes | No effect: user content is not storage-admitted; Console's `write_file`/`read_file` worked in the outside root | Not needed | Kept |
| `embedding_config.model_cache_dir` | Completes | Refused at use: `get_model_cache_dir()` raises `RecoveryRequired('storage_scope_not_enrolled')` | Settings has no field for it. The Advanced raw editor is the way back: re-run on 2026-12-17 on the real isolated restore, `replace_cli_config_snapshot` setting it back inside saved, and a fresh process's `get_model_cache_dir()` returned the inside folder. Round 0's way back used the API writer. | Kept |
| `llm_management.model_download_dir` | Completes | No effect: a read-only `os.walk` legacy scan; the window reads it from `app_config`, which has no `llm_management` table (predates this task) | Not needed | Kept |
| TTS voice dirs (`app_tts.CHATTERBOX_VOICE_DIR` probed) | Completes | Refused at use: building `ChatterboxTTSBackend` raises `RecoveryRequired('storage_scope_not_enrolled')` | Settings ▸ Speech's voice folder field, with a caveat (below) | Kept |

- **Round 0's method (the rows other than the database row).** On 2026-12-14 at c0154a2189, temporary probes (not committed) ran child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`. Each wrote one key outside the binding with `save_setting_to_cli_config` and started the real app headless (`TldwCli` with `run_test`) until `_ui_ready` and the boot worker gate's drain. For a family that degrades, the probe also exercised the owner, opened Settings (F4), reverted, and started again. No `App.notify` call was made during a broken start, so the user is not told why (TASK-47122).
- **Evidence base.** Except for the database row, the probes behind this table used a synthetic binding (`admission_authority(...).register` plus `bind_profile`, as `_BOUND_FOLDER`), at c0154a2189, and were not re-run. The TASK-47104 lesson ("A synthetic `bind_profile` fixture said a stale config fingerprint starts unbound…") shows such a binding can disagree with a real Replace. Those rows rest on that limit. The database row and the `model_cache_dir` way back were taken on a real isolated restore.
- **TTS caveat.** The TTS probe's binding was made by hand and added the Chatterbox voice folder as a root. `CHATTERBOX_VOICE_DIR` defaults to `~/.config/tldw_cli/chatterbox_voices` (`chatterbox.py:157-166`), in the default config folder, which is never a root (lesson TASK-42022). So on a real Replace at the default location the default voice folder may be outside the binding with no change at all, and "setting it back" to the default does not help. The way back there is a voice folder inside the profile's folder. Not probed.
- **Storage boxes.** Settings ▸ Storage has boxes for 7 of the 16 keys (`settings_storage_defaults.py:55`): `chachanotes_db_path`, `prompts_db_path`, `media_db_path`, `research_db_path`, `writing_db_path`, `library_collections_db_path` and `workspaces_db_path`. It also has `USER_DB_BASE_DIR`, which only Settings reads and which is not a storage location. The other 9 keys are reachable only through the Advanced raw editor or the API (a hand edit is no route on a restored profile: TASK-47121).
- **Count.** `DATABASE_PATHS` holds 16 keys, not the 17 the brief and review named. The 17th `[database]` path the app reads is `workflows_db_path`. It is outside the catalogue (no backup adapter; `inventory.py` declares a custom one unsupported) and opens lazily on Workflows entry, so it cannot stop the start. This refusal does not cover it (TASK-47542).

**Pins (AC3), in `test_config_binding_writes.py`'s isolated-restore test.**
- `outside_path` (`media_db_path` outside the binding) is refused unwritten by all three writers: the settings writer returns False and logs `phase=before_replace … error_type=StoragePathBound`; `config_binding.take_storage_path_refusal()` returns a `ConfigStoragePathBoundError` naming the key and the user folder; Settings ▸ Storage's writer returns False with the same refusal; and the raw editor raises it. The config bytes, the binding record and the `.bak` are unchanged. The copy names the key and the folder, and a fresh-process `START` admits the unchanged media path.
- `outside_subscriptions` (one of the two keys that stop the start), `alias_outside` (inside the user folder as spelled, through a link that resolves outside) and `relative_path` (`media.db`, written from inside the user folder) are refused the same way.
- Review round 2: `not_a_path` (`subscriptions_db_path = 5`, through the settings writer and the raw editor) and `relative_to_absolute` (an older build saved `rel_sub.db` from the user folder; from HOME, the same file spelled absolute is outside) are refused the same way. Each refused mode asserts its reason and that the copy says that reason and no other. After `relative_to_absolute`'s refusal, a fresh `START` admits the stored relative path in the config folder, because an isolated profile starts there (`isolated_restore.select_profile` changes into it).
- Review round 2, the thread-local channel: in `outside_subscriptions`, a refused write whose refusal nobody takes, then an unrelated write that fails inside the binding writer (an `OSError` from `config.atomic_private_write_text`, as `failed_write` injects), leaves `take_storage_path_refusal()` None. `Tests/UI/test_settings_configuration_hub.py::test_settings_storage_failure_never_shows_an_earlier_refusal` pins that a Storage save failing for another reason shows the generic failure even when an earlier refusal sat on the worker's thread.
- `inside_path` saves a path outside the user folder but inside the binding (the isolated destinations), and the binding follows. A following unrelated write saves, and a fresh `START` admits the new path.
- `way_back` simulates an older build that saved an outside `subscriptions_db_path`. A fresh `START` building `TldwCli()` then fails with `storage_scope_not_enrolled`, which shows the check can see a broken start. An unrelated write still saves (the unchanged outside value). The way back (an explicit path inside the user folder) saves, and the next fresh `START` admits it and constructs `TldwCli()`.
- `_START` now takes checks: a config getter whose path it admits, or `app`, which builds `TldwCli()`. Round 0's "the profile still launches" (`_launch_descriptor`, launch metadata only) is gone from the way-back claim; the fresh starts above replace it.
- The "an unrelated write on a profile whose enrolled custom database path lies outside the user dir" pin uses `inside_path`'s binding. An isolated restore remaps every database into the user folder (`destinations.py`), so no isolated restore enrolls a custom path outside it. Only a Replace of a target whose config had one would, and that was not built (about 85 s per case).
- UI copy: `Tests/UI/test_settings_raw_draft.py::test_bound_storage_path_refusal_says_why_and_what_to_do` (the raw editor's full status) and `Tests/UI/test_settings_configuration_hub.py::test_settings_storage_bound_refusal_says_why_and_what_to_do`. The second is a mounted Storage save whose writer records a refusal on its thread. It pins the result line (rendered with the folder's `[b]` kept literally), the notification (`markup=False`), and that the draft stays unsaved.

**Red first** (product files at HEAD, new tests in place).

| Pin | Before the change |
|---|---|
| `outside_path`, `outside_subscriptions`, `alias_outside` | red: "refused write claimed success" (the write saved) |
| `inside_path`, `way_back` | green, as positive controls must be. Their evidence is the over-refusal mutations below |
| `relative_path` | added after that run; red under M1 and M5 below |
| The two UI copy tests | not run at HEAD: they need the new exception type to exist. Red under M7, M8 and M9 |

**Mutations** (each applied alone, its tests run at `-n 4`, the file restored and compared byte-for-byte with the saved copy).

| Mutation | Result |
|---|---|
| M1: `_refuse_moved_storage` returns at once | `outside_path`, `outside_subscriptions`, `alias_outside`, `relative_path` red ("refused write claimed success"); 2 passed |
| M2a: the write check drops the selector from the scope | nothing red (6 passed). Only a database path equal to `config.toml` itself could tell |
| M2b: lexical containment instead of `_contains_capture_path` | `alias_outside` red ("refused write claimed success") |
| M2c: declared roots instead of `effective_roots` | nothing red (6 passed). It cannot be observed: `effective_roots` drops an absent root only when a kept parent root covers it, so the declared roots admit the same paths |
| M3: refuse every changed key, ignoring the scope | `inside_path`, `way_back` red ("installed settings write did not succeed") |
| M4: check every key, changed or not | `way_back` red ("unrelated write was refused") |
| M5: no relative-path rule | `relative_path` red ("refused write claimed success") |
| M6: the writer records no refusal for `take_storage_path_refusal` | the 4 refused modes red (refusal is None) |
| M7: Storage's worker drops the refusal | Storage copy test red (timed out waiting for "Not saved:") |
| M8: the raw editor's `ConfigStoragePathBoundError` branch removed | raw copy test red ("Save failed; draft kept…") |
| M9: Storage's result line with markup on | Storage copy test red (the folder's `[b]` vanished). It first stayed green, because the test read the raw string; it now checks the rendered text too |

**Review round 1 (#4262), findings fixed.**
1. The database family was not refused. It is now refused (above).
2. The `notes.sync_directory` row said it was read only as migration input. Rewritten with its three readers.
3. "The profile still launches" checked launch metadata only. Replaced by fresh `START`s that admit the path and build `TldwCli()`.
4. The TTS caveat was in "Not checked" only. It is now in the table notes and the User Guide.
5. The evidence base is now stated: a synthetic binding, the raw editor as `model_cache_dir`'s way back, and which keys have Storage boxes.
6. The rebase claim is corrected (below).
7. The User Guide named "the shipped value" as the way back. It now names a path inside the profile's folder.
8. The controls' hedge is replaced by the reviewer's verified messages (below).
9. The bare `acquire_storage` assertion went with the old `outside_path` body.
10. `updated_date` is set to this commit's time, and the old Gates numbers are marked as superseded.

**Review round 2 (#4262, on 77995ba08d), findings fixed.**
1. The User Guide told users to fix a start-stopping path by editing `config.toml` by hand, which locks a restored profile out (any byte change stops a Replace-bound profile's every start, TASK-47121; a hand-edited isolated profile stops opening from Restored profiles). It now says an older build's value can stop the start, that there is no in-app way back yet, and not to hand-edit; "edited by hand" is gone as a source. TASK-47540 is corrected (no hand-edit way back; a total lockout, so priority high) and TASK-47122 likewise.
2. A changed non-string value skipped the check (`database_path` raises, a start reads `str(value)`). It is now refused (`not_a_path`); the comment, this task's "cannot disagree" and the `binding_scope` docstring now say exactly what is shared.
3. An inside path whose folder does not exist stops the start (`unsafe_parent`: `missing_parent` or `missing_directory`). The copy and the User Guide ask for a folder that already exists; TASK-47540's description and AC1 now name this refusal. No existence check was added.
4. First_Run_Setup's known problems and settings.md's Advanced Config section now mention the `[database]` refusal.
5. Nits: a stored relative path respelled absolute now gets the scope check (`relative_to_absolute` pin); `workflows_db_path` is TASK-47542; the User Guide says Speech has no Kokoro voice-blends field; `StoragePathBound.reasons` and per-reason copy; M2c's rationale corrected; the notes say 16 keys, 14 of which construct.
6. Hardening: Storage's worker takes any stale refusal before it writes; pinned in the binding test and the UI test.

**Round 2 red first** (product at 77995ba08d, new tests in place).

| Pin | At 77995ba08d |
|---|---|
| `not_a_path`, `relative_to_absolute` | red: "refused write claimed success" |
| `outside_subscriptions`' stale-refusal check | green, as the reviewer found; red under R6 below. The mode then fails later, on the new `reasons` attribute |
| `relative_path` and the copy tests' per-reason assertions | red, on the new API (`reasons`, the copy's signature); the per-reason red is R4 below |
| `test_settings_storage_failure_never_shows_an_earlier_refusal` | red: timed out waiting for "Failed to save Storage defaults." |

**Round 2 mutations** (each applied alone and restored byte-for-byte).

| Mutation | Result |
|---|---|
| R1: `_refuse_moved_storage` returns at once | the 6 refused modes red ("refused write claimed success"); `inside_path` and `way_back` pass |
| R2: a non-string value skipped, as before | `not_a_path` red ("refused write claimed success") |
| R3: round 1's comparison (a relative-to-absolute respelling counts as unchanged) | `relative_to_absolute` red ("refused write claimed success") |
| R4: the copy states only the outside reason | `relative_path`, `not_a_path` and the raw-editor copy test red |
| R5: Storage's worker does not take a stale refusal before writing | the stale-refusal UI test red (the stale refusal's "Not saved:" shown; timed out waiting for the generic failure) |
| R6: `preserve_owned_binding` does not clear (the reviewer's M6b) | `outside_subscriptions` red ("a stale refusal was read as a later write's") |

**Review round 3 (#4262, on fa7f71ff04), findings fixed.** No Important findings.
1. Minor: the User Guide said a folder that does not exist yet "stops the next start". The review's probe started a real isolated restore with such a path for each of the 16 keys: only subscriptions and scheduled tasks stop the constructor; Storage's seven keys construct, their database unusable. Storage now says such a database cannot be opened; Advanced Config says so and names the two that stop the start.
2. TASK-47540 names `unsafe_parent` for the missing folder: scheduled tasks raise `missing_directory`, not `missing_parent`.
3. A value that is not a string compared as the TOML value: a stored `nan` (`nan != nan`) refused every unrelated write, and `1` to `true` or `true` to `1.0` saved as unchanged though a start reads three different relative files. `_database` now compares `str(value)`, what a start reads. New pin `test_a_value_that_is_not_a_path_compares_as_a_start_reads_it` (3 rows, direct, no child process); with the old comparison put back all 3 rows fail.
4. Advanced Config said "relative"; it now says "a new relative one" (an unchanged stored relative path saves).
5. "Drops off Restored profiles" was wrong: `RecoveryService.profiles()` lists a profile whose requirements fail as `recovery_required`. This task, TASK-47540 and TASK-47122 now say it stops opening from Restored profiles, as First_Run_Setup does.
6. Dates: `updated_date` here was local time; it and TASK-47540's and TASK-47122's are now UTC.

**Controls from round 0 (finding 8).** The reviewer verified round 0's two controls (a temporary refusal in `_refuse_moved_folder`): (A) failed "installed settings write did not succeed" and (B) "the way back was refused", each preceded by `Configuration mutation failed (phase=before_replace, …, error_type=DataFolderBound)`. Both controls have since lost their meaning: the outside write is refused by design, and the shipped-value way back has been replaced by `way_back`. The new pins' controls are M1–M9 above.

**Rebase (finding 6).** c0154a2189, where round 0's probes ran, is not an ancestor of dev. Between merge-base 1f43e1a5a6 and d7cbd948e2, 58 first-parent merges landed, touching 306 product files.
- Re-checked with `git diff c0154a2189 d7cbd948e2`: `chatterbox.py`, `loose_voice_lifetime.py`, `library_browse_location.py`, `notes_sync_legacy.py`, `destinations.py`, `settings_storage_defaults.py` and the `get_model_cache_dir`/`get_media_db_path` getters are unchanged.
- `storage_admission.py` changed only in `_CaptureScope` (a canonical source comparison), not in `_scope` or `acquire_storage`. `config.py` changed only in the raw editor's data-folder refusal, which now checks the text it writes (`dumps_cli_config(persisted)`), still before the backup.
- `app_service_wiring.py` gained calendar and note-import wiring, and the subscriptions and scheduled-tasks construction is unchanged.
- The database row was re-probed at the branch head on 2026-12-17. The other rows were not.

**Gates, review round 2** (2026-12-17, at 507c59274c, CI-like through `run.sh` with `RUN_NO_CONFIG_PATH=1`; load average 50 to 200 from other sessions throughout).
- `test_config_binding_writes.py` (all eight storage modes and the existing cases) with the UI copy tests and `Tests/UI/test_settings_raw_draft.py`: 75 passed, 1 failed (`-n 4`). The failure was `relative_to_absolute`'s own expectation: an isolated profile starts in its config folder, so the stored relative path is admitted there, not under the user folder. After fixing the expectation it passed; the gate set below runs it again.
- The gate set (the above, plus `test_bound_config_companions`, `test_first_replacement_binding`, `test_console_config_sync_lifetime`, `test_sqlite_inside_config_scope`, `test_console_projection_config_lifetime`, `test_eval_selective_retention`, `test_bootstrap_profile_config_reset`, `Tests/Docs`, `test_product_maturity_phase6_packaging_data_safety`, `Tests/Utils/test_launch_options.py`): 246 passed, 7 failed (`-n 4`).
  - 1 is `test_phase6_packaging_config_and_data_safety_source_seams_are_present` (`'>=3.12' == '>=3.11'`). Neither `pyproject.toml` nor that test differs from dev d7cbd948e2, so it comes with the base.
  - 6 are `test_first_replacement_binding` cases timing out in the fixture's live backup step (`asyncio` `TimeoutError` in `_run(..., "service", "backup", ...)`, before any binding or config write; the file's only config write is a `users_name` change, refused as `DataFolderBound`). Re-run at `-n 4` and `-n 2` under the same load, the file's cases failed the same way; run serially (`-p no:xdist`): 25 passed.
- Tests/Architecture, serially: 1614 passed, 2 failed, 5 skipped. The 2 are the known dev reds (owner inventory `studio_pending`, the protocol scan's `base_url`). The run used `--timeout=1800`: a first run at the default 300 s timed out the whole-tree inventory scans (`framework_armed_clock_inventory`, `persistent_diagnostic_inventory`) under load and was stopped.
- Tests/CI: 2469 passed, 2 skipped.
- `ruff check tldw_chatbook --select F` (as CI runs it) and the changed test files: clean. `ruff_gate.py`: RATCHET OK, 1060 findings against a baseline of 1099. Preflight (`PYTHON=python3.12`): all checks passed.

Round 1's gate numbers (170 passed; Architecture 1614/2/5; CI 2469/2) were taken before round 2's changes and are superseded. The round-0 numbers (52 and 429/1, then 37 after the rebase) were taken before this change and before the rebase.

**Follow-ups.**
- TASK-47540 (now high): the start lockout when either key is outside the binding, saved by an older build, or inside it with a missing folder.
- TASK-47122: no message for the degrade-only families.
- TASK-47542: `workflows_db_path` is a `[database]` path outside `DATABASE_PATHS` that this refusal does not cover (it degrades Workflows only).

**Files.** `Backup_Recovery/config_binding.py`, `profile_paths.py`, `storage_admission.py`; `config.py`; `UI/Screens/settings_screen.py`; `UI/Settings_Modules/settings_advanced_config.py`, `staged_save_ack.py`; `Tests/Backup_Recovery/test_config_binding_writes.py`, `Tests/UI/test_settings_raw_draft.py`, `Tests/UI/test_settings_configuration_hub.py`; `Docs/User_Guide/settings.md`, `Docs/User_Guide/First_Run_Setup.md`; `backlog/docs/lessons-testing-evidence.md`; TASK-47540, TASK-47122 and this task.
<!-- SECTION:NOTES:END -->
