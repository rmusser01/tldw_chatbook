---
id: TASK-47119
title: >-
  A bound profile's managed location setting outside its binding saves, then its
  owner refuses
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 06:21'
updated_date: '2026-12-14 07:50'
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
- [x] #3 The `outside_path` case in test_config_binding_writes.py is updated to match the decision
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
**Outcome.** No family stops the start, and none leaves its owner unusable without an in-app way back, so per AC2 nothing is refused: these writes stay as they are. The `outside_path` case now pins that decision, and the missing user-facing explanation is TASK-47122. No product code changed.

**How the evidence was taken.** Temporary probe tests, not committed and kept in the session scratchpad, ran child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH` on 2026-12-14 at c0154a2189.
- The profile is bound as a Replace binds it (config file plus user dir; the Chatterbox voice dir as well where TTS was probed).
- Each key is written outside the binding through the app's writer, `save_setting_to_cli_config`, which saves and advances the binding.
- The real app then starts headless (`TldwCli` with `run_test`) until `_ui_ready` and the boot worker gate's drain.
- For the families that degrade, the probe also exercises the owner, opens Settings (F4), reverts through the app's writer (Settings ▸ Storage's `SettingsConfigAdapter.save_sections` for database paths), and starts again.
- Baseline: with no change, the start logs one `builtin_profile_seed_failed category=RecoveryRequired`. That is an artifact of the synthetic binding and appears in every case.

**Per family.**

| Family (key tried) | Start | Owner | In-app way back |
|---|---|---|---|
| Database paths (`chachanotes_db_path`, `media_db_path`, `prompts_db_path`, `dreams_db_path`) | Completes (ChatScreen) | Not opened: `chachanotes_db`, `notes_service`, `media_db`, `prompts_db` are None, logging `storage_scope_not_enrolled`. Dreams logs nothing extra at start (its owner was not exercised). | Yes: Settings opens; the Storage save restoring the shipped value succeeds and keeps the binding; the next start opens ChaChaNotes and Media (probed for both) |
| `notes.sync_directory` | Completes | No effect: a legacy key, read only as legacy-migration input (`notes_sync_legacy.py`); note writes work | Not needed |
| `console.workspace_root` | Completes | No effect: user content is not storage-admitted; Console's `write_file`/`read_file` worked in the outside root | Not needed |
| `embedding_config.model_cache_dir` | Completes | Refused at use: `get_model_cache_dir()` raises `RecoveryRequired('storage_scope_not_enrolled')` | Yes: reverting saves, and the next start's `get_model_cache_dir()` works |
| `llm_management.model_download_dir` | Completes | No effect: a read-only `os.walk` legacy scan (`InstalledView.scan_unmanaged`) raised no refusal. The window reads it from `app_config`, which carries no `llm_management` table, so the value is not even read there (predates this task) | Not needed |
| TTS voice dirs (`app_tts.CHATTERBOX_VOICE_DIR` probed; the Kokoro blends and Higgs/voice-manager sample dirs use the same admitted voice-file and private-path writers) | Completes | Refused at use: building `ChatterboxTTSBackend` raises `RecoveryRequired('storage_scope_not_enrolled')` | Yes: reverting saves, and the next start's backend builds |

No `App.notify` call was made during a broken start (recorded by wrapping `TldwCli.notify` through boot drain plus 2 s), so the user is not told why. That is TASK-47122. The User Guide (Settings ▸ Data & Privacy ▸ Storage) now explains the restriction and the way back.

**Decision and its basis.** AC2 requires refusing or reconciling only a family that stops the start or leaves its owner without an in-app way back; none does. Refusing these writes the way TASK-47104 refuses a data-folder move would also be settled by the same contract line ("No config edit silently remaps storage", `backlog/docs/backup-recovery-startup.md`), and would spare the user a broken next start. It was not done because the AC allows keeping them, and it is the coordinator's call whether to tighten it.

**Pin (AC3).** In `test_config_binding_writes.py`, `outside_path` still asserts:
- the outside `media_db_path` write saves;
- the binding follows;
- `acquire_storage(outside)` refuses with `storage_scope_not_enrolled`.

It now also asserts the way back: writing the shipped value saves, the binding follows, the profile still launches, and the profile's own media path admits.

Negative controls (a temporary refusal in `config_binding._refuse_moved_folder`, then restored):
- (A) refusing the outside write fails "installed settings write did not succeed";
- (B) refusing the way back fails "the way back was refused".

**Gates.**
- Binding-writes, companion and UI copy tests: 52 passed. The serial Tests/Architecture guards (size ratchet, layer direction, owner inventory, diagnostic inventory, profile-owned paths, undefined globals, recovery entrypoints): 429 passed, 1 skipped. Preflight passes.
- `ruff --select F`: clean. `ruff_gate.py`: RATCHET OK.
- No product module changed, so no size row moved.

**Not checked.** On a real Replace into the default config location, the default Chatterbox voice dir (`~/.config/tldw_cli/chatterbox_voices`) may sit outside the binding even with no config change, because the default config folder is never a root (lesson TASK-42022). My probe added it to the roots to model a restored voice dir.

**Rebased onto dev d7cbd948e2 (2026-12-17, after #4249 merged).** This branch was stacked on #4249's round-3 head. #4249 then had four more review rounds, all about data-folder writes (a bound profile now refuses any change of its data folder); none touches the location keys above. Only this task's two commits were replayed, and they replayed cleanly.
- `test_config_binding_writes.py`: 37 passed (`-n 4`, CI-like).
- Controls re-run against the new `_refuse_moved_folder`: (A) refusing the write whose text names the outside path, and (B) refusing the write that drops it again. Both fail the `outside_path` case; in each the child logs `DataFolderBound` before replace. The assertion text was cut from the captured output, but each control can refuse only its one write.
- The child-process probes in the table were taken at c0154a2189 and not re-run.

**Files.** `Tests/Backup_Recovery/test_config_binding_writes.py`, `Docs/User_Guide/settings.md`, this task, and TASK-47122.
<!-- SECTION:NOTES:END -->
