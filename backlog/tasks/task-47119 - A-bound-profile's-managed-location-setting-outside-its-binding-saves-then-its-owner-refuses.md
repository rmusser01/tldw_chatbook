---
id: TASK-47119
title: >-
  A bound profile's managed location setting outside its binding saves, then its
  owner refuses
status: To Do
assignee: []
created_date: '2026-12-14 06:21'
updated_date: '2026-12-14 07:01'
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
- [ ] #1 For each key family above (database paths, notes sync, console workspace, model download and cache dirs, TTS voice dirs), evidence from a real child-process app start shows whether a value outside a bound profile's binding stops the start or disables only its owner
- [ ] #2 Each family that stops the start, or leaves its owner unusable with no way back in the app, is refused before anything is written, with copy that says why and what to do, or is reconciled under ADR-126; a test with a negative control pins each
- [ ] #3 The `outside_path` case in test_config_binding_writes.py is updated to match the decision
<!-- AC:END -->
