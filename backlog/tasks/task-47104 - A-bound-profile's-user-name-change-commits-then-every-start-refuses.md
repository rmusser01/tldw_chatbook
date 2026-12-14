---
id: TASK-47104
title: A bound profile's user name change commits then every start refuses
status: To Do
assignee: []
created_date: '2026-12-14 00:04'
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
- [ ] #1 A test changes users_name (and data_dir) on a bound profile through the app's config writers and fails before the fix
- [ ] #2 The app either refuses that change before anything is committed, with copy that says why and what to do, or reconciles the binding so the next start succeeds; which of the two is decided against ADR-127 and the recovery ADRs (an owner decision if they do not settle it)
- [ ] #3 No path leaves a committed config that every later start refuses
- [ ] #4 The base-data-dir enrolment question in the description is answered with evidence
<!-- AC:END -->
