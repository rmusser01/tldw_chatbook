---
id: TASK-46506
title: TTS loose-voice child fixtures are refused at import because the default data-root lock lies outside their bound profile
status: To Do
assignee: []
created_date: '2026-12-12 21:00'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while burning down TASK-46190 on 2026-12-12 (branch arch/bl-br-reds, dev 02768d14b8).

**Evidence.**
- `Tests/Backup_Recovery/test_runtime_complete_capture.py::test_known_constructor_selected_voice_root_requires_declaration` fails with `RecoveryRequired: storage_scope_not_enrolled`.
- So do all 21 nodes of `Tests/TTS/test_loose_voice_finite_operations.py`, whose `_SETUP` that test reuses.

The refusal happens while importing `tldw_chatbook.TTS.backends` (traceback: `TTS/backends/__init__` → `TTS_Backends` → `base_backends` → `Utils/tls_trust` → `config`, then `load_settings` → `get_user_data_dir` → `_resolve_user_data_dir` → `_default_data_root_lock()`):
- the data-root lock file is at `_default_base_data_dir().parents[2] / DATA_ROOT_LOCK_NAME`, under the child's HOME;
- the fixture binds a profile over `(root, default_base_data_dir(), config.parent, exports)`, which does not cover that lock path;
- so the config participant's `config_data_lock` route refuses.

The lock route, the `tls_trust` → `config` import and the fixture all predate or date from b5251e9a6e; no commit that turned the file red was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A bound profile's process can import the TTS backends: either the fixtures enroll every path their imports open (including the default data-root lock), or the product enrolls that lock for bound profiles, with the cause cited
- [ ] #2 All Tests/TTS/test_loose_voice_finite_operations.py nodes and the known-constructor capture node pass, each still proving exact-root admission for loose voices
<!-- AC:END -->
