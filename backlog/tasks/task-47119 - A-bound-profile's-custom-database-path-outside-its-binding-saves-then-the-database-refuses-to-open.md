---
id: TASK-47119
title: >-
  A bound profile's custom database path outside its binding saves, then the
  database refuses to open
status: To Do
assignee: []
created_date: '2026-12-14 06:21'
labels:
  - backup-recovery
  - config
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47104, which refuses a change of a bound profile's user data folder (`[general] users_name`, `[paths] data_dir`) before it is written. The `[database] *_db_path` keys have the same shape, and that fix does not cover them.

A profile restored with Replace is bound to the folders its config selected. Settings ▸ Storage (and the other config writers) can still save a custom database path outside those folders:
- `config.save_setting_to_cli_config('database', 'chachanotes_db_path', <outside>/notes.db)` returns True, and the binding follows the write;
- a fresh process then cannot open that database: `CharactersRAGDB(config.get_chachanotes_db_path(), ...)` raises `CharactersRAGDBError` caused by `storage_scope_not_enrolled`.

Reproduced on 2026-12-14 at c8bc58a247 plus the TASK-47104 change, in child processes with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH` (setup as in TASK-47104's `Tests/Backup_Recovery/test_config_binding_writes.py::_BOUND_FOLDER`).

`test_config_binding_writes.py`'s `outside_path` case pins today's behaviour on purpose: the write succeeds and `acquire_storage(outside)` refuses. So the open question is whether the main database refusing to open stops the app from starting. If it does, this is TASK-47104's lockout through another key.

Not yet checked: whether a full app start (`python -m tldw_chatbook.app`) refuses or degrades, and which database paths the app opens at start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Evidence (a real child-process app start) shows whether a custom database path outside a bound profile's binding stops the app from starting
- [ ] #2 If it does, the change is refused before anything is written, with copy that says why and what to do, or reconciled under ADR-126, and a test with a negative control pins it
- [ ] #3 The `outside_path` case in test_config_binding_writes.py is updated to match the decision
<!-- AC:END -->
