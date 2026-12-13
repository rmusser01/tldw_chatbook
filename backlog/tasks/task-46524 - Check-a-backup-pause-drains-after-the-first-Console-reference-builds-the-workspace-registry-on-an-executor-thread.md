---
id: TASK-46524
title: Check a backup pause drains after the first Console @-reference builds the workspace registry on an executor thread
status: To Do
assignee: []
created_date: '2026-12-13 18:49'
updated_date: '2026-12-13 20:20'
labels:
  - backup-recovery
  - console
  - workspaces
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45910 in tests. The handle path below is read from code; no test or running app has shown a refused backup yet.

On desktop POSIX with a ConsoleRuntime, the Console's reference read is safe. It runs under `worker_guard(controller._agent_bridge)` (`console_ordinary_tree.py:179-180`, `console_reference_preparation.py:482-483`), and that guard's `finally` closes the WorkspaceDB handle the worker opened (`Agents/activation.py:358-363`).

The unguarded path is `console_ordinary_tree.py:89`, where `admit_ordinary_turn` returns no tree. That happens in two cases:
- on Windows, where `supports_native_process_groups()` is False (`Utils/platform_files.py:18-20`);
- for a controller without a ConsoleRuntime (`controller._hooks_v2_runtime is None`), such as the phone's (`Web_Server/mobile_service.py:769`).

On that path:
1. `ReferenceAuthority()` calls the registry factory on a default-executor thread (`console_reference_preparation.py:79`). The first call in the process builds `workspace_file_roots._default_registry_instance` there.
2. The WorkspaceDB constructor opens that thread's handle before `operation_owned_connection` is entered.
3. `_operation_owned_connection` (`DB/base_db.py` ~150-175) therefore treats the handle as borrowed and leaves it open.
4. In the desktop app, nothing retires it later. `monitor_app` (started only by the desktop app, `app_lifecycle.py:220-227`) settles producers and retires only the pausing thread's caches (`Backup_Recovery/runtime_maintenance.py:757-766`). A local pause waits until no non-startup storage lease is live anywhere in the process (`storage_admission._LocalPause.drain`).

Expected scenario, Windows desktop app only: after a first "@a.py explain" in the Console, every backup waits 30 s and refuses with `runtime_native_resources_not_settled`.

The mobile service runs in the web server process (`Web_Server/serve.py`), which starts no `monitor_app` and takes no local pause, so this scenario does not apply to it. Whether its open handle affects a backup at all (for example by holding the profile's native admission against a desktop backup's maintenance) has not been checked; AC #3 covers that.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test with a ConsoleRuntime attached and `supports_native_process_groups` patched to False sends an @-reference first, then runs `monitor_app`'s retire/drain loop, and the pause drains
- [ ] #2 If the pause cannot drain, the handle is retired at its owner (the registry factory or the reference read), with a test that fails before the change
- [ ] #3 The mobile-service case is checked: after its first @-reference, does its open handle delay or refuse a backup? The answer is recorded with the evidence, and a fix or follow-up is named if it does
<!-- AC:END -->
