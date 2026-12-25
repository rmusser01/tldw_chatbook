---
id: TASK-49280
title: "Create backup fails with scope_changed when a data file is saved during its file check"
status: Done
assignee:
- '@claude'
created_date: 2026-12-25 21:20
labels:
- backup-recovery
- follow-up
priority: medium
references:
- tldw_chatbook/Backup_Recovery/inventory.py
- tldw_chatbook/Utils/atomic_file_ops.py
- tldw_chatbook/Scheduling/scheduler_heartbeat.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The scheduler saves `scheduler_heartbeat.json` in the profile's data folder every 30 seconds. For a moment each save leaves a temporary file, `.scheduler_heartbeat.json.<random>.tmp`, beside it. Backup discovery reports every file it does not know as unknown and unsupported, and unknown files are part of the reviewed scope. A save that lands during Create's file check therefore ends the backup with `scope_changed`, although nothing the user reviewed has changed. A save during Review makes Review report an unsupported file. If the app stops in the middle of a save, the temporary file stays and every later Review reports it.

The same happens for any other file in the data folder or the default config folder that is saved through the shared atomic-write helper.

Found on 2026-12-25 while testing PR 4078, in one failed run of `test_f9_created_archive_restores_and_opens_through_actual_controls[selected_encrypted]`. TASK-42528 and TASK-47750 are different causes of the same code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A backup reviewed before a data file's save starts can still be created while that save's temporary file is present
- [x] #2 A temporary file left by an interrupted save of a declared file is not reported by Review and does not change the reviewed scope
- [x] #3 An unrelated unknown file still appears in Review and still ends Create with scope_changed
- [x] #4 A file that only resembles such a temporary file (another name pattern, no declared file behind it, a folder or a link) is still reported as unknown
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add failing tests that leave a real temporary file by interrupting the real heartbeat save.
2. Match the shared helper's temporary-name pattern in `inventory.py`: discovery may not import the helper (purity pin in `test_inventory.py`), so the tests take the name from the real helper to catch drift.
3. Skip exactly those files, for declared files only, where discovery lists undeclared children.
4. Run the discovery and capture tests, Ruff and the preflight script.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Backup discovery now skips the temporary file of an unfinished atomic save. The only product change is `_is_atomic_temporary` in `Backup_Recovery/inventory.py`, used by both listing branches of `_unknown_children`, through which every undeclared child of the data folder and the default config folder passes.

- **What is skipped.** The name must be `.<name>.<8 characters from a-z, 0-9 and _>.tmp`, the pattern of `Utils/atomic_file_ops.py`; `<name>` must be a declared path in the same folder; and both must be regular files or already gone. Gone covers a save that finished between the listing and the check, and a file's first save. Everything else stays unknown and in scope.
- **Skipped, not listed as excluded.** An `intentionally_excluded` row is part of the scope digest too, so listing the file would have kept the bug.
- **Files left by a crash** are skipped as well. The declared file still holds the last complete save, and that is what the backup copies. Nothing deletes the leftover, because another running copy of the app could still be writing it.
- **Other files.** The rule covers every declared file saved through the helper, and `mcp_permissions.json`, whose own writer uses the same name pattern. Files in owned subfolders do not pass through `_unknown_children`.
- **The pattern is repeated, not imported.** Discovery may import only a pinned list of `Utils` modules. The tests take the name from the real helper, so a change there fails them.
- **Not covered.** On macOS and Linux `Utils/private_paths.py` uses a different pattern (16 hexadecimal characters) for `config.toml`, `runtime_policy.json` and others, and some stores use `<name>.tmp`. A save of one of those during the check can still end in `scope_changed`; how often they are saved was not checked. Several files saved through the shared helper have no backup owner at all, for example `emergency_stop.json`, `console_agent_tool_costs.json`, `models_dev_catalog.json` and the two launch-profile files: they are reported as unknown with or without a temporary file.

Verified on dev 4588596edd (2026-12-25). Before the fix, both heartbeat cases in `test_capture_service.py` failed at Create with `scope_changed`, and all three helper cases in `test_inventory.py` failed.

Files: `tldw_chatbook/Backup_Recovery/inventory.py`, `Tests/Backup_Recovery/test_inventory.py`, `Tests/Backup_Recovery/test_capture_service.py`, `backlog/docs/backup-recovery-owner-inventory.md`.
<!-- SECTION:NOTES:END -->
