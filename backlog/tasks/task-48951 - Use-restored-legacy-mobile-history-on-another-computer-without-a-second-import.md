---
id: TASK-48951
title: Use restored legacy mobile history on another computer without a second import
status: Done
assignee: []
created_date: 2026-12-24 21:20
updated_date: 2026-12-24 21:20
labels:
- backup
- mobile
priority: high
dependencies:
- task-48474
references:
- tldw_chatbook/Agents/recovery.py
- tldw_chatbook/Backup_Recovery/mobile_consolidation.py
- Tests/Backup_Recovery/test_legacy_mobile_backup_restore.py
- backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A backup keeps the legacy `--serve` databases unchanged, but two things go wrong once that backup is restored.

1. The run files come back in a review folder, while `runs.db` still names the folders of the original computer. When those folders are gone, the consolidation preview reports `mobile_missing_file_dependency`, so the restored history cannot be consolidated. The legacy databases must keep their old schema version and content, so the stored paths cannot be rewritten.
2. Consolidation leaves the legacy files in place, and its one-time claim is not part of a backup. A restored copy of an already consolidated profile may therefore import the same history a second time.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a restore, the consolidation preview accepts legacy history with run files when the original folders no longer exist
- [x] #2 That restored history can be consolidated, and the imported runs keep their run files
- [x] #3 The legacy databases are byte-for-byte unchanged by the preview and the consolidation
- [x] #4 A restore that did not bring back every run file is still refused
- [x] #5 A test shows whether a restored copy of a consolidated profile can import its history twice; if it can, the second import is refused with a clear reason
- [x] #6 `Docs/Backup-and-Recovery.md` describes both behaviours
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both points end to end with the real recovery service (`test_restored_legacy_mobile_consolidation.py`): restore, remove the original folders, preview, consolidate; and consolidate, back up, restore, preview again.
2. Record the design in ADR-434: use the restore's own verified plan and manifest to find the run files, and the import receipts in the canonical databases to recognise an earlier import.
3. Add the lookup and use it at the one place where legacy run files are discovered, so preview, normal backup and consolidation agree.
4. Refuse a source whose rows are already in the destination's receipts.
5. Cover the refusals with fast tests, then update `Docs/Backup-and-Recovery.md`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Restored legacy history can now be consolidated with its run files, on another computer too, and only once. The design is in ADR-434; the legacy databases are never written.

**Run files.** `mobile_restored_run_files.py` finds the folders in the restore's own verified plan and manifest. `Agents/recovery.py` uses it where legacy run files are discovered, so preview, backup and consolidation agree. An incomplete or damaged restore stays refused.

**Double import: real.** On the old code the preview of a restored copy of a consolidated profile reported no issue. With only the new check switched off, importing such a copy added the same conversation again (2 to 3 conversations, 3 to 5 messages). For this proof the names of the characters and dictionaries and the trace key in the current database were changed first; with the fixture's equal names, unrelated unique-name conflicts stop the import halfway and leave an operation to roll back. The preview now reports `mobile_source_already_imported`.

**Three more obstacles**, found by running the whole consolidation instead of only the preview:

- The rollback capture refused every isolated restore, because its citation key is excluded. It now refuses only databases that contain fingerprinted citation history.
- Storage discovery inside a consolidation could not read the profile's restore journal while the consolidation held its own. Reading another operation is now allowed; writing is not.
- After a replacement the consolidation needs 8.6 GB of its accounted read allowance, which was 4 GiB. The old code stopped there earlier, with 3.8 GB used. The limit is now 16 GiB.

**Tests.** `test_restored_legacy_mobile_consolidation.py` runs three complete scenarios (isolated restore, replacement, copy of a consolidated profile) and fast cases for the refusals. All three scenarios pass. Of 673 neighbouring backup and inventory tests, 670 pass; the other three fail the same way on the base commit: `test_cancelled_observer_does_not_retire_worker_connections_or_execution_lock`, `test_actual_public_mobile_rollback_rejects_partial_source_options`, and `test_history_custody_preserves_native_nofollow_with_real_system_alias` (needs the system temp folder).

**Limits.** Legacy or current chats with fingerprinted citation history still cannot be consolidated after an isolated restore; the refusal comes at the start, not in the preview. Local runs counted CPU time in the 30-second SQLite limit, as PR 4355 does, because the machine was busy.

**Modified or added files:** `Agents/recovery.py`; in `Backup_Recovery/`: `credentials.py`, `journal.py`, `mobile_consolidation.py`, `mobile_journal_frame.py`, `mobile_restored_run_files.py` (new), `mobile_runs_history.py`, `models.py`, `storage_mobile_consolidation.py`; their tests; `Docs/Backup-and-Recovery.md`; ADR-244 and ADR-434.
<!-- SECTION:NOTES:END -->
