---
id: TASK-48416
title: Retire the Notes connection that the Library purge lookup opens
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- recovery
- sync
- bug
priority: high
references:
- tldw_chatbook/Sync_Interop/notes_purge_sync.py
- Tests/Sync_Interop/test_manual_database_notes.py
- Tests/Backup_Recovery/test_finite_db_retirement.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A backup or restore started from the running app can end in `admission_timeout`. Shortly after the start and then every 60 seconds the app looks up the latest Library Notes purge on a pool thread. That thread keeps its Notes connection open while it is idle, and the app cannot pause for a backup or restore as long as a connection is open. This is a product bug: it fails `test_first_run_restore.py` on macOS and three tests in the Linux nightly run 51298308846. ADR required: no. Reason: the lookup uses the context manager that already exists for this purpose.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Library purge lookup leaves no worker connection behind, with and without a configured server
- [x] #2 A backup and an isolated restore started from the running app are not refused because of this lookup
- [x] #3 A test fails if the lookup keeps a connection again
- [x] #4 Closing the connection does not fail a write that is open on another connection
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Show the open connection with a test
2. Close the connection that the lookup opens with the existing helper
3. Rerun the first-run restore and the three nightly failures
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The purge lookup now closes the Notes connection it opens.

**Cause.** `for_verified_library` (since PR 4140) ran `for_library_database` with a bare `asyncio.to_thread`, at two places. `latest_library_note_purge` did the same with `offline_receipt_status` when no server is configured. The connection stayed with the idle pool thread.

**Change.** `for_library_database` and `offline_receipt_status` run inside `operation_owned_connection(db)`, which closes a connection that the call opened.

**Deviation from the usual helper.** `run_owned_db_call` was tried first and broke the lookup for a library that is linked to a server. That helper also counts one Notes operation around the whole call, and inside it the sync state store may not be opened (`operation_path_outside_scope`). `test_confirmation_rechecks_push_permission_before_freezing_any_decision` caught it.

**Other offloads.** The rest in `notes_purge_sync.py` and `server_sync_service.py` were read and left alone: they read the keyring or use a store that they close themselves.

**No checkpoint at the close.** Both use `read_only=True`, which only skips the TRUNCATE checkpoint. With that checkpoint, a lookup between the first read and the first write of another connection's transaction fails that write with `database is locked` (N-24, TASK-34000.28). The review found this in the first version. `test_library_purge_lookup_does_not_break_an_open_write` covers it.

**Related.** PR 4240 (TASK-34100.16.1.5, open) wraps the same three offloads at their callers with `run_finite_local_worker`. The two changes merge without a conflict and work together: the connection is then already closed when that wrapper looks for it.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. The new cases of `test_finite_db_retirement.py` fail on dev's code (one open Notes connection) and pass here; the whole file: 71 passed, also on Linux in CI run 51430108957. `test_linked_library_purge_lookup_keeps_no_worker_connection` (new) shows the same for a library linked to a server: red on dev, green here. `test_first_run_restore.py` passes. The three nightly failures (`test_first_note_backup.py::test_first_run_note_creation_can_capture_live_backup`, two in `Tests/ProductionApp/test_backup_restore_composition.py`) pass in a scratch copy whose only other difference is longer waits; with their own waits of 75 and 100 s, two of them ran out of time at load 110-155, no longer with `admission_timeout`. The nightly comparison ran with the first version of the fix, which closed the connection in the same way. Live, with the final version, the real app on a new scratch profile in a terminal: a full backup started from Backup & Restore several minutes after the start ended with `Archive verified`.

After the review: `test_library_purge_lookup_does_not_break_an_open_write` fails on cf8ee43f2a (`database is locked`) and passes now, for the connected and the offline lookup.
<!-- SECTION:NOTES:END -->
