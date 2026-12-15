---
id: TASK-47519
title: TTS helper-path cleanup replays or never retires uncertain native SQLite closes
status: To Do
assignee: []
created_date: '2026-12-15 05:40'
labels:
  - tts
  - db
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-47503. Thirteen retained tests in `Tests/TTS/test_profile_exact_native_maintenance.py` and `Tests/TTS/test_profile_backup_snapshot_maintenance.py` state that an uncertain native SQLite close is never replayed and is retired by its parent's actual close. On the POSIX helper path that ships, the product does otherwise in three places. All three came with b5251e9a6e (2026-09-16), and no TTS product line has changed since, so these nodes have been red since they landed. Each node is strict-xfailed on the exact observation below (the `_UNCERTAIN_CLOSE_DEFECT` and `_UNCERTAIN_READER_DEFECT` marks). The owner should decide, per finding, whether the product or the test is wrong.

1. **Live close is replayed** (`test_exact_native_close_is_never_replayed[False-live]`). When `_ExactCurrentProfileConnection.close` (`profile_schema.py`) fails on `self._connection.close()` before the handle closes, `_sqlite_closed` stays False and the repository keeps the owner. The next cleanup (`repo.close()`) calls the live close again, which succeeds, so `repo.close()` does not raise. The Windows `_NativeExactCurrentProfileConnection` records `attempted_connections` and never replays. `[True-live]` passes only because the second cleanup's PASSIVE checkpoint fails on the already-closed handle before the close is reached.
2. **An uncertain reference blob is never retired** (`test_reference_blob_native_retirement_requires_actual_parent_close[*-False]`, `test_reference_blob_unreturned_handle_is_retired_by_original_parent[*]`, `test_reference_blob_failed_parent_keeps_native_exclusion[*-True]`, 6 nodes). With the blob left open, `_worker_cleanup_owned_resources` runs `PRAGMA main.wal_checkpoint(PASSIVE)` before it closes the connection. That raises `OperationalError: database table is locked` (SQLITE_LOCKED; observed in a probe, both read and write). Only SQLITE_BUSY is tolerated there, so the cleanup refuses and the connection is never closed: maintenance never drains, the blob stays open until the process exits, and the failed-parent scenario is never reached.
3. **An uncertain snapshot reader close is retried, and a failed restore makes the store unavailable** (`test_snapshot_close_uncertainty_retains_outer_path[*]`, `test_repeated_cancellation_keeps_actual_snapshot_native_and_publication_work[*]`, 6 nodes). `_worker_validate_standalone_snapshot` marks the backup native job uncertain and also appends a `_ProfileMigrationValidationOwner` holding the same connection. `repo.close()` then calls that owner's `close_sqlite`, which retries the reader's close. Backup variant: `repo.close()` raises `operation_failed`. Restore variant: the failed restore leaves the repository `unavailable`, so the test's later `backup_to` is refused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the three findings has an owner decision recorded: product fixed, or test retired with the reason
- [ ] #2 The thirteen strict-xfail marks are removed and each node passes on the helper path, or is retired with the reason recorded
- [ ] #3 Each changed guarantee has a negative control
<!-- AC:END -->
