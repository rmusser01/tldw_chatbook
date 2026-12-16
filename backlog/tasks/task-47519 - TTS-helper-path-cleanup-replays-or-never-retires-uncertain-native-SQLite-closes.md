---
id: TASK-47519
title: TTS helper-path cleanup replays or never retires uncertain native SQLite closes
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-15 05:40'
updated_date: '2026-12-16 00:40'
labels:
  - tts
  - db
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-47503. Thirteen retained tests in `Tests/TTS/test_profile_exact_native_maintenance.py` and `Tests/TTS/test_profile_backup_snapshot_maintenance.py` say an uncertain native SQLite close is never replayed, and is retired by its parent's actual close. On the POSIX helper path that ships, the product does otherwise in four ways. All four came with b5251e9a6e (2026-09-16), and no TTS product line has changed since, so these nodes have been red since they landed. Three of the four contradict ADR-126 (`backlog/decisions/126-complete-local-backup-and-recovery.md`) and are engineering fixes. Only 3b is a genuine owner-or-test question. Each node is strict-xfailed on its exact observation (the `_UNCERTAIN_CLOSE_DEFECT` and `_UNCERTAIN_READER_DEFECT` marks), and each child prints the specific evidence the mark requires.

**1. The live close is replayed (engineering; contradicts ADR-126).** Node: `test_exact_native_close_is_never_replayed[False-live]`.
- What happens: when `_ExactCurrentProfileConnection.close` (`profile_schema.py`) fails on `self._connection.close()` before the handle closes, `_sqlite_closed` stays False and the repository keeps the owner. The next cleanup (`repo.close()`) calls the live close again; it succeeds, so `repo.close()` does not raise. The child prints `exact live close attempt 2`.
- Why it is a defect: ADR-126 says "No uncertain close is retried" (:598, phase14c, ruling81) and "Failed/raising close is not retried, and a numeric handle alone is never cleanup authority" (:1584). Phase14b and phase14e (:550-560, :692-696) keep attempted-close state separate from positive retirement.
- Fix: mirror the Windows `_NativeExactCurrentProfileConnection` `attempted_connections` bookkeeping, so a live close that raised is never attempted again and its owner stays retained.
- Note: `[True-live]` passes only because the second cleanup's PASSIVE checkpoint fails on the already-closed handle before the close is reached.

**2. An uncertain reference BLOB is never retired (engineering; contradicts ruling98).** Nodes: `test_reference_blob_native_retirement_requires_actual_parent_close[*-False]`, `test_reference_blob_unreturned_handle_is_retired_by_original_parent[*]`, `test_reference_blob_failed_parent_keeps_native_exclusion[*-True]` (6).
- What happens: with the BLOB left open, `_worker_cleanup_owned_resources` runs `PRAGMA main.wal_checkpoint(PASSIVE)` before it closes the connection. The checkpoint raises `OperationalError: database table is locked` (SQLITE_LOCKED). Only SQLITE_BUSY is tolerated there, so the cleanup refuses and the parent is never closed. Maintenance never drains, the BLOB stays open until the process exits, and the failed-parent case is never reached. The child observes the product's own `checkpoint_once` as it leaves `_run_with_restore_progress`, and prints `product cleanup checkpoint_once: OperationalError: database table is locked`.
- Why it is a defect: ADR-126 phase14f, ruling98 (:753-755): "parent close retires returned and unreturned BLOBs after read/write close faults; failed parent close retains actual native exclusion".
- Fix, for example: tolerate SQLITE_LOCKED like SQLITE_BUSY in that best-effort checkpoint, with a durability note. A skipped PASSIVE checkpoint leaves committed frames in the WAL for the next open; it loses nothing.

**3a. An uncertain snapshot reader's close is retried (engineering; contradicts ADR-126).** Nodes, the backup variants: `test_snapshot_close_uncertainty_retains_outer_path[False-*]` and `test_repeated_cancellation_keeps_actual_snapshot_native_and_publication_work[False]` (3).
- What happens: `_worker_validate_standalone_snapshot` marks the backup native job uncertain. It also appends a `_ProfileMigrationValidationOwner` holding the same connection, and `repo.close()` then calls that owner's `close_sqlite`, which retries the reader's close. `repo.close()` raises `operation_failed`. The child prints `snapshot reader close attempt 2 from close_sqlite`.
- Why it is a defect: ADR-126 :598 and :1584, as in 1.
- Fix: retain the uncertain reader once, with its attempted state, and do not hand it to a second owner that closes it again.

**3b. A failed restore leaves the repository `unavailable` (owner-or-test question).** Nodes, the restore variants: `test_snapshot_close_uncertainty_retains_outer_path[True-*]` and `test_repeated_cancellation_keeps_actual_snapshot_native_and_publication_work[True]` (3).
- What happens: after the uncertain reader close in `restore_from`, the repository is `unavailable`, so the test's later `backup_to` is refused. The child prints `state after failed run: UNAVAILABLE`.
- The question: ADR-126 phase14e (:694-695) says "existing migration authority quarantine retains its public unavailable contract". So the product may be right and the test's expectation of a later successful backup wrong. The owner decides which.
- These nodes would also meet 3a at `repo.close()` if the later backup were allowed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Findings 1, 2 and 3a are fixed in the product as ADR-126 requires (no uncertain close retried; BLOBs retired by the actual parent close), and their nodes pass with the strict-xfail marks removed
- [ ] #2 Finding 3b has an owner decision recorded: the product changes, or the restore-variant expectation is rewritten to the public unavailable contract
- [ ] #3 Each changed guarantee has a negative control
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Baseline: the two marked files and every Tests/TTS file that imports `profile_schema` or `profile_repository` (31 files), CI-like at -n 4.
2. Finding 2 (`profile_repository._worker_cleanup_owned_resources`): the best-effort pre-close PASSIVE checkpoint tolerates SQLITE_LOCKED as it already tolerates SQLITE_BUSY, so the parent close is reached and retires the BLOB. Drop the six BLOB marks; add a test that the skipped checkpoint leaves committed frames in the WAL and the next open reads them, unless an existing node shows it.
3. Finding 3a (`profile_repository._worker_validate_standalone_snapshot`): when the outer backup job owns the reader, the job alone retains the uncertain reader; the migration cleanup owner raised for the error carries no connection, so repository close never closes it again. Keep the raised error's shape, so the restore variants (3b) observe what they do today. Drop the three backup-variant marks.
4. Finding 1 (`profile_schema._ExactCurrentProfileConnection.close`): record the live close attempt before the native close, as the Windows owner's `attempted_connections` does; a later close of an attempted, unconfirmed handle refuses with the exact cleanup error and retains the owner. Drop the `[False-live]` mark. Check first which existing tests rely on a retried live close, and stop for the owner if one is a contract rather than teardown.
5. Negative controls: revert each product fix alone, show its nodes red, restore, prove with `git diff`/`git status`.
6. Verify: the 31 files at -n 4 before/after, ruff F + `Tests/lint/ruff_gate.py`, size ratchets, Tests/Architecture serially CI-like, preflight.
<!-- SECTION:PLAN:END -->
