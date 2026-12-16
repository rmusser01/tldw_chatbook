---
id: TASK-47519
title: TTS helper-path cleanup replays or never retires uncertain native SQLite closes
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-15 05:40'
updated_date: '2026-12-16 03:34'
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
- [x] #3 Each changed guarantee has a negative control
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Findings 2 and 3a are fixed in the product, and their 9 nodes pass with the strict-xfail marks off. Finding 1 is not fixed: it needs the owner (below). Finding 3b is unchanged, as asked (AC #2 open). Base 56371eed0a; all runs CI-like (`RUN_NO_CONFIG_PATH=1`, through run.sh); no log counted here contains "Operation not permitted".

**Finding 2 (3998ee65ad, re-pin 691bdcfb52).** The cleanup's best-effort `PRAGMA main.wal_checkpoint(PASSIVE)` now skips on SQLITE_LOCKED as it already did on SQLITE_BUSY. A probe showed an open BLOB gives exactly `OperationalError: database table is locked`, `sqlite_errorcode` 6, so the parent close is reached and retires the BLOB (ruling98). The six BLOB nodes lose their marks and the evidence helper only they used (`_print_product_cleanup_failures`). `_blob_child` now shows what the skipped pass leaves: the committed profile is absent from the main file alone (an `immutable=1` copy) and the reopened repository reads it. An older pin of the opposite, `test_checkpoint_exception_requires_exact_busy[6]` (2026-09-07, before ADR-126), is re-pinned: LOCKED joins BUSY, IOERR and BUSY_RECOVERY (261) still refuse. It is renamed `test_checkpoint_exception_skips_only_exact_busy_or_locked`.

**Finding 3a (b389e2760b, 1bf56890a8).** When the snapshot reader's close raises under an outer backup job, the job alone keeps the reader (`_BackupNativeState.snapshot_reader`) and its file. The migration cleanup owner raised for the error carries no connection, and the path is not added as a residual cleanup path. Before, repository close retried the reader's close (`close_sqlite`). Once that retry was gone, it went on to unlink the job's file by name while the job still held the reader as uncertain (probed). The raised error keeps its shape and code, so the restore variants (3b) observe exactly what they did. The three backup-variant nodes lose their marks; the child also asserts that the job holds the reader and that the file survives repository close. An older pin of the opposite, `test_snapshot_cleanup_owner_survives_actual_repository_callers[tts.profile_snapshot-*]` (2026-09-07), is re-pinned: one close attempt, the job holding the reader, the file kept. Its candidate-owner cases are unchanged.

**Finding 1: stopped for the owner.** The suggested fix (mirror the Windows `attempted_connections` in `_ExactCurrentProfileConnection.close`) was run only as a temporary edit across the 31 files. `[False-live]` went green (XPASS strict), and 79 other nodes went red:
- 12 pin a retried live close on the helper path, all written 2026-09-07/08, before ADR-126: `test_live_open_control_retains_shared_owner_for_teardown_only_retry` (2), `test_live_open_cleanup_preserves_control_and_charged_owner` (7), `test_reused_hostile_live_signal_keeps_prior_owners_without_stale_handoff` (1), `test_rejected_actual_policy_retains_unused_handle_until_close[True-*]` (2).
- The other 67 failed with `operation_failed` (60), `restore_failed` (4), `HelperTimeoutError` (2) or `'operation_failed' == 'schema_partial'` (1). Each one read failed at its first `open()` or helper reservation: in-process owners that could no longer close kept helper admission (4 retained permits) for the rest of their xdist worker.

The question for the owner:
- ADR-125 :141-143 (user-approved): "Actual cleanup failures retain ownership for guarded retry". The 12 nodes pin that, and ADR-126's own commit (b5251e9a6e) gives `_CandidateValidationJob.close` the docstring "Retry only retained SQLite closes; uncertain fd numbers are never reused".
- ADR-126 :598, :733-735 (phase14f: native close uncertainty "cannot be healed by retrying ... a terminal repository result") and :1584. `[False-live]` and the Windows owner follow that.
- A fact for the decision, probed on this venv's Python 3.12.11: a second `close()` of a closed `sqlite3.Connection` is a no-op, and a `close()` from the wrong thread raises `ProgrammingError` and leaves the handle open and usable. A retried close of the same object therefore either closes it for the first time or does nothing; it cannot reach a reused handle, as a retried fd number can.
- (a) ADR-126 governs: mirror `attempted_connections`, and rewrite the 12 nodes to assert refusal and retention, with a hand teardown. In the app, a raised live close then holds its helper, lease and one of four retained TTS permits until exit.
- (b) ADR-125 governs for the helper path: a raised live SQLite close may be retried, guarded by revalidation; rewrite `[False-live]` and say in ADR-126 that phase14f's no-retry covers fd numbers and the Windows handles.
`[False-live]` stays strict-xfailed on its exact observation; the mark's comment names the question.

**Negative controls (AC #3).** Each was one temporary product edit, restored with `git checkout -- <file>` and proved with `git diff --quiet` ("clean" each time).
- NC-2, LOCKED no longer skipped: 7 red. Four BLOB nodes at `assert await repo._maintenance_drain(...)`, two at `DID NOT RAISE <class 'sqlite3.ProgrammingError'>`, and the matrix's `[6]`.
- NC-3a, the reader handed to the cleanup owner again, with its residual path: 5 red (3 backup variants at `await repo.close()` -> `operation_failed`; the lifecycle snapshot cases). Restore variants stay XFAIL.
- NC-3a-file, only the residual path back: 5 red at "repository close removed the uncertain reader's file" / `assert all(path.exists() ...)`.
- NC-3a-reader, the job does not keep the reader: 8 red at `assert retained.snapshot_reader is native` (restore variants FAILED, not XFAIL) and the lifecycle `job.snapshot_reader is proxies[0]`.
- NC-WAL (test side), the main-file check applied when the BLOB was already closed: the 2 `requires_actual_parent_close[*-True]` nodes red. There the checkpoint ran, so the main file has the profile; the check tells a skipped pass from a run one.

**Verification.**
| Run (-n 4) | Base 56371eed0a | Head |
|---|---|---|
| The two marked files and the two re-pinned lifecycle files | 316 passed, 13 xfailed | 325 passed, 4 xfailed |
| The 31 Tests/TTS files importing `profile_schema`/`profile_repository` | 10 failed, 1870 passed, 13 xfailed | 11 failed, 1878 passed, 4 xfailed |
- The 10 base reds are unchanged (audio_cpp sink ×2, materializer `[rejected-traversal]`, reference restore, spawned-open ×3, CRUD worker, app ownership ×2). The one extra red, `test_profile_store_lock.py::test_spawned_shared_lease_bounds_restore_before_stage_and_rebinds_open` (`'restore_failed' == 'lock_timeout'`, load ~50), passed alone. TASK-47503 recorded the same flake with the same message.
- Load: one head run of the 31 files at load 75-90 gave 200 reds (helper timeouts, then `operation_failed` in the same workers). A four-file head run at that load gave 12 (all but one in one worker); the base content of those four files gave 0 at the same load; a verbose head rerun at load ~50 gave 325 passed, 4 xfailed. These are counted as load cascades, not results.
- Tests/Architecture serially (`-p no:xdist --timeout=2400`): 2 failed, 1,612 passed, 5 skipped (the size ratchet passes at 6297). Both reds are on the base too: with this branch's product files and ratchet reverted to 56371eed0a they fail identically (`app_lookup_census` UI 1,309 against pin 1,310; owner-inventory drift on `Chatbooks/chatbook_creator.py::_NoteFileNamer.create`), as TASK-47503 recorded.
- `ruff check --select F` is clean on every changed .py file. `ruff format` adds two hunks to `profile_repository.py` (base has 9); they are left, because formatting them would raise this branch's own ratchet row.
- `Tests/lint/ruff_gate.py` exits 0, and `scripts/preflight.sh` passes ("all derived-artifact checks passed").

**Size.** `profile_repository.py` was at its ratchet row (6304). The two page validators moved to `profile_validation.py` (08ba38f952), and the row dropped to the measured 6297. No inventory symbol moved (pure validators), and no `BUNDLE_MODULES` file changed.

**Follow-ups.** None filed. The candidate job's own SQLite close retry (`_CandidateValidationJob.close`, reached through the same lifecycle test's candidate cases) is by its docstring's design; whether it stands depends on the finding 1 answer.

Files: `tldw_chatbook/TTS/profile_repository.py`, `tldw_chatbook/TTS/profile_validation.py`, `Tests/TTS/test_profile_exact_native_maintenance.py`, `Tests/TTS/test_profile_backup_snapshot_maintenance.py`, `Tests/TTS/test_profile_repository_lifecycle.py`, `Tests/TTS/test_profile_sqlite_helper_lifecycle.py`, `Tests/Architecture/test_module_size_ratchet.py`, `backlog/docs/lessons-testing-evidence.md` (one entry).
<!-- SECTION:NOTES:END -->
