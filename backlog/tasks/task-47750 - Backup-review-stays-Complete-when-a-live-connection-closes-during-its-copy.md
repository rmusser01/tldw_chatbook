---
id: TASK-47750
title: Backup review stays Complete when a live connection closes during its copy
status: Done
assignee:
  - '@claude'
created_date: '2026-12-18 08:14'
updated_date: '2026-12-18 08:14'
labels:
  - backup
  - bug
  - dev-red
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Backup review of the running app could list the ChaChaNotes database as unavailable and come back Partial ("acknowledgement required to Create") when nothing about the data had changed. It happened whenever any database connection closed while the review was copying that database, which is often at start-up and right after a refused Backup. It made TASK-43700's end-to-end test red in CI run 50221424993 (PR #4126, "Dev smoke and affected contracts"): `db.chachanotes.primary: unavailable`, with `dependency_unavailable`, `unavailable` and `undeclared_alias`. TASK-32562's Windows UAT saw the same refusal (`preview_sqlite_changed`) and could not name what changed the file.

The review copies each live SQLite main/WAL pair and refuses a copy whose files moved during it. Closing a connection runs a TRUNCATE checkpoint, which truncates an already empty WAL again: its timestamps move, but its content does not. The review read that as a change.

The diagnostic that triages Backup end-to-end reds must name such failures correctly too.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Backup review taken while the app closes a database connection (an idle close that only re-truncates an empty WAL) copies the database and does not mark it unavailable
- [x] #2 A review still refuses a database copy when a real write lands during the copy: one that grows the WAL, one checkpointed into the main file during the main file's copy, and one checkpointed while the WAL is being copied
- [x] #3 The capture-review diagnostic names an empty-WAL refusal by what really changed (size) or by no member at all, never by the WAL's timestamps
- [x] #4 Each new test fails on the code before its fix
<!-- AC:END -->

## Implementation Plan

1. Find which owner reports `unavailable` in the CI red, and under which condition.
2. Trace the app's ChaChaNotes statements against the review's copy window, then force the suspected close into the window, on the PR head and on dev.
3. Fix the review's change check at the copy layer, and keep refusing real writes.
4. Align the triage diagnostic with the same rule.
5. Tests red first, then the covering files.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.**
- `_PreviewScope.sqlite_target` (`Backup_Recovery/storage_admission.py`) compared each member's `(dev, ino, size, mtime_ns, ctime_ns)` and raised `preview_sqlite_changed` on any difference.
- `_CoreAdapter.validate` (`DB/recovery_core.py`) maps that refusal to `core_validation_unavailable`, so discovery set `db.chachanotes.primary` to `unavailable`.
- `CharactersRAGDB._close_connection_handle` runs `PRAGMA wal_checkpoint(TRUNCATE)` on every close, which moves an empty WAL's mtime and ctime. The closers include `ensure_actor_pack_recovery`, the messages FTS backfill and `base_db` invoke.

**Evidence.**
- A temporary statement trace in the live app (reverted) showed the copy's "before" WAL at 0 bytes, with its mtime equal to the last read-only close.
- An env-gated injection did a real `chachanotes_db` read plus `close_connection()` right after the copy's first stat. It reproduced CI's rows exactly:
  - on #4126's head, in both cases;
  - on dev 5de0c86294 without #4126.
- With the fix, the injected case passes in both cases.

**Fix.**
- `_PreviewScope._member_state` compares only device, inode and size for a 0-byte WAL. The main file keeps its full stat check, and so does `-journal`.
- Real writes are still refused. A WAL that gains a frame changes size. A checkpoint that moves frames writes the main file; if it lands during the WAL's copy step, the final source re-check refuses it.
- Review r1:
  - `Tests/Backup_Recovery/thread_diagnostics.py::_snapshot_change` compared the normalized empty-WAL expectation with raw opened times, so it reported every empty-WAL failure as `opened_state [mtime_ns, ctime_ns]`. It now compares device, inode and size for that form.
  - Added a WAL-step write-plus-checkpoint test.

**Red/green.**
- `test_capture_admission.py::test_preview_copies_through_an_idle_close_of_an_empty_wal`:
  - `[idle_close]` and `[wal_step_idle_close]` fail `preview_sqlite_changed` on dev's `storage_admission.py` and pass after the fix.
  - `[write]`, `[write_and_checkpoint]` and `[wal_step_write_and_checkpoint]` are refused before and after.
  - Negative control: with the final re-check disabled, only `[wal_step_write_and_checkpoint]` fails (DID NOT RAISE).
- `test_thread_diagnostics.py::test_snapshot_observer_identifies_native_changed_member_without_values`: rows `[empty_wal-opened_state]`, `[empty_wal-copied_state]` and `[empty_wal-final_state]`. All three failed before the `_snapshot_change` fix (times invented, wrong phase, non-None detail).
- On the rebased head, `test_capture_admission.py` and `test_thread_diagnostics.py` at `-n 4`: 104 passed.
- Earlier covering runs:
  - `test_native_discovery_sqlite_copies`, `test_capture_sqlite_materialization` and the files above: 173 passed;
  - wider preview-dependent Backup and Library files: 260 passed.
- #4126's e2e file with the fix: 3 of 3 runs passed at `-n 4`.

**Not changed.**
- A genuine commit that overlaps a review's copy still makes that review Partial, by design (TASK-32562 chose no retry).
- `test_backup_restore_setup_entry.py::test_restored_profiles_sync_identity_review_shows_counts_then_approves` is flaky on dev 5de0c86294 too: 5 of 6 local runs had a failure. It is unrelated.

**Files.**
- `tldw_chatbook/Backup_Recovery/storage_admission.py`
- `Tests/Backup_Recovery/test_capture_admission.py`
- `Tests/Backup_Recovery/thread_diagnostics.py`
- `Tests/Backup_Recovery/test_thread_diagnostics.py`
- `backlog/docs/lessons-testing-evidence.md`
<!-- SECTION:NOTES:END -->
