---
id: TASK-47530
title: Sweep stale TTS profile backup temp files left after an uncertain close
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-16 20:58'
updated_date: '2026-12-17 13:15'
labels:
  - tts
  - backup-recovery
dependencies:
  - TASK-47519
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A TTS profile backup writes its copy to a hidden temporary file in the user's chosen backup folder
(`.<backup name>.<random>.backup`, `tempfile.mkstemp` in `profile_repository.py`) and renames it into place. When a
candidate validation fails and its connection's close is uncertain, TASK-47519 keeps that file, because an uncertain
handle may still reference it. Nothing removes it later, not even after a restart. Each such failure leaves one full
copy of the TTS profile store (reference audio included, up to about 512 MiB) in the user's folder.

Owner decision (2026-12-16, TASK-47519; ADR-126 amendment "the backup temp file"): on the next backup to that folder
after a restart, when no process can still hold the handle, the app deletes the stale temp files it created. Until
then the file stays.

Out of scope: a failed restore's `<active>.pre-restore-<ts>-*.recovery.sqlite3` copy, which an uncertain close also keeps, in the profile's own folder. It shares its name with valid recovery points, so a sweep could not tell the two apart.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On macOS and Linux, after a restart, the next backup to a folder deletes the stale `.<backup name>.*.backup` temp files a previous run of the app left there (Windows: TASK-47535)
- [x] #2 A temp file that a handle in any running process may still reference is never deleted, including a second instance of the app backing up to the same folder
- [x] #3 Files the app did not create (other names, other suffixes, other apps' files, symlinks) are never deleted
- [x] #4 A sweep failure does not fail the backup; it is reported in the diagnostics without the file's full path
- [x] #5 ADR-126 records how the sweep tells its own stale temp files apart from anything else
<!-- AC:END -->

## Implementation Plan

1. Verify the primitives with probes, not memory (macOS here, Linux in the CI-like Docker image): `flock` on a directory descriptor across processes and within one process, release at process death (SIGKILL), EX->SH conversion, and whether `flock` and SQLite's `fcntl` locks on one FILE are independent.
2. Mechanism (POSIX): every backup takes a shared `flock` on the folder descriptor it already opens (`descriptors["parent"]`) before `mkstemp`, and holds it until that descriptor closes; a retained uncertain operation keeps the descriptor, so the lock lasts until its process exits. A backup that wins the folder's exclusive lock (non-blocking) first deletes stale temporaries, then converts to shared. The sweep never opens a temp file. Windows opens no folder descriptor: no lock and no sweep there (recorded).
3. Ownership guards: exact `mkstemp` shape for this backup's name (`.<name>.` + 8 chars of tempfile's alphabet + `.backup`, fullmatch), `lstat` via the held folder descriptor (regular file, one link, owned by this user), unlink through the same descriptor, no recursion, skip names any in-process raw operation still holds.
4. A sweep failure is caught, logged with the error type only (the storage-admission convention), and the backup continues.
5. New code lives in a new small module beside the repository; `profile_repository.py` stays under its size row (offset by deleting an unused helper) and the row is lowered to the new size.
6. Tests in `Tests/TTS/test_profile_backup_native_maintenance.py` through the real `backup_to`, one per AC, each shown red before the change: stale file swept; a real second process mid-backup keeps its file and publishes, then a SIGKILLed one's file is swept; an in-process retained uncertain operation keeps its file; foreign shapes/symlinks/dirs/hard links survive; a failing unlink still publishes and logs no path.
7. ADR-126 amendment (AC #5), covering suite runs, base comparison, Tests/Architecture, ruff, preflight, Linux run in Docker.

## Implementation Notes

**Status.** Done on macOS and Linux. AC #1 is left unticked, and the task In Progress, because Windows gets no sweep (see Platforms). ACs #2-#5 hold everywhere: on Windows nothing is deleted.

**Approach (ADR-126 amendment "2026-12-17 (TASK-47530)").** On POSIX, every backup takes a shared `flock` on the folder descriptor it already opens (`descriptors["parent"]`), before its `mkstemp`. It keeps the lock until that descriptor closes, and a retained uncertain record keeps the descriptor until its process exits. A backup that wins a non-blocking exclusive lock on the folder first deletes its own name's stale temp files, then converts the lock to shared. A file is deleted only when it is a direct entry, its name fully matches `.<name>.` + `[a-z0-9_]{8}` + `.backup`, and `lstat` through the held descriptor shows a regular file with one link owned by this user. The unlink goes through the same descriptor. Names that an in-process raw operation still records are skipped. A sweep error is logged as `TTS profile backup temp sweep failed; error_type=<type>` and the backup goes on.

**Why the folder and not each temp file.** The brief suggested a per-file `flock` and said `flock` and `fcntl` locks are independent on Linux and macOS. Probes showed that this is false on macOS. On macOS 26.5 (APFS, Python 3.12.11, SQLite 3.49.1), the two locks refused each other in one process, and SQLite's own write failed with "database is locked" under the process's own `flock` on the file. On Linux (Docker, Python 3.12.16) they were independent, and closing an unrelated descriptor dropped the `fcntl` lock. A folder lock touches nothing SQLite locks. It also closes the gap between `mkstemp` and a per-file lock, because the shared lock is taken before the file exists. The same probes showed, on both systems: a shared lock refuses an exclusive one from another process and from a second descriptor in the same process; it is released when its holder is SIGKILLed; `os.listdir` on the held descriptor keeps it; and an exclusive lock converts to shared. A lesson is filed in `lessons-testing-evidence.md`.

**Files.**
- New `tldw_chatbook/TTS/profile_backup_sweep.py`.
- `tldw_chatbook/TTS/profile_repository.py`: one call in `_worker_backup_to`, after the folder descriptor's identity check and before `mkstemp`, plus its import. The unused `_fsync_file` is deleted (no caller anywhere). The size row goes from 6295 to 6289 (`Tests/Architecture/test_module_size_ratchet.py`).
- `Docs/security/production-diagnostic-inventory.json`: one added warning. I read it with `--statements` before `--write`; it logs the error type only.
- `backlog/docs/backup-recovery-owner-inventory.md`: added `_sweep | os.unlink` (unsupported/tts); removed `_fsync_file | open`.
- ADR-126 amendment; lesson entry.
- Tests: 5 tests (7 nodes) at the end of `Tests/TTS/test_profile_backup_native_maintenance.py`, all through the real `backup_to`. The AC #2 test runs a real second process that runs the product's own backup: either live and stopped at its publication rename, or retained after an injected uncertain close. A runaway marker stops a holder from spawning another, every wait is bounded, and the holder is killed in `finally`.

**Red evidence (source mutations, each run through pytest and reverted).**
- M0, the call removed (dev's behaviour), turned 6 of the 7 nodes red:
  - AC #1: `assert [path for path in stale if path.exists()] == []`.
  - AC #2 `[paused|retained]`: `assert list(folder.glob(".snap.sqlite.*.backup")) == []` after the holder exited.
  - `test_sweep_spares_this_process_retained_temp_file[True]`: `assert dead.exists() is not unlocked`.
  - AC #3: `assert not stale.exists(), "the sweep ran"`.
  - AC #4: "Right contains one more item: 'TTS profile backup temp sweep failed; error_type=PermissionError'".
- Each guard has a mutation that turns its own test red:
  - M1, no shared hold: both second-process nodes and this-process `[False]`.
  - M2, no in-process name set: this-process `[True]`.
  - M3 (no regular-file check), M4 (no link-count check) and M5 (`match` for `fullmatch`): the AC #3 test.
  - M6, sweep error not caught: the AC #4 test (`backup_failed`).
  - M7, logging `str(error)`: the AC #4 test (the full path appears).
- Green: 7/7 nodes on macOS.

**Platforms.**
- macOS 26.5 arm64: everything above ran.
- Linux (Docker `tldw-chatbook-dec10-ci:local`, Python 3.12.16, SQLite 3.46.1, worktree mounted read-only, ext4 volume): the whole backup native file passed (26/26). M0 (6 red) and M1 (3 red) gave the same reds as on macOS, with the mutated module bind-mounted over the read-only tree. The container and its volumes were removed.
- Windows: not run. Backups open no folder descriptor there, so there is no lock and no sweep. The new tests skip with that reason, and the temp file stays as before.

**Runs.**
- Covering set at `-n 4` (the 42 files from the brief's grep, plus `Tests/DB/test_private_sqlite_inventory.py` and `Tests/Packaging/test_tts_profile_repository_import_closure.py`):
  - Branch: 12 failed, 2559 passed, 3 skipped.
  - Base `f407e5cae7`: 11 failed, 2553 passed, 3 skipped.
  - The same 11 fail on both. The branch's extra red, `test_profile_store_lock.py::test_spawned_shared_lease_bounds_restore_before_stage_and_rebinds_open`, is a 0.1 s restore deadline that returned `restore_failed` instead of `lock_timeout`. Restore never reaches the sweep, and the test passed alone and in three whole-file runs (100/100 each).
- `Tests/Architecture`, serial: the first run had 1 failure (the persistence producer census), fixed in the owner inventory; the census file then passed 76/76. Final full rerun, serial: 1616 passed, 5 skipped, 0 failed.
- Boot ratchets (`test_app_import_own_module_count_stays_at_the_post_diet_size`, `test_ui_ready_module_census_stays_at_the_pinned_size`) plus the import closure: 3 passed. `Tests/test_real_profile_guard.py`: 66 passed, 2 skipped.
- Lint and preflight:
  - `ruff check --select F`: the new code is clean. The test file keeps one F401 that is already on dev (`asyncio` in `_backup_descriptor_close_child`).
  - `ruff_gate.py`: OK.
  - preflight with Python 3.12: all checks passed.

**Lanes.** No PR lane runs Tests/TTS. `derived-artifacts.yml`, `tier_policy.SUBSYSTEM_TESTS` and `ui_pr_gate_census.txt` name nothing under it. On this PR the light tier runs the changed test file; after that, only nightly runs it.

**Limits** (also in the ADR):
- A temp file left for another backup name in the same folder is swept only by a later backup to that name.
- No sweep runs while any process holds the folder.
- Builds from before this change take no folder lock.
- A `-journal` beside a crashed run's temp file stays.
- `TTSProfileRepository.backup_to` has no production caller yet, so nothing in the app reaches the sweep today.
