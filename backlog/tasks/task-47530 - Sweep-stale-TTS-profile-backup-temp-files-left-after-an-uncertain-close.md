---
id: TASK-47530
title: Sweep stale TTS profile backup temp files left after an uncertain close
status: Done
assignee:
  - '@claude'
created_date: '2026-12-16 20:58'
updated_date: '2026-12-17 15:41'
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

**Status.** Done. AC #1 was scoped to macOS and Linux and ticked in review (8b3f65c794); the Windows sweep is TASK-47535, and a journal left beside a swept temp file is TASK-47536. ACs #2-#5 hold on every platform: on Windows nothing is deleted.

**Approach (ADR-126 amendment "2026-12-17 (TASK-47530)").** On POSIX, every backup takes a shared `flock` on the folder descriptor it already opens (`descriptors["parent"]`), before its `mkstemp`. It keeps the lock until that descriptor closes, and a retained uncertain record keeps the descriptor until its process exits. A backup that wins a non-blocking exclusive lock on the folder first deletes its own name's stale temp files, then converts the lock to shared. A file is deleted only when it is a direct entry, its name fully matches `.<name>.` + `[a-z0-9_]{8}` + `.backup`, and `lstat` through the held descriptor shows a regular file with one link owned by this user. The unlink goes through the same descriptor. Names that an in-process raw operation still records are skipped. Each entry's `lstat` and `unlink` has its own `try`: `FileNotFoundError` is skipped, other errors are counted, and one warning reports them as `TTS profile backup temp sweep failed; error_type=<first type> failures=<count>`. The backup goes on. The sweep may spend a tenth of the backup's remaining time and reads the clock every 16 entries. `backup_to` refuses a destination named in the hidden temp shape of any backup name, in any letter case, so the sweep can never delete a published backup. The sweep skips the identity of the repository's active store, since any profile path is accepted; its sidecars and migration files can never match the shape (review round 3).

**Why the folder and not each temp file.** The brief suggested a per-file `flock` and said `flock` and `fcntl` locks are independent on Linux and macOS. Probes showed that this is false on macOS. On macOS 26.5 (APFS, Python 3.12.11, SQLite 3.49.1), the two locks refused each other in one process, and SQLite's own write failed with "database is locked" under the process's own `flock` on the file. On Linux (Docker, Python 3.12.16) they were independent, and closing an unrelated descriptor dropped the `fcntl` lock. A folder lock touches nothing SQLite locks. It also closes the gap between `mkstemp` and a per-file lock, because the shared lock is taken before the file exists. The same probes showed, on both systems: a shared lock refuses an exclusive one from another process and from a second descriptor in the same process; it is released when its holder is SIGKILLed; `os.listdir` and `os.scandir` on the held descriptor keep it; and an exclusive lock converts to shared. A lesson is filed in `lessons-testing-evidence.md`.

**Files.**
- New `tldw_chatbook/TTS/profile_backup_sweep.py`.
- `tldw_chatbook/TTS/profile_repository.py`: one call in `_worker_backup_to`, after the folder descriptor's identity check and before `mkstemp`, plus its import. The unused `_fsync_file` is deleted (no caller anywhere). The size row goes from 6295 to 6289 (`Tests/Architecture/test_module_size_ratchet.py`).
- `Docs/security/production-diagnostic-inventory.json`: one added warning. I read it with `--statements` before each `--write`; it logs the first error's type and a count only.
- `backlog/docs/backup-recovery-owner-inventory.md`: added `_sweep | os.unlink` (unsupported/tts); removed `_fsync_file | open`; its prose and `sqlite-private-owner-inventory.md` now name only `_fsync_directory`, used by restore.
- ADR-126 amendment; lesson entry.
- Tests: 13 tests (17 nodes) at the end of `Tests/TTS/test_profile_backup_native_maintenance.py`, all through the real `backup_to`. The AC #2 test runs a real second process that runs the product's own backup: either live and stopped at its publication rename, or retained after an injected uncertain close. A runaway marker stops a holder from spawning another, every wait is bounded, and the holder is killed in `finally`.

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

**Limits** (all in the ADR):
- Linux NFS/CIFS: a directory `flock` is local to the machine, so a second machine backing up the same name to the same share can lose its in-progress temp file; its backup fails, and nothing published is lost. macOS network mounts were not verified.
- Another program holding an exclusive `flock` on the folder makes a backup there fail at its deadline, by design.
- A file the user or another program named in exactly the hidden temp shape can still be swept. So can another app instance's store placed there under such a name; only this repository's own store is spared.
- A temp file left for another backup name in the same folder is swept only by a later backup to that name.
- No sweep runs while any process holds the folder.
- Builds from before this change take no folder lock.
- A `-journal` beside a crashed run's temp file stays.
- `TTSProfileRepository.backup_to` has no production caller yet, so nothing in the app reaches the sweep today.

**Review round 1 (2026-12-17, on 8b3f65c794).** Commits cbf61bed2e (code and tests), 5998a8dc62 (N3), 83ca84216c (ADR), 03742535be (N4) and e1d4a2c22f (comment and spacing).
- I1: `_validate_backup_destination` refuses any destination name that fully matches `_ANY_TEMP_NAME` (`\..+\.` + the sweep's own `_MKSTEMP_RANDOM` + `_TEMP_SUFFIX`, through `is_temp_name`), as `backup_failed` with no path. Before the fix, `.snap.sqlite.20261217.backup` was published and a later `backup_to(folder/"snap.sqlite")` deleted it. The ADR records the remaining limit: a file the user or another program gives that hidden shape can still be swept.
- M1: the ADR's network-mount limit now says that Linux NFS/CIFS fall back to a lock only this machine sees. The sweep runs, and a second machine's in-progress temp file can be lost (that backup fails; nothing published is lost). No time guard was added. macOS network mounts were not verified: mounting one needs a server or File Sharing turned on.
- M2: the Status paragraph is rewritten; the task is Done.
- M3: the sweep lists with `os.scandir` on the held descriptor. Each entry's `lstat` and `unlink` has its own `try`: `FileNotFoundError` is skipped silently, and other errors are counted and reported once as the first error's type plus a count. The sweep may spend a tenth of the backup's remaining time (0.5 s of the default 5 s) and reads the clock every 16 entries. Measured on APFS, one stale file's `lstat` and `unlink` took 64 us and a clock read 35 ns, so the overrun is about 1 ms. A sweep of 4,000 entries made 251 clock reads. When time runs short the sweep stops and the backup goes on. The wait for the shared lock now raises `backup_failed` itself at the deadline.
- N1: in the ADR. Probed on macOS: with another process holding `LOCK_EX` on the folder, `backup_to(timeout_seconds=0.5)` failed `backup_failed` after 0.50 s and created no temp file.
- N2: `test_sweep_spares_a_temp_shaped_file_another_user_owns` patches `sweep.os.geteuid`.
- N3: both inventory docs now name only `_fsync_directory`, used by restore. `Tests/DB/test_private_sqlite_inventory.py` and `Tests/Architecture/test_backup_owner_inventory.py`: 137 passed.
- N4: both `created_date` values are `'2026-12-17 13:37'`.
- Red evidence (temporary source edits, restored after each run; macOS):
  - The pre-round-1 sources turned 6 of the 7 new or changed nodes red. The 7th, the uid test, needs the N2 mutation.
  - I1 refusal removed: the refusal test and the published-backup test.
  - M3 per-entry `try` removed: both `test_one_failing_entry_does_not_stop_the_sweep` nodes.
  - M3 clock check removed: `test_sweep_stops_at_its_time_share_and_the_backup_publishes`.
  - N2 `st_uid == os.geteuid()` set to `True`: the uid test.
- Runs on e1d4a2c22f:
  - Backup file: 32 passed at `-n 4`, and 32 in each of 3 serial runs.
  - Covering set at `-n 4`: 11 failed, 2566 passed, 3 skipped. These are the base's 11 failures exactly; the base had 2553 passed, and the difference is the 13 new nodes.
  - `Tests/Architecture`, serial: 1616 passed, 5 skipped.
  - `ruff_gate.py`: RATCHET OK.
  - preflight with Python 3.12: all checks passed.
  - Diagnostic inventory: reviewed with `--statements`, then written; it verifies.
  - Size row unchanged: `profile_repository.py` is still 6289 lines.
  - Linux (Docker, ext4 volume): 32 passed; the pre-round-1 sources gave the same 6 reds as on macOS. The container and volumes were removed.

**Review round 2 (2026-12-17, on e1aef74737).** Commits f489683960 (code and tests) and 03cb68c735 (ADR).
- R1: new test `test_backup_fails_rather_than_run_without_its_folder_lock`. A second descriptor holds `LOCK_EX` on the folder, and `backup_to(timeout_seconds=0.5)` is asserted to:
  - fail with `backup_failed`;
  - retain nothing (`_backup_native_operations == set()`);
  - never call `mkstemp` in the folder (a spy wraps it);
  - leave the folder empty.

  The spy is needed. Under the `return` mutation, the backup still ended in `backup_failed` with an empty folder: it made its temp file after the deadline and removed it at the next deadline check. Only the "no `mkstemp`" assertion goes red.
- R2: `_ANY_TEMP_NAME` adds `re.IGNORECASE`. Only the destination refusal ignores case. The sweep's own match stays case-sensitive: mkstemp makes only lower-case names, so the sweep deletes nothing it did not delete before. The reason is in the ADR, and its heading now reads "... in any letter case".
  - The refusal test gained `.snap.sqlite.ABCDEFGH.backup` and `.snap.sqlite.abcdefgh.BACKUP`.
  - The published-backup test gained the APFS repro: upper-case over an existing lower-case entry. It now records "published" from `backup_to`'s outcome, because on case-insensitive APFS `exists()` was true for the stale lower-case entry.
- R3: before the scan, `_sweep` takes `(st_dev, st_ino)` of `_reserved_store_paths(operation.active_path)` and skips any entry with one of them.
  - `_reserved_store_paths` is imported lazily, to avoid an import cycle. `profile_repository.py` is unchanged, so the size row stays at 6289.
  - A reserved path that exists but cannot be stat-ed stops the sweep, which then deletes nothing (fail closed). It gets its own test.
  - New tests: `test_sweep_spares_the_live_store_at_a_temp_shaped_path` (closes the repository and asserts the close succeeded) and `test_sweep_deletes_nothing_when_the_live_store_cannot_be_identified`.
  - The ADR limits add that another app instance's store, put there under such a name, is not protected.
- Mutation proofs (macOS, temporary edits, each restored):

  | Mutation | Red tests |
  |---|---|
  | R1: `raise` changed to `return` | the R1 test, on `assert created == []` |
  | R2: `re.IGNORECASE` removed | the refusal test (did not raise) and the upper-case published node |
  | R3: identity skip removed | the live-store test, on `assert survived` |
  | R3b: `except FileNotFoundError` widened to `OSError` | the cannot-be-identified test |

  The first version of the live-store test went red on `backup_to` raising `backup_failed`, not on an assertion. I restructured it, and it now goes red on `assert survived`.
- Runs on 03cb68c735:
  - Backup file: 36 passed at `-n 4`, and 36 in each of 3 serial runs.
  - Covering set at `-n 4`: 11 failed, 2570 passed, 3 skipped. These are the base's 11 failures exactly (diffed); 2570 is the base's 2553 plus the 17 new nodes.
  - `Tests/Architecture`, serial: 1616 passed, 5 skipped.
  - `ruff_gate.py`: RATCHET OK.
  - preflight with Python 3.12: all checks passed.
  - Linux (Docker, ext4 volume): 36 passed. The container and volume were removed.

**Review round 3 (2026-12-17, on ee942cbd0b).** Clean for safety; every round-2 fix goes red on its own assertion when reverted, and the reviewer withdrew its round-2 claim that the R1 backup would publish (the spy is what catches the mutation). Two Nits, both about stale files left behind, fixed in 4fb602c081:
- N2: failing closed on every reserved path added a stall without protecting anything. Only the store's own name can match the shape; its sidecars and migration files end in `-wal`, `-shm`, `-journal`, `.lock`, `.sqlite3` or `.json`. The reviewer planted a self-referencing symlink at `<store>.pre-v3.sqlite3`, and every sweep then failed closed. `_sweep` now identifies only `operation.active_path`, still failing closed when that exists but cannot be stat-ed. The lazy import is gone.
- N1: ADR-126 said "an upper-case name is never one of them". Only the 8-character random part is always lower case; the name part follows the destination. The "One backup name" limit now records that on a case-insensitive volume a temp file left by a backup to `Snap.sqlite` waits for a backup spelled the same way.
- Mutations on 4fb602c081 (scratch worktree, removed): with the identity skip removed, the live-store test is red ("the sweep deleted the live store"); with the store stat widened to `except OSError`, the cannot-be-identified test is red; the clean copy gives 2 passed. Backup file plus the import-closure test: 37 passed.

**Review round 4 (2026-12-17, on 94df8dc19e, rebased onto dev 4b2bd65944).** Clean. The reviewer confirmed that no reserved path other than the store can match the shape (each ends in `.lock`, `.sqlite3`, `.json`, `-wal`, `-shm` or `-journal`). It also confirmed that the symlink-loop stall is gone: it planted a loop at `<store>.pre-v3.sqlite3`, and the sweep still ran. Both mutations were red again, and the rebase touched nothing this change depends on. Its one Nit: these notes cited pre-rebase commit ids, which are now mapped to the rebased ones.
