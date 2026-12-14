---
id: TASK-46516
title: TTS delegated backup pin uncertainty test targets the retired in-process pin
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-13 10:01'
updated_date: '2026-12-14 12:00'
labels:
  - tts
  - db
  - testing
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/TTS/test_profile_configured_source_maintenance.py::test_delegated_backup_pin_uncertainty_survives_repository_close` is red in all 4 nodes on dev with a clean log (`DID NOT RAISE ProfileRepositoryError`). It is on no CI lane. It injects its failure in the parent process (`_delegated_pin_child`, lines 21-72). A wrapped `private._open_artifact_fd` picks out the read-only `profiles.sqlite` descriptor (the final pin's when `final_pin`, a preflight one otherwise), and `private.os.close` then raises `OSError` on it, after really closing it when `after` is True. `_prepare_source_artifacts` is wrapped only to set the `prepared` flag. Both seams run only in the in-process pin path; since 61a49de2e0 POSIX pins go through a helper process, so the backup succeeds. This is the stale pattern TASK-45924 fixed in `Tests/DB/test_sqlite_source_pin_lifetime.py`, so the guarantee it names (a delegated backup pin's cleanup uncertainty survives the repository close) has not been proven on the shipped path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The guarantee is proven against the helper-process pin path (as TASK-45924 does for the DB file), or retired with the reason recorded in the notes
- [ ] #2 Each rewritten node has a negative control, and the file passes alone and in a Tests/TTS run at -n 4
- [ ] #3 Lane entries for the file are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the TTS backup: `backup_to` -> `_worker_backup_to` -> `_worker_online_backup` -> `backup_open_connections_to_private` -> `_pin_sqlite_source`, which off Windows starts a `pin_source` helper and keeps only its lease and the job's storage leases in this process.
2. Rewrite `_delegated_pin_child` the way TASK-45924's `_pin_child` does: the first close of the backup's `pin_source` lease reports `HelperCleanupError`, with the helper still running or already reaped; a `certain` row is the in-test control. Assert the backup is refused and publishes nothing, the pin job keeps its lease and storage leases, and after `repo.close()` the job is still there, maintenance of the store is excluded and a local pause does not drain. Retire `final_pin=False` (the preflight runs inside the helper off Windows); mark the test POSIX-only.
3. Negative controls: temporary product edits (the pin swallows its lease close error; the repository close drops the pin job), each restored byte for byte.
4. Verify: the file alone, Tests/TTS at -n 4, ruff F + gate, preflight, the light-job selection; propose lane lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The delegated pin test now proves its guarantee on the helper-process pin that ships, the way TASK-45924 did for the DB file. The file had a second, unrelated set of reds, 13 app-configured source nodes, which are fixed too; AC #2 (the file passes alone) needed it.

**Path traced.** `backup_to` -> `_worker_backup_to` (repository worker) -> `_worker_online_backup` -> `backup_open_connections_to_private` -> `_pin_sqlite_source` inside a two-slot `_helper_operation`. Off Windows the pin starts a `pin_source` helper (`HelperLease.start`). The helper opens and holds the source's parent and main file; this process holds only the lease and the job's two storage leases (source and parent). `job.finish` closes the lease through `_PinnedSQLiteSource.close`. An uncertain close keeps the job in `storage._raw_operations` with its lease and storage leases, and the pin error fails the backup (`ProfileRepositoryError`, nothing published).

**AC #1, per old parameter.**
| Old nodes | Outcome | Proof |
|---|---|---|
| `after` False/True: close raises with the descriptor open, or after really closing it | Proven on the helper path as `cleanup` = `running` / `reaped` | The first close of the backup's `pin_source` lease raises `HelperCleanupError`, with the helper still running or already reaped (the old `after=True`). Asserted: the helper was live when the pin's cleanup began; the backup raises `ProfileRepositoryError` and publishes no snapshot; exactly one pin job remains, with `body_error is None`, `cleanup_errors == [HelperCleanupError]`, its original lease (`job.source.lease is` that lease) and both storage leases live; the backup's reservation still reaped the helper. After `repo.close()` the job is still there, a maintenance probe of the store's admission group from another process is `blocked`, and a local pause does not drain. |
| (new) control | `cleanup` = `certain` | Same flow with a real close: the backup publishes, no pin job is left, the probe `entered`, the pause drains. |
| `final_pin` False: a preflight descriptor's close | Retired | Off Windows the preflight runs inside the helper (`prepare_batch`), so this process opens no preflight descriptor. That accounting ships only on Windows' in-process path, which TASK-46515 owns; the old harness (a `SimpleNamespace` copy of `os`) never ran on Windows. |

The test is marked POSIX-only (`POSIX_HELPER` from `Tests/DB/test_sqlite_source_pin_lifetime.py`). It reuses that file's `_pin_jobs` and `_probe`.

**The 13 `test_actual_app_configured_repository_refuses_changed_config_source` nodes.** These were red on dev too (17 of 18 red in dev's file: the 4 pin nodes and these 13), failing at the first line, `assert await app._ensure_tts_profile_repository() is repo`. d0b54f2a6a (2026-09-08) made the app build its repository on first use, and `test_tts_app_ownership.py:196` pins `_tts_profile_repository is None` after construction. The test, added by b5251e9a6e (2026-09-16), still read the attribute right after `TldwCli()` and got `None`, so these nodes had been red since they landed. Fix: take the repository from the first `_ensure_tts_profile_repository()`, assert it is not None, and that a second call returns the same object. With that one change all 13 pass.

**Negative controls (AC #2).** Each was a temporary product edit, restored from a saved copy and checked with `git diff --quiet`. Every log is free of "Operation not permitted".
- NC1, `_PinnedSQLiteSource.close` swallows its lease's close error: `[running]` and `[reaped]` red (`DID NOT RAISE ProfileRepositoryError`); `[certain]` green.
- NC2, the repository close (`_worker_cleanup_owned_resources`) drops every pin job and closes its storage leases: `[running]` and `[reaped]` red at `assert _pin_jobs() == ... [job]`.
- NC2b, the same close closes only the pin job's storage leases: `[running]` and `[reaped]` red at the maintenance probe (it entered).
- NC3, `_SQLiteSourcePinJob.finish` never retires: `[certain]` red at `assert not _pin_jobs()`.
- NC4, `_ConfiguredProfileSource.check` accepts everything: the 10 refusal nodes (path, cache_source, module, repository_path, repository_reload, profile, copy, subclass_copy, queued, callable_equality) red with `DID NOT RAISE`; harmless, cache_replacement and custom green.
- NC5, the check also pins the config cache's contents: `[harmless]` and `[cache_replacement]` red at the post-change `list_profiles`.
- NC6, `check_repository_source` refuses a repository with no configured source: `[custom]` red at `custom.open()`.

The two `test_refused_disposable_backup_completes_actual_local_and_native_boundary` nodes were green before and are unchanged.
<!-- SECTION:NOTES:END -->
