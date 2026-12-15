---
id: TASK-46516
title: TTS delegated backup pin uncertainty test targets the retired in-process pin
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 10:01'
updated_date: '2026-12-14 23:55'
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
- [x] #1 The guarantee is proven against the helper-process pin path (as TASK-45924 does for the DB file), or retired with the reason recorded in the notes
- [x] #2 Each rewritten node has a negative control, and the file passes alone and in a Tests/TTS run at -n 4
- [x] #3 Lane entries for the file are proposed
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
**Verification (base origin/dev 7badcc9223, macOS, Python 3.12.11, through run.sh; no log below has "Operation not permitted").**
- Before: dev's file, the 4 pin nodes alone: 4 failed, `DID NOT RAISE ProfileRepositoryError`. Dev's whole file at -n 4: 17 failed, 2 passed (the 4 pin nodes plus the 13 app nodes).
- The file alone, serially: 18 passed (68.5 s). At -n 4: 18 passed (23.5 s).
- Tests/TTS at -n 4: 5,443 passed, 168 failed, 99 errors, 61 skipped (11:13). None of the reds is in this file. All 267 red ids were re-run with this file swapped back to dev's version, then restored (`git diff --quiet HEAD`): 265 were red there too. The other two, `test_local_provider_contracts.py::test_higgs_configured_dtype_reaches_pinned_v2_constructor[bfloat16]` and `[float32]`, pass when run alone at head (2 passed). In the directory run, all three dtype variants failed with `RecoveryRequired: raw_resources_not_retired`, process-wide storage state an earlier test left in the same xdist worker. `[float16]` failed the same way with dev's file. This file's nodes run their bodies in child processes, so they leave no state in the worker.
- Linux: one completed run in an `ubuntu:24.04` container (aarch64, Python 3.12.3, SQLite 3.45.1). The tree was a `git archive` of d4547dcd89 without `Docs`, `qa`, `.superpowers` and `.impeccable`, committed with `git init`. The container used ext4 volumes for `/tmp` and `/home/runner`, ran as uid 1001, installed with the lane's pip line, and had its network disconnected before the run. `pytest Tests/TTS/test_profile_configured_source_maintenance.py --timeout=180 --tb=short`: 18 passed in 125.5 s.
- The light job's selection for this branch (`tier_policy.select_changes`, not full): 4 targets, run with `RUN_NO_CONFIG_PATH=1` at -n 4: 72 passed.
- `ruff check --select F` and `ruff format --check` are clean on the test file; `Tests/lint/ruff_gate.py` exits 0; `scripts/preflight.sh` passes ("all derived-artifact checks passed"). No `private_sqlite_helper_entry` process from this worktree was left behind.
- No product file changed, so the size budgets, Tests/Architecture and the bundle check do not apply.

**AC #3: proposed lane lines.** This task edits no workflow. The file uses the per-test sandbox: it is not in `Tests/conftest.py`'s bootstrap lists and has no `bootstrap_profile` marker. It reads no config in-process; its bodies run in children with their own `HOME` and `TLDW_CONFIG_PATH`. So it goes among the sandboxed targets, before the TASK-39114 bootstrap-profile files.
- `.github/workflows/derived-artifacts.yml`, job `pr-fast-lane-arch`, step "Run the architecture-review tests", directly after `            Tests/Architecture/test_console_message_dom_id_derivations.py \`:
  ```
              Tests/TTS/test_profile_configured_source_maintenance.py \
  ```
- `Tests/CI/test_ci_queue_pressure_contract.py`, `ARCH_REVIEW_TARGETS`, directly after `    "Tests/Architecture/test_console_message_dom_id_derivations.py",`. The contract asserts the step's exact target list (line 2372), so both edits must land together:
  ```
      # TASK-46516: the delegated TTS backup pin on the helper path and the
      # app's configured-source refusals (sandboxed, before the TASK-39114 files).
      "Tests/TTS/test_profile_configured_source_maintenance.py",
  ```
- The job's header comment, in its usual form (task, test count, time), added after the TASK-33620.1.18.1.5 paragraph:
  ```
      # TASK-46516: the delegated TTS backup pin on the helper path and the
      # app's configured-source refusals (sandboxed, so before the TASK-39114
      # files), on no PR lane before: 18 tests, about 70 s serially at load
      # ~16 and 125 s in an ubuntu:24.04 container.
  ```
- Cost: 18 tests, about 70 s serially here and 125 s in the Linux container, against the job's 20-minute cap. Each of the 13 app nodes took 8.6-10.2 s in the container. Since review round 1 their children get 60 s (below); the shared default stays 15 s.
- Coverage limit: `pr-fast-lane-arch` runs only on full-tier runs (`if: needs.preflight.outputs.full == 'true' && ...`). A light-tier PR that touches TTS or private-SQLite code does not run the file there. On such a PR it runs only if the light job selects it: as a changed file, or as one of the capped sampled dependents of a changed module.

**Review round 1.**
- M1, child timeout. `_run_private_child` (`Tests/TTS/test_profile_repository_maintenance.py`) takes a keyword `timeout=15`, and the 13 app children pass `timeout=60`. Each imports the app cold (`PYTHONDONTWRITEBYTECODE=1`, and the parent never imports `tldw_chatbook.app`): 7.3-8.4 s cold on macOS (the review's measurement), 8.6-10.2 s on Linux. I took the shared-helper path, not a local wrapper. Before editing, `test_profile_repository_maintenance.py` run whole CI-like (`RUN_NO_CONFIG_PATH=1`, -n 4) gave 20 passed with a clean log, and the light job will run that file whole on this PR. Every other caller (16 files, the helper's own included) passes no keyword and keeps 15 s.
- Nit (b): the app-node setup also asserts `app._tts_profile_repository is repo`, the attribute the old line read (`app.py:3099` sets it on first use).
- Nit (a): the lesson now names the revision each count measured.
- Nit (c): the header comment and the full-tier-only limit are above.
- M2: filed TASK-47503 for the 81 unlaned Tests/TTS reds in six files that no task or open PR owns, with each red's message.

Files: `Tests/TTS/test_profile_configured_source_maintenance.py`; `Tests/TTS/test_profile_repository_maintenance.py` (the `timeout` keyword); `backlog/docs/lessons-testing-evidence.md` (one entry: an unlaned red file can be red for more than the one cause its task names); `backlog/tasks/task-47503 - ...` (filed).
<!-- SECTION:NOTES:END -->
