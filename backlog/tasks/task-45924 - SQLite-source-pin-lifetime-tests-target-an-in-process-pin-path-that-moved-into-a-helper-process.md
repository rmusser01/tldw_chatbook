---
id: TASK-45924
title: SQLite source pin lifetime tests target an in-process pin path that moved into a helper process
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 18:37'
updated_date: '2026-12-13 14:48'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: medium
references:
  - Tests/DB/test_sqlite_source_pin_lifetime.py
  - tldw_chatbook/DB/private_sqlite.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/DB/test_sqlite_source_pin_lifetime.py` has failed since the day it landed: b5251e9a6e (2026-09-16) added it, and 36 of its 37 nodes failed at that commit. No CI lane runs it, so nobody noticed until the 2026-12-11 unlaned sweep (TASK-45923, B).

Nine days before the file landed, 61a49de2e0 (2026-09-07) moved the POSIX source pin into a helper process. `_pin_sqlite_source` now requires `reservation=` and `deadline=`, and returns early on every non-Windows platform. The tests still drive the in-process pin. They fail three ways: `TypeError` (missing `reservation`/`deadline`), `capture_sqlite_source_changed`, and `assert removed`.

So the lifetime guarantees the file was written to prove (original resources kept on a pin failure, maintenance excluded, preflight retired on a missing source, a mismatched capture refused before preflight) have never been proven against the pin path that ships.

There may also be dead product code. The in-process fd branch after the non-Windows return is guarded by `private_paths._posix_guards_available()`, which is false on Windows (`_NOFOLLOW == 0`), so the branch looks unreachable everywhere.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each lifetime guarantee the file names is proven against the shipped helper-process pin path, or retired with the reason it no longer applies recorded in the notes
- [x] #2 The in-process fd branch of `_pin_sqlite_source` is either shown reachable on a supported platform by a test, or removed
- [x] #3 The file passes alone and in a Tests/DB directory run at -n 4, and each rewritten proof has a negative control
- [x] #4 Lane entries for the file are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace `_pin_sqlite_source` from its four callers (`backup_connection_to_private`, `backup_open_connections_to_private`, `copy_private_sqlite`, `restore_private_sqlite`) through `_SQLiteSourcePinJob` (storage leases or capture lease, `finish`, `retire`) and the `pin_source` helper (`HelperLease`, `private_sqlite_helper.SourcePin`), and decide which of the file's guarantees still apply on POSIX, where the parent process opens no descriptor.
2. Settle AC2 from the code first: evaluate `private_paths._posix_guards_available()` under the shipped Windows `os` facade (`platform_files.os` is `windows_files.WindowsOS()` on Windows). Keep the branch if it is reachable; remove it only if it is shown unreachable on every supported platform.
3. Rewrite the file against the helper path, reusing `_run_private_child`, `application_authority` and the file's `_probe`: a real pin holds a live helper and excludes maintenance until it retires; a pin whose helper cleanup is uncertain keeps its original lease and storage exclusion (plain, body error, capture scope; child alive or reaped); a missing source is refused by the helper and the job retires; a capture mismatch is refused before any helper starts. Retire, with reasons in the notes, the nodes that only exercise parent-side descriptors.
4. Negative controls: a temporary product edit per proof that turns it red, then a byte-for-byte restore.
5. Verify: the file alone serially three times, Tests/DB at -n 4, ruff F, ruff gate, preflight; no helper process left behind. Propose the lane lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`Tests/DB/test_sqlite_source_pin_lifetime.py` is rewritten against the pin paths that ship. One guarantee, a capture through a trusted alias, was broken in the product. My first round had retired that test, and the independent review of 90c4cb08a9 found the bug behind the retirement. It is fixed in `storage_admission.py` (row "Trusted alias copy" below).

**Call path traced.** `backup_connection_to_private`, `backup_open_connections_to_private`, `copy_private_sqlite` and `restore_private_sqlite` each reserve a two-slot helper envelope (`_helper_operation(2, deadline)`) and call `_pin_sqlite_source` inside it. The pin creates a `_SQLiteSourcePinJob` (in `storage._raw_operations`) and admits it: under a capture scope it takes a capture lease, otherwise storage leases on the source and its parent. Off Windows it then calls `job.check()` and starts a `pin_source` helper (`HelperLease.start`). That helper's `prepare_batch` plus `SourcePin` (`private_sqlite_helper.py`) open and hold the original parent and main inode. The parent process keeps only the lease, rechecked over `recheck_source`. On exit, `job.finish` closes the lease through `_PinnedSQLiteSource.close` and retires the job only if every cleanup was certain. Windows launches no helper: it runs `_prepare_source_artifacts` with the job's descriptor accounting, then the descriptor branch.

**Per guarantee (old file: 37 nodes, red since b5251e9a6e: 36 of 37 with the default temp dir; all 37 under run.sh's `/private/tmp` basetemp, where both alias nodes die at `root.relative_to("/private/var")`).**

| Guarantee (old nodes) | Outcome | Proof, and its control |
|---|---|---|
| Original resources kept on a pin failure (old `..._keeps_original_resources_and_excludes_maintenance`, modes file/body/capture × after) | Proven on the helper path | `test_pin_keeps_its_lease_and_maintenance_exclusion_until_its_helper_cleanup_is_certain`, modes plain/body/capture × cleanup running/reaped. The pin's first `HelperLease.close` reports `HelperCleanupError` with the real helper still running (`running`), or already reaped (`reaped`, the old `after=True`). The job keeps its original lease. In `running`, that helper still answers `recheck_source` with the original inode. The job refuses `retire()` before and after the reservation later reaps the child. A body error stays `job.body_error` and becomes the raised error's cause. In capture mode, the scope exit refuses with `capture_resources_not_retired`. Admission then moves the session's native ownership into `_failed_capture_holds` (`admission.py:795` appends `(trial, leases, session)`; the test checks only that the list is non-empty), so maintenance stays blocked. Control: the `certain` row (same flow, certain cleanup, the job retires). Temporary edits: NC1, `_PinnedSQLiteSource.close` swallows the lease close error, turned the 6 uncertain nodes red; NC1b, the lease is dropped but the error still raised, turned the same 6 red at the lease check. |
| Maintenance excluded (same old test, plus `test_positive_native_pin_retirement_allows_later_maintenance`) | Proven | Same test. The source's admission group is taken and released before the pin, and a probe then enters. The group is blocked while the pin lives and stays blocked after an uncertain cleanup. It enters again after a certain one. A local pause drains only after a certain retirement. NC2, `admit` takes no storage lease, turned the 6 plain/body nodes red at the in-pin probe. |
| Preflight retired on a missing source (old `test_missing_source_rejection_positively_retires_preflight`) | Proven | `test_missing_source_is_refused_by_the_helper_and_the_pin_job_retires`. The `pin_source` helper's own preflight answers `private_path_error`, `PrivatePathError` is raised, the helper is reaped, and no pin job is left (`_pin_jobs()`, checked before and after). NC3, `finish` retires only without a body error, turned it red. It also turned red `body-certain`, the pause test and the capture-mismatch test. |
| Mismatched capture refused before preflight (old `test_capture_mismatched_pin_refuses_before_preflight`) | Proven | `test_capture_mismatched_pin_refuses_before_any_helper_starts`: `capture_path_outside_scope`, and `HelperLease.start` is never called. On POSIX the preflight is the helper's, so the old spy on `_prepare_source_artifacts` was vacuous there: that function never runs off Windows. It also asserts that the refused pin's job retired (`assert not _pin_jobs()`), which NC3 turns red. In-test control: the same scope pins its own source with one helper start. NC4, `admit` moved after the helper start, turned it red (`starts == [foreign]`). |
| A local pause during pin setup (the `pause` phase of the old partial-allocation test) | Proven | `test_local_pause_refuses_a_pin_before_its_helper_starts_and_drains`. A pause begun right after admission refuses the pin (`storage_locally_paused`) before any helper starts; the job retires and the pause drains. NC6, the `job.check()` before the launch removed, turned it red ("paused pin admitted"). |
| Parent and traversal close uncertainty (old modes `parent`, `traversal`, 4 nodes) | Retired | Off Windows this process never opens the source's parent directory or the walk's descriptors: the helper does, and they end with it. Its only resource here is the lease, covered above. |
| Partial native allocation, the 11 other phases (`unreturned`, `file_unknown`, `final_file_unknown`, `final_file_wrapper`, `metadata`, `directory_unreturned`, `directory_unknown`, `unknown_then_success`, `capture_unknown`, `component_unreturned`, `symlink_unreturned`) | Retired | The `open_traversal`/`open_file`/`_NativeOpenOutcome` accounting runs only in the in-process path, which ships only on Windows; off Windows the parent allocates nothing. The harness (a `SimpleNamespace` copy of `os`, `/private/var` paths) could never run on Windows. See the gap below. |
| Trusted alias copy retires its resources (old `test_trusted_alias_copy_positively_retires_native_resources`, ordinary and capture) | **Proven, after a product fix** | `test_copy_through_a_trusted_alias_retires_its_resources[ordinary]` and `[capture]`, macOS only: each skips when the temp root is under no root-owned link, which on Linux is always. The default TTS store's lexical path (through `/var` or `/tmp`; ADR-126 Ruling87 keeps it lexical) is copied (ordinary), or captured by the real TTS recovery adapter inside a capture scope bound to the lexical item path, as `capture.py:413-415` does. Both retire their resources: no pin job is left and the pause drains; in capture mode, no failed capture hold is left and maintenance enters. Another private database beside it, reached through the same alias in the same scope, is still refused. **Bug (red on dev):** the capture node failed with `capture_sqlite_source_changed` at `storage_admission.py:2492`, before `_pin_sqlite_source` was entered. `capture_scope` binds each source as `(resolve(strict=True), dev, ino)`, and so do the discovery and replacement scopes, but `_CaptureScope._sqlite_state` looked the lexical path up in that set. A real backup therefore refused any SQLite source reached through `/var` or `/tmp` on macOS. On Linux `_trusted_symlink` rejects every symlink (all are 0o777), so a symlinked `/home` is refused earlier, by the path walk. **Fix:** `_sqlite_state` resolves the lexical source the same strict way before the lookup, and refuses when that fails. The (dev, ino) it compares still come from its pinned no-follow walk, which crosses only root-owned links, so identity is unchanged. Controls: NC7 (the pre-fix product) turned the capture node red with `capture_sqlite_source_changed`, the dev failure. NC7b (the membership check dropped) turned it red at the foreign refusal (`DID NOT RAISE`). Round 2 (7df493a2b4): the inode half that now carries the identity is pinned by `Tests/Backup_Recovery/test_capture_sqlite_materialization.py::test_bound_path_replaced_by_another_inode_is_not_captured` (NC8, path-only membership, turns it red). A symlink loop met while resolving the source (RuntimeError on Python 3.12) now refuses as `capture_sqlite_source_changed`; `test_symlink_loop_met_resolving_the_source_is_refused` was red before that catch. |
| Optional sidecar disappearing (6) and generation retry (4) | Retired | The race now happens inside the helper (`private_sqlite_files.prepare_batch`), which no patch in this process reaches. That code's races are covered where it can be driven: `Tests/DB/test_private_sqlite.py` (`test_optional_sidecar_disappearing_during_open_is_treated_as_absent`, `test_optional_sidecar_unlinked_after_open_is_treated_as_vanished`, the safe-replacement tests) and `Tests/DB/test_private_sqlite_protocol.py::test_leaf_optional_churn_exhausts_exactly_four_generations`. `unknown_retry` is the in-process allocation accounting retired above. |

**AC2: the branch is kept, because it is the Windows pin path.** The description's premise (`_NOFOLLOW == 0` on Windows) does not hold. `private_paths` takes `os` from `platform_files.os`, which on Windows is `windows_files.WindowsOS()`, not the stdlib module. That facade defines all of these, and `_posix_guards_available` accepts `os.name == "nt"`:
- `O_NOFOLLOW = 0x20000000`, plus `O_DIRECTORY`, `O_NONBLOCK` and `O_NOCTTY`;
- `supports_dir_fd` (open, stat, mkdir, readlink, …) and `supports_follow_symlinks` (stat);
- `geteuid`, `fstat`, `fchmod` and `fsync`.

So on each platform:
- **Windows:** the guard is True and `_WINDOWS_PLATFORM` is True. The descriptor branch is the pin.
- **Linux and macOS:** the helper block returns first, so the branch is never reached there.

Removing the branch would send Windows pins to the stat-only `else`, which holds no descriptor: a weakened check. The `else` itself is reached on no supported platform; it is left as is. By the same evaluation, `_prepare_windows_artifact` is reached on no supported platform either. Both its callers (`private_sqlite.py:1252-1253`, `private_sqlite_files.py:492-493`) take it only when the guard is False and `_WINDOWS_PLATFORM` is True, and on Windows the guard is True. Only tests that patch the guard to False reach it. It is recorded here, not removed.

The evidence:
- `test_windows_os_facade_satisfies_the_descriptor_pin_guard` imports `private_paths` under the facade in a child process and gets True; it runs on every platform. NC5, the facade's `O_NOFOLLOW = 0`, turned it red.
- `test_windows_pin_holds_its_descriptors_in_process` (Windows only) asserts that a real pin holds both descriptors in process, with no lease, on the source's identity, and that the job retires. **It was not run: there is no Windows host here, and no enabled lane runs it.** Nightly Deep, the only workflow that ran `Tests/` on Windows, is `disabled_manually` (ADR-366 and the `test.yml` header; state read with `gh api`). `test_private_sqlite.py`'s backup and copy tests, which call this branch, run on Windows nowhere either. TASK-46515 owns this test's first Windows run. The existing Windows home is `_PRODUCT_TESTS` in `Tests/Backup_Recovery/run_platform_product.py`, run by the dispatch-only backup product qualification (`test.yml`, job `backup-platform-windows`).

**Verification (base origin/dev 78008a0b8b, macOS, Python 3.12.11).**
- The file alone with `-p no:xdist`, at the committed version: 13 passed and 1 skipped (the Windows-only test), three times in a row (11.6 s, 10.8 s, 10.1 s). Three earlier runs, before the never-came-up message, gave the same. None of the logs contains "Operation not permitted". No `private_sqlite_helper_entry` process from this worktree was left behind.
- Before: 37 failed under run.sh, where both alias nodes die at `root.relative_to("/private/var")` because its basetemp is `/private/tmp`. With the default temp dir it is 36 of 37.
- `ruff check --select F` passes on the file, and `Tests/lint/ruff_gate.py` exits 0. `scripts/preflight.sh` (python3.12, through run.sh) passes: "all derived-artifact checks passed".
- Every negative control was a temporary edit to `private_sqlite.py`, `windows_files.py` or `storage_admission.py`, restored byte for byte (`git diff --quiet` or `cmp` against a saved copy).
- The test file was also reformatted with `ruff format`.
- Two masking traps were fixed along the way:
  - In capture mode, an assertion failing inside the scope was replaced by the scope's own refusal, which `pytest.raises(AdmissionError)` then swallowed. NC1b exposed it.
  - An assertion inside the pin body became the pin's own error, which hid the line that failed.
- Tests/DB at `-n 4`, first round: eight runs between about 08:58Z and 09:50Z. Every log contained "Operation not permitted" (3 to 63 lines a run), so none counts. This file failed in none of runs 1 and 3–8. In run 2, `[plain-reaped]`'s pin never came up and the test hid why; it now raises "the pin never came up" chained from the pin's own error.

**Review round (after 90c4cb08a9, at acc30ff755).**
- The file alone with `-p no:xdist`, three times: 15 passed and 1 skipped each time (11.2 s, 11.1 s, 10.5 s). No log contains "Operation not permitted", and no helper process from this worktree was left behind.
- Linux: one completed run, recorded under AC4 below: 13 passed, 3 skipped.
- **Tests/DB at `-n 4`: 3,592 passed, 45 skipped, 0 failed (204 s), and the log has no "Operation not permitted". This is the countable directory run AC #3 needed.**
- Tests/Backup_Recovery at `-n 4` (the product directory that changed), run 1: 147 failed, 15 errors, 7,422 passed and 106 skipped, in 74.8 min under load 7–9. Its log has 6 "Operation not permitted" lines, so it does not count. Attribution:
  - All 162 red ids were re-run with the pre-fix `storage_admission.py` swapped in, then restored. 129 failed there too, so they are red on the base product.
  - The other 33 are lifetime and pause tests (`test_core_participant_lifetimes`, `test_guarded_raw_evidence_reuse`, `test_raw_participant_lifetimes` and others). Re-run with the fix, all 33 passed with a clean log: they were load flakes in the long run.
  - None of the capture SQLite tests failed (`test_capture_sqlite_materialization.py`, `test_selective_discovery_scope.py`).
- Run 2: 191 failed, 15 errors, 7,378 passed and 106 skipped, in 77.7 min. Its log has 37 "Operation not permitted" lines, so it does not count either. Its 206 red ids include all 129 base-product reds. The other 77 were re-run with the fix: 76 passed.
  - The one left is `test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review`. It failed on a UI worker race after its body had finished (`NoMatches` for `#backup-root-0` on `BackupRestoreScreen`), with the rollback itself `succeeded`. Run alone with the fix, it passed 3 of 3 runs with clean logs (a fourth hit a refusal); on the base product it passed 2 of 2. It passed in run 1, with the fix. So it is a flaky UI test, not this change.
- No full Backup_Recovery run with a clean log was achieved: two runs, 75 and 78 min. The attribution runs above, all with clean logs, show no red caused by the fix.
- Tests/Architecture: `test_module_size_ratchet.py`, `test_backup_owner_inventory.py` and `test_layer_direction.py` gave 296 passed and 1 failed. The failure is `test_every_persistence_source_symbol_has_reviewed_owner_row`, a producer-census drift in `Tools/project_index_scan_worker.py` (`capture_candidate` became `_capture_candidate_text`); TASK-45923 recorded that node red on dev. No row for `storage_admission.py` changed, and no size ratchet names it.
- `ruff check --select F` passes on both changed files, and `Tests/lint/ruff_gate.py` exits 0. `ruff format --check` flags the same 15 hunks in `storage_admission.py` on base and head, none of them in this change. Preflight passes ("all derived-artifact checks passed"); the first attempt hit a refusal storm, the second was clean.
- `/verify` was not run: it drives the app against the real profile, which this task's rules forbid, and the change has no UI. The real TTS adapter capture in the alias test exercises it.

**Gaps and owner decisions.**
- **Windows in-process pin accounting is untested on Windows.** This covers partial allocation, close uncertainty of parent, traversal and file descriptors, and the `allocation_pending`/`allocation_failures` quarantine. The retired harness was POSIX-only, so it never covered Windows. Filed as TASK-46515, which also owns the first Windows run of `test_windows_pin_holds_its_descriptors_in_process`.
- **The same stale pattern elsewhere:** `Tests/TTS/test_profile_configured_source_maintenance.py::test_delegated_backup_pin_uncertainty_survives_repository_close`, 4 nodes, on no lane.
  - In the parent, a wrapped `_open_artifact_fd` picks out the read-only source descriptor, and `private.os.close` raises `OSError` on it.
  - Through the helper the backup succeeds, so all 4 fail with `DID NOT RAISE ProfileRepositoryError` (run here, with no refusal in the log).
  - Filed as TASK-46516.

**AC4: proposed lane lines.** This task edits no workflow. The file is on the bootstrap profile by directory (Tests/DB), so it goes after `Tests/DB/test_private_sqlite_inventory.py` in `pr-fast-lane-arch`, after every sandboxed target. On that Linux lane the helper proofs and the facade test run; the two alias nodes (macOS only) and the Windows-only test skip. It took about 11 s locally, serially. Completed Linux run (the owner rule), 2026-12-13: an `ubuntu:24.04` container (aarch64 linuxkit, Python 3.12.3, SQLite 3.45.1). The tree was a `git archive` of acc30ff755 without `Docs`, `qa`, `.superpowers` and `.impeccable`, committed with `git init`. The container used ext4 named volumes for `/tmp` and `/home/runner`, ran as user `runner` (uid 1001) with the lane's exact pip line in a venv, and had its network disconnected after install. `pytest Tests/DB/test_sqlite_source_pin_lifetime.py --timeout=180 --tb=short` gave 13 passed and 3 skipped (the two macOS-only alias nodes and the Windows-only test) in 6.7 s. CI runners are x86_64; this was arm64.
- `.github/workflows/derived-artifacts.yml`, job `pr-fast-lane-arch`, step "Run the architecture-review tests", directly after `            Tests/DB/test_private_sqlite_inventory.py \`:
  ```
              Tests/DB/test_sqlite_source_pin_lifetime.py \
  ```
- `Tests/CI/test_ci_queue_pressure_contract.py`, `ARCH_REVIEW_TARGETS`, directly after `    "Tests/DB/test_private_sqlite_inventory.py",` (the contract pins the step's exact target list, so both must land together):
  ```
      # TASK-45924: source pin lifetime on the helper path (bootstrap profile).
      "Tests/DB/test_sqlite_source_pin_lifetime.py",
  ```

Files: `tldw_chatbook/Backup_Recovery/storage_admission.py` (`_CaptureScope._sqlite_state`, the alias fix and the loop catch); `Tests/Backup_Recovery/test_capture_sqlite_materialization.py` (two nodes, round 2); `Docs/superpowers/reviews/2026-12-13-task-45924-backup-recovery-base-reds.txt` (finding D's list); `Tests/DB/test_sqlite_source_pin_lifetime.py` (rewritten); `_probe` keeps its name and behaviour, since 54 call sites in Tests/TTS import it. `backlog/docs/lessons-testing-evidence.md` gains three entries: a `pytest.raises` around a scope that refuses on exit swallows the assertions inside it; read a platform guard through `platform_files.os`; and run a test where its setup works before retiring it (the hidden alias bug).

**Review round 2 (on c1d0d4a192; commit 7df493a2b4).** The reviewer found the alias fix secure and raised four items:
- **A, the inode half was unpinned.** With membership reduced to the resolved path alone, 74 of 74 capture tests passed. New node `test_bound_path_replaced_by_another_inode_is_not_captured[research]` and `[core]`, beside `test_changed_source_identity_is_not_recaptured`: once `capture_scope` binds the source, a private copy is `os.replace`d over the bound path, and `adapter.capture` must refuse with `capture_sqlite_source_changed`. NC8 (the reviewer's path-only mutation) turned both nodes red (`DID NOT RAISE`) while the neighbour stayed green; both pass on head.
- **B, a loop escaped as RuntimeError.** Python 3.12's `Path.resolve(strict=True)` raises `RuntimeError` for a symlink loop. `_sqlite_state` now catches `(OSError, RuntimeError)`. Test `test_symlink_loop_met_resolving_the_source_is_refused`, a real loop built deterministically from user symlinks only:
  - The pinned walk refuses user links. So at the main file's identity read, once the walk already holds the parent, the test moves the parent away and puts a two-link loop at its name, then restores it.
  - Before the catch it failed with `RuntimeError: Symlink loop from ...`; after it, it passes.
- **C.** `_trusted_alias` now uses `private_paths._trusted_symlink(link.lstat())`, the product's own rule, instead of `st_uid == 0`.
- **D, the 129 Backup_Recovery ids red on base and head** are listed in `Docs/superpowers/reviews/2026-12-13-task-45924-backup-recovery-base-reds.txt`. The two runs it compares, both at `-n 4` with no "Operation not permitted" in either log:
  - pre-fix `storage_admission.py` (78008a0b8b) swapped in;
  - head (acc30ff755 plus the B catch).

  All 129 fail in both, and the last six non-log `E` lines of every failure match once temp paths, run labels, timestamps and hex ids are normalised.
  - **Which nodes reach the changed code:** 12 of them reach `capture_scope`, and 11 of those also reach `sqlite_target`:
    - the 7 `test_credential_admission_recovery` moves (`AssertionError: rolled_back`, `assert 0 == 91`);
    - `test_replacement_admission_recovery[unrelated]` ("Changed evidence must not grant recovery admission");
    - `test_projection_publication[replace]`, which reaches `capture_scope` only;
    - 3 `test_mcp_recovery_review` nodes, whose captures run in a child process (the child's script line 99 `AssertionError` in both).
  - **How that was observed:** with `sys.monitoring` `PY_START` on `_CaptureScope.__init__` and `_CaptureScope.sqlite_target`, in every process, through a `sitecustomize` loaded only for that run.
    - `sqlite_target` is the only route into the changed lines: `verify_sqlite_sources` walks snapshots only `sqlite_target` creates, and discovery copies go through `_PreviewScope`.
    - Child processes were matched to their test by parent pid and start time.
  - The other 117 nodes reach neither function, so the change does not run in them.
- **Round 2 runs:**
  - The pin-lifetime file and the two Backup_Recovery capture files (`test_capture_sqlite_materialization.py`, `test_selective_discovery_scope.py`), serially, twice: 80 passed and 1 skipped each time, with no "Operation not permitted" and no helper left behind.
  - `ruff check --select F` is clean on the three changed files, and `ruff_gate.py` exits 0.
  - `ruff format`: the test files are clean, and `storage_admission.py` still has base's 15 hunks.
  - Preflight passes, with a clean log.
<!-- SECTION:NOTES:END -->
