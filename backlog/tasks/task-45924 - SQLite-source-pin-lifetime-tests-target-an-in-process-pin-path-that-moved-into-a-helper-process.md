---
id: TASK-45924
title: SQLite source pin lifetime tests target an in-process pin path that moved into a helper process
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 18:37'
updated_date: '2026-12-13 09:52'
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
- [ ] #3 The file passes alone and in a Tests/DB directory run at -n 4, and each rewritten proof has a negative control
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
`Tests/DB/test_sqlite_source_pin_lifetime.py` is rewritten against the pin paths that ship. No product code changed: no guarantee turned out broken.

**Call path traced.** `backup_connection_to_private`, `backup_open_connections_to_private`, `copy_private_sqlite` and `restore_private_sqlite` each reserve a two-slot helper envelope (`_helper_operation(2, deadline)`) and call `_pin_sqlite_source` inside it. The pin creates a `_SQLiteSourcePinJob` (in `storage._raw_operations`) and admits it: under a capture scope it takes a capture lease, otherwise storage leases on the source and its parent. Off Windows it then calls `job.check()` and starts a `pin_source` helper (`HelperLease.start`). That helper's `prepare_batch` plus `SourcePin` (`private_sqlite_helper.py`) open and hold the original parent and main inode. The parent process keeps only the lease, rechecked over `recheck_source`. On exit, `job.finish` closes the lease through `_PinnedSQLiteSource.close` and retires the job only if every cleanup was certain. Windows launches no helper: it runs `_prepare_source_artifacts` with the job's descriptor accounting, then the descriptor branch.

**Per guarantee (old file: 37 nodes, 36 red since b5251e9a6e).**

| Guarantee (old nodes) | Outcome | Proof, and its control |
|---|---|---|
| Original resources kept on a pin failure (old `..._keeps_original_resources_and_excludes_maintenance`, modes file/body/capture × after) | Proven on the helper path | `test_pin_keeps_its_lease_and_maintenance_exclusion_until_its_helper_cleanup_is_certain`, modes plain/body/capture × cleanup running/reaped. The pin's first `HelperLease.close` reports `HelperCleanupError` with the real helper still running (`running`), or already reaped (`reaped`, the old `after=True`). The job keeps its original lease. In `running`, that helper still answers `recheck_source` with the original inode. The job refuses `retire()` before and after the reservation later reaps the child. A body error stays `job.body_error` and becomes the raised error's cause. In capture mode, the scope exit refuses with `capture_resources_not_retired` and quarantines the job in `_failed_capture_holds`. Control: the `certain` row (same flow, certain cleanup, the job retires). Temporary edits: NC1, `_PinnedSQLiteSource.close` swallows the lease close error, turned the 6 uncertain nodes red; NC1b, the lease is dropped but the error still raised, turned the same 6 red at the lease check. |
| Maintenance excluded (same old test, plus `test_positive_native_pin_retirement_allows_later_maintenance`) | Proven | Same test. The source's admission group is taken and released before the pin, and a probe then enters. The group is blocked while the pin lives and stays blocked after an uncertain cleanup. It enters again after a certain one. A local pause drains only after a certain retirement. NC2, `admit` takes no storage lease, turned the 6 plain/body nodes red at the in-pin probe. |
| Preflight retired on a missing source (old `test_missing_source_rejection_positively_retires_preflight`) | Proven | `test_missing_source_is_refused_by_the_helper_and_the_pin_job_retires`. The `pin_source` helper's own preflight answers `private_path_error`, `PrivatePathError` is raised, the helper is reaped, and `_raw_operations` is back to its state before. NC3, `finish` retires only without a body error, turned it red (and `body-certain`). |
| Mismatched capture refused before preflight (old `test_capture_mismatched_pin_refuses_before_preflight`) | Proven | `test_capture_mismatched_pin_refuses_before_any_helper_starts`: `capture_path_outside_scope`, and `HelperLease.start` is never called. On POSIX the preflight is the helper's, so the old spy on `_prepare_source_artifacts` was vacuous there: that function never runs off Windows. In-test control: the same scope pins its own source with one helper start. NC4, `admit` moved after the helper start, turned it red (`starts == [foreign]`). |
| A local pause during pin setup (the `pause` phase of the old partial-allocation test) | Proven | `test_local_pause_refuses_a_pin_before_its_helper_starts_and_drains`. A pause begun right after admission refuses the pin (`storage_locally_paused`) before any helper starts; the job retires and the pause drains. NC6, the `job.check()` before the launch removed, turned it red ("paused pin admitted"). |
| Parent and traversal close uncertainty (old modes `parent`, `traversal`, 4 nodes) | Retired | Off Windows this process never opens the source's parent directory or the walk's descriptors: the helper does, and they end with it. Its only resource here is the lease, covered above. |
| Partial native allocation, the 11 other phases (`unreturned`, `*_unknown`, `final_file_*`, `metadata`, `directory_*`, `component_unreturned`, `symlink_unreturned`) | Retired | The `open_traversal`/`open_file`/`_NativeOpenOutcome` accounting runs only in the in-process path, which ships only on Windows; off Windows the parent allocates nothing. The harness (a `SimpleNamespace` copy of `os`, `/private/var` paths) could never run on Windows. See the gap below. |
| Trusted alias copy retires its resources (2 nodes) | Retired | On the helper path retirement does not depend on the path; it is the `certain` nodes. Trusted root-owned symlink traversal, the real macOS `/var` case included, is covered by `Tests/Utils/test_private_paths.py` (`test_verify_trusted_directory_traverses_a_root_owned_symlink` and its neighbours). The old test could only run on macOS with basetemp under `/private/var`. |
| Optional sidecar disappearing (6) and generation retry (4) | Retired | The race now happens inside the helper (`private_sqlite_files.prepare_batch`), which no patch in this process reaches. That code's races are covered where it can be driven: `Tests/DB/test_private_sqlite.py` (`test_optional_sidecar_disappearing_during_open_is_treated_as_absent`, `test_optional_sidecar_unlinked_after_open_is_treated_as_vanished`, the safe-replacement tests) and `Tests/DB/test_private_sqlite_protocol.py::test_leaf_optional_churn_exhausts_exactly_four_generations`. `unknown_retry` is the in-process allocation accounting retired above. |

**AC2: the branch is kept, because it is the Windows pin path.** The description's premise (`_NOFOLLOW == 0` on Windows) does not hold. `private_paths` takes `os` from `platform_files.os`, which on Windows is `windows_files.WindowsOS()`, not the stdlib module. That facade defines all of these, and `_posix_guards_available` accepts `os.name == "nt"`:
- `O_NOFOLLOW = 0x20000000`, plus `O_DIRECTORY`, `O_NONBLOCK` and `O_NOCTTY`;
- `supports_dir_fd` (open, stat, mkdir, readlink, …) and `supports_follow_symlinks` (stat);
- `geteuid`, `fstat`, `fchmod` and `fsync`.

So on each platform:
- **Windows:** the guard is True and `_WINDOWS_PLATFORM` is True. The descriptor branch is the pin.
- **Linux and macOS:** the helper block returns first, so the branch is never reached there.

Removing the branch would send Windows pins to the stat-only `else`, which holds no descriptor: a weakened check. The `else` itself is reached on no supported platform; it is left as is.

The evidence:
- `test_windows_os_facade_satisfies_the_descriptor_pin_guard` imports `private_paths` under the facade in a child process and gets True; it runs on every platform. NC5, the facade's `O_NOFOLLOW = 0`, turned it red.
- `test_windows_pin_holds_its_descriptors_in_process` (Windows only) asserts that a real pin holds both descriptors in process, with no lease, on the source's identity, and that the job retires. **It was not run: no Windows host here.** It is collected wherever Windows runs `Tests/` (nightly-deep's windows-latest leg). Existing unskipped backup and copy tests in `test_private_sqlite.py` already call this branch on Windows, without asserting it.

**Verification (base origin/dev 78008a0b8b, macOS, Python 3.12.11).**
- The file alone with `-p no:xdist`, at the committed version: 13 passed and 1 skipped (the Windows-only test), three times in a row (11.6 s, 10.8 s, 10.1 s). Three earlier runs, before the never-came-up message, gave the same. None of the logs contains "Operation not permitted". No `private_sqlite_helper_entry` process from this worktree was left behind.
- Before: 37 failed.
- `ruff check --select F` passes on the file, and `Tests/lint/ruff_gate.py` exits 0. `scripts/preflight.sh` (python3.12, through run.sh) passes: "all derived-artifact checks passed".
- Every negative control was a temporary edit to `private_sqlite.py` or `windows_files.py`, restored byte for byte (`git diff --quiet` on `tldw_chatbook/`).
- The test file was also reformatted with `ruff format`.
- Two masking traps were fixed along the way:
  - In capture mode, an assertion failing inside the scope was replaced by the scope's own refusal, which `pytest.raises(AdmissionError)` then swallowed. NC1b exposed it.
  - An assertion inside the pin body became the pin's own error, which hid the line that failed.
- Tests/DB at `-n 4`, eight runs between about 08:58Z and 09:50Z. **Every log contains "Operation not permitted"** (macOS refused reads under `~/Documents` for stretches of 3 to 63 lines a run). By this task's counting rule, then, none of them counts.
  - What they show: no node of this file failed or errored in runs 1 and 3–8.
  - In run 2 (36 refusal lines), one node, `[plain-reaped]`, failed because its pin never came up. The test then hid the pin's error behind the `seen` check. It now raises "the pin never came up" chained from the pin's own error. The node has not failed since.
  - The other reds in those runs are refusals: `PermissionError` reading migration SQL, and inventory AST scans of an empty `Counter()`. They are not in this file, and no product code changed.
  - Totals per run (failed/errors/refusal lines): 13/1/18, 19/3/36, 3/0/9, 5/6/21, 5/1/9, 3/0/3, 3/2/9, 27/6/63, out of about 3,630 tests.
- **AC #3 stays open for one directory run with no refusal in its log.** Everything else it asks for is done.

**Gaps and owner decisions.**
- **Windows in-process pin accounting is untested on Windows.** This covers partial allocation, close uncertainty of parent, traversal and file descriptors, and the `allocation_pending`/`allocation_failures` quarantine. The retired harness was POSIX-only, so it never covered Windows. Proposed follow-up (no id filed): Windows-native tests of that accounting.
- **The same stale pattern elsewhere:** `Tests/TTS/test_profile_configured_source_maintenance.py::test_delegated_backup_pin_uncertainty_survives_repository_close`, 4 nodes, on no lane.
  - It patches `private.os.close` and `_open_artifact_fd` in the parent.
  - Through the helper the backup succeeds, so all 4 fail with `DID NOT RAISE ProfileRepositoryError` (run here, with no refusal in the log).
  - It needs its own task (no id filed): rewrite it against the helper lease as this file does, or retire it.

**AC4: proposed lane lines.** This task edits no workflow. The file is on the bootstrap profile by directory (Tests/DB), so it goes after `Tests/DB/test_private_sqlite_inventory.py` in `pr-fast-lane-arch`, after every sandboxed target. On that Linux lane the helper proofs run, the facade test runs, and the Windows-only test skips. It took about 15 s locally serially.
- `.github/workflows/derived-artifacts.yml`, job `pr-fast-lane-arch`, step "Run the architecture-review tests", directly after `            Tests/DB/test_private_sqlite_inventory.py \`:
  ```
              Tests/DB/test_sqlite_source_pin_lifetime.py \
  ```
- `Tests/CI/test_ci_queue_pressure_contract.py`, `ARCH_REVIEW_TARGETS`, directly after `    "Tests/DB/test_private_sqlite_inventory.py",` (the contract pins the step's exact target list, so both must land together):
  ```
      # TASK-45924: source pin lifetime on the helper path (bootstrap profile).
      "Tests/DB/test_sqlite_source_pin_lifetime.py",
  ```

Files: `Tests/DB/test_sqlite_source_pin_lifetime.py` (rewritten); `_probe` keeps its name and behaviour, since 54 call sites in Tests/TTS import it. `backlog/docs/lessons-testing-evidence.md` gains two entries: a `pytest.raises` around a scope that refuses on exit swallows the assertions inside it, and reading a platform guard through `platform_files.os`.
<!-- SECTION:NOTES:END -->
