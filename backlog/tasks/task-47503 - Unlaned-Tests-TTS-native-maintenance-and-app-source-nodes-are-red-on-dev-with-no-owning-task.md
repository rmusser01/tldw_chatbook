---
id: TASK-47503
title: Unlaned Tests/TTS native-maintenance and app-source nodes are red on dev with no owning task
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 23:50'
updated_date: '2026-12-16 22:52'
labels:
  - tts
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-46516. 81 nodes in six Tests/TTS files are red on dev. No CI lane runs these files: none of them is named in `.github/workflows`, `Tests/CI` or `scripts/ci`. No task or open PR owns them; the local and origin/dev backlogs and the open PRs were searched. Two other Tests/TTS red families are owned elsewhere and are not part of this task: the per-test config redirect (TASK-45911, open PR #4225, which enrolls the Kokoro/Chatterbox suites) and the loose-voice reds (TASK-46506; PR #4204 repairs `test_loose_voice_finite_operations.py`).

Evidence: these six files, run whole CI-like on 2026-12-14 (`RUN_NO_CONFIG_PATH=1`, -n 4, base origin/dev 7badcc9223), gave 81 failed and 366 passed, with no "Operation not permitted" in the log. The same 81 ids were red in a Tests/TTS run with only dev's test code.

Most reds look like the pattern TASK-45924 and TASK-46516 fixed: the test patches an in-process seam (a connection attribute, a descriptor, a wrapped open or close) that the shipped path no longer reaches, because SQLite access now goes through helper processes and admitted connections. The app-source reds may share a second cause that TASK-46516 found in the same directory: the app builds its TTS repository on first use (d0b54f2a6a), so a test that reads the app's objects right after construction sees none. For the voice-bundle nodes the evidence points elsewhere (TASK-46516's review): the lazily built repository does carry `_ConfiguredProfileSource`, but `bind_app_bundle_service` (`TTS/profile_source.py:275-299`) returns silently on any of seven guards (app type, caller frame, `get_user_data_dir` identity, config cache, service type, repository source), and the failing matrix builds its app with `Tests/UI/app_factory._build_test_app`, which patches seams; check which guard declines first.

Each red's message, by file:

**`test_profile_exact_native_maintenance.py` (22)**
- `test_exact_native_close_is_never_replayed[{False,True}-{main,parent,shm,wal}]` (8): `AttributeError: 'AdmittedConnection' object has no attribute 'parent_fd'`
- `test_exact_native_close_is_never_replayed[{False,True}-evidence]` (2): `AttributeError: 'AdmittedConnection' object has no attribute '_evidence_connection'`
- `test_exact_native_close_is_never_replayed[False-live]` (1): `Failed: DID NOT RAISE any of (ProfileRepositoryError, OSError)`; it injects into `owned._connection` and descriptors in process. `[True-live]` passes.
- `test_exact_aggregate_release_keeps_independent_native_hold[False]`, `[True]` (2): `AttributeError: 'AdmittedConnection' object has no attribute 'leases'`
- `test_exact_original_connect_refusal_retires_partial_owner` (1): `Failed: DID NOT RAISE ProfileRepositoryError`
- `test_exact_unreturned_allocation_survives_later_results[main]`, `[optional_wal]` (2): `assert len(allocated) == 1 and os.fstat(allocated[0])` fails (the wrapped allocation is never reached)
- `test_reference_blob_failed_parent_keeps_native_exclusion[False-True]`, `[True-True]` (2): `Failed: DID NOT RAISE sqlite3.ProgrammingError`
- `test_reference_blob_native_retirement_requires_actual_parent_close[False-False]`, `[True-False]` (2): `assert await repo._maintenance_drain(...)` fails
- `test_reference_blob_unreturned_handle_is_retired_by_original_parent[False]`, `[True]` (2): `assert await repo._maintenance_drain(...)` fails

**`test_profile_backup_snapshot_maintenance.py` (9)**
- `test_recovery_descriptor_close_uncertainty_keeps_native_boundary[True-file_sync]`, `[True-parent]`, `[True-temporary]` (3): `assert len(calls) == 1` fails (the injected close is never reached)
- `test_snapshot_close_uncertainty_retains_outer_path[False-False]`, `[False-True]` (2): `ProfileRepositoryError: operation_failed`
- `test_snapshot_close_uncertainty_retains_outer_path[True-False]`, `[True-True]` (2): `ProfileRepositoryError: unavailable`
- `test_repeated_cancellation_keeps_actual_snapshot_native_and_publication_work[False]` (1): `ProfileRepositoryError: operation_failed`; `[True]` (1): `ProfileRepositoryError: unavailable`

**`test_profile_repository_lifecycle.py` (4)**
- `test_rollback_validator_close_failure_retains_exclusive_repository_owner`: `AssertionError: ('migration_failed', [])`; the wrapped `publication._open_exact` is never reached
- `test_backup_destination_applies_central_path_safety_validation`, `test_restore_candidate_applies_central_path_safety_validation`: `Failed: DID NOT RAISE ProfileRepositoryError`
- `test_open_uses_one_worker_for_lease_connection_sql_and_cleanup`: `ProfileRepositoryError: operation_failed`

**`test_profile_sqlite_helper_lifecycle.py` (28)**
- `test_exact_live_policy_precedes_first_sql`, `test_live_policy_does_not_change_initialization_or_immutable_evidence`, `test_rejected_actual_policy_retains_unused_handle_until_close[{False,True}-{get,set}]` (6): `ProfileRepositoryError: schema_corrupt`
- `test_reused_hostile_live_signal_keeps_prior_owners_without_stale_handoff` (1): `assert ProfileRepositoryError('... schema_corrupt') is HostileSignal()`
- `test_live_open_cleanup_preserves_control_and_charged_owner[CancelledError-OperationalError]`, `[CancelledError-SystemExit]`, `[KeyboardInterrupt-OperationalError]`, `[SystemExit-OperationalError]`, `[ValueError-CancelledError]`, `[ValueError-KeyboardInterrupt]`, `[ValueError-SystemExit]` (7): `assert 0 == 1`
- `test_actual_app_retained_repository_exit_preserves_foreign_cohort[{idle,partial,read,write}-1-{abrupt,orderly}]` (8): `FileNotFoundError` on the test's `profiles.sqlite3-wal`
- `test_actual_app_retained_repository_exit_preserves_foreign_cohort[{idle,read,write}-2-{abrupt,orderly}]` (6): `sqlite3.OperationalError: no such table: shutdown_gate`

**`test_profile_service_maintenance.py` (9)**
- `test_original_app_profile_service_drift_refuses_before_sample_io[app_service]`, `[call_shadow]`, `[coordinator]`, `[dependency]`, `[method]`, `[profile]`, `[repository]`, `[selector]` (8): `AssertionError: drifted original app service reached selected native sample`
- `test_original_app_profile_service_drift_refuses_before_sample_io[post_method]` (1): `assert reads == [sample] and not service._sample_evidence` fails

**`test_voice_bundle_maintenance.py` (9)**
- `test_actual_app_bundle_rejects_configured_source_drift[callback]`, `[profile]` (2): `AssertionError: stale actual app source created operation root`
- `test_exact_app_source_relationship_and_cleanup[cleanup_drift]`, `[coordinator]`, `[dependency]`, `[fence]`, `[normal]`, `[receiver]`, `[repository]` (7): `assert type(service._configured_source) is _ConfiguredBundleSource` fails

Until these are fixed, the guarantees these tests name (native close never replayed, uncertain cleanup retained, live policy before first SQL, configured-source drift refused before IO) are not proven on the paths that ship.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed red is traced to its cause commit and fixed on the side that is wrong (test or product), or retired with the reason recorded in the notes
- [x] #2 Each fixed or rewritten node has a negative control that turns it red
- [x] #3 The six files pass alone and in a Tests/TTS run at -n 4; any red left is named with the task that owns it
- [x] #4 Lane entries for the fixed files are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Baseline: run each of the six files whole CI-like (`RUN_NO_CONFIG_PATH=1`, -n 4) and record the per-file counts.
2. Group the 81 reds by cause (code history plus a probe or traceback per group) and record the grouping in the notes.
3. Work cause by cause, test side first: re-inject each test's fault through a seam the shipped path still reaches (the admitted connection's owner `factory`, the configured TTS store path, the repository's own kwargs), or retire a node whose guarantee now ships only on Windows (TASK-46515 owns that path) with the reason recorded.
4. Stop at any product defect: record the evidence, file a task (TASK-47518/47519), and change no product file.
5. One negative control per rewritten guarantee (a temporary product edit, restored and checked with `git diff --quiet`).
6. Verify: each file whole CI-like before and after, Tests/TTS at -n 4, ruff F and the ruff gate, preflight, the light-job selection; propose lane lines for the files that end green.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 81 nodes have a cause. 49 are fixed on the test side, 10 are retired, and 22 are strict-xfailed on an exact product observation owned by two new tasks: TASK-47518 (9 nodes, a product bug) and TASK-47519 (13 nodes, an owner call). No product file changed.

**Grouping by cause.**
| Cause | Commit | Nodes | Outcome |
|---|---|---|---|
| A. The private-SQLite admission seam passes its own `factory=` to `sqlite3.connect`, so a test that patched `sqlite3.connect` to add one raised TypeError before any handle existed (`schema_corrupt`, an empty owner list) | b5251e9a6e | helper lifecycle 14: `exact_live_policy_precedes_first_sql`, `live_policy_does_not_change_...`, `rejected_actual_policy_...` ×4, `live_open_cleanup_...` ×7, `reused_hostile_live_signal_...` | Fixed: `_admit_with_factory` hands the test class to the seam's owner factory (`profile_schema.connect_private_sqlite` / `_connect_registered_sqlite`), which keeps it as the admitted connection's base |
| B. `_build_test_app` redirects the TTS store while it builds the app | 4f6718c7ba | helper lifecycle app-exit 14 (the child's patched getter never reached the app; it opened another file); service drift 9 and bundle 9 (`bind_app_repository` binds no configured source off the configured path, so no drift check armed) | Fixed: the app-exit child sets `app._tts_profile_repository_path`; the service and bundle children use `_configured_test_app()`, which moves the store back to the configured path, and the service child asserts the source is bound |
| C. Product: `_ConfiguredBundleSource.check` reads `tldw_chatbook.app.TTSVoiceBundlePortabilityService`, which the app imports only inside its lazy builder | a2c09daa81 + b5251e9a6e | bundle 9, exposed by B's fix | Stopped: filed TASK-47518; the 9 nodes are strict-xfailed on that AttributeError |
| D. In-process native descriptors ship only on Windows (`_NativeExactCurrentProfileConnection`); off Windows the helper holds main/WAL/SHM and evidence | b5251e9a6e | exact native 12: `never_replayed[*-parent]` ×2, `[*-main/wal/shm/evidence]` ×8, `unreturned_allocation[main/optional_wal]` ×2 | parent: rewritten on the helper owner's one local descriptor (`_parent_fd`); the other 10 retired (below) |
| E. The helper owner's other seams: one aggregate storage lease (`_backup_lease`, not `.leases`), and the exact open connects through `_connect_registered_sqlite`, not `connect_private_sqlite` | b5251e9a6e | exact native 3: `aggregate_release[F/T]`, `original_connect_refusal` | Fixed on those seams |
| F. `;` became a legal filename (TASK-38227) | 94b6cf0713 | lifecycle 2: backup/restore central path safety | Re-pinned on `../..`, which `validate_path_simple` still refuses and the local checks alone accept |
| G. The migration native owner passes `_native`/`_source_outcome` kwargs, which the tests' wrappers did not accept (TypeError before the first stage) | b5251e9a6e | lifecycle 2: `open_uses_one_worker_...`, `rollback_validator_close_failure_...` | Fixed: the wrappers forward them |
| H. Harness: after really closing the selected descriptor, the interceptor kept matching its number; the product's next open (the parent directory in `_worker_open_if_proven_current`) reused it, and that legitimate close counted as a replay (`calls == [10, 10]`). Red only at -n 4: serially the numbering differs and all 6 pass on the base | b5251e9a6e | backup snapshot 3: `recovery_descriptor_close_...[True-*]` | Fixed: the child holds the freed number (dup2 of /dev/null) until the end and asserts nothing closed it |
| I. Product vs test: the helper path replays or never retires an uncertain native SQLite close | b5251e9a6e | exact native 7: `never_replayed[False-live]`, 6 reference-blob nodes; backup snapshot 6: `snapshot_close_uncertainty[*]` ×4, `repeated_cancellation[*]` ×2 | Stopped: filed TASK-47519 (owner call per finding); strict-xfailed on each node's exact observation |

**Retired (10), with the reason.** All are in `test_profile_exact_native_maintenance.py`, written against `_NativeExactCurrentProfileConnection`, which `open_exact_current_profile_store` builds only when `private_paths._WINDOWS_PLATFORM` is true. Off Windows the exact owner is `_ExactCurrentProfileConnection`: the `tts_exact_current` helper holds the store's main file, WAL and SHM, and this process holds the live SQLite handle, one parent-directory descriptor and one storage lease. The 8 `never_replayed[*-main|wal|shm|evidence]` nodes (`'AdmittedConnection' object has no attribute 'parent_fd'` / `'_evidence_connection'`) and the 2 `unreturned_allocation[main|optional_wal]` nodes (the wrapped `os.open` never runs: the helper opens those files) test descriptors this process never opens. The helper's own close uncertainty is covered by `test_profile_sqlite_helper_lifecycle.py::test_helper_reap_retry_does_not_reuse_closed_native_handle` (owner kept, live handle not closed again). The harness (a `SimpleNamespace` copy of `os`, `_probe`) was never run on Windows, and no lane runs Tests/ there (TASK-45924's notes). **Gap:** the Windows native owner's descriptor accounting has no Windows test. TASK-46515 owns only the pin accounting, and this task had no id left to file it.

**Negative controls (AC #2).** Each was a temporary product edit, applied by a script, with the file restored from a saved copy and checked with `git diff --quiet` ("restored clean" every time). No log contains "Operation not permitted".
- A1, drop `configure_native_close_policy(live)` in `_open_helper_exact_current_profile_store`: all 14 cause-A nodes red (`assert [] == [('set', ...)]`, `[False] == [True]`, `DID NOT RAISE`).
- A2, drop `reservation.handoff_retained(helper)`: 12 of the 14 red (`'reaped' == 'still_owned'`, `HelperUnavailableError`), the hostile node included.
- B1, the app-exit children: a dead helper's proof is not rechecked (`_revalidate` returns once the helper has exited): all 14 red; the child exits before `retained`. Two earlier tries stayed green and are recorded as unreached: close skips its revalidation, and cleanup clears `_helper_restart_required`. The loss is sealed earlier, at the first operation after the kill.
- S1, `_ConfiguredProfileServiceSource.check` returns at once: the 8 drift modes red with dev's own message ("drifted original app service reached selected native sample"), `post_method` red at its assertion, `normal` green.
- E1, both validators skip `validate_path_simple`: both path-safety nodes red (`DID NOT RAISE`).
- F2, the repository's lease is released on another thread: the one-worker node red at `len(worker_threads) == 1` (`assert 2 == 1`). F1, the store initialization on another thread, made the product itself refuse (`operation_failed`), so it does not count.
- G3, both the publication's (`_worker_publish_migrated_store`) and the initialization's cleanup-owner retention removed: the rollback node red at `assert repository._migration_cleanup_owners`. Each removal alone (G1, G2) stayed green: the two sites back each other up.
- X1, `_close_directory` does not record a failed close: `never_replayed[*-parent]` red ("definitive cleanup retried uncertain native close" / `DID NOT RAISE`).
- X2, the exact owner swallows an uncertain `_backup_lease.close()`: both aggregate nodes red at `assert not await repo._maintenance_drain(...)`.
- X3, a refused exact open keeps its outer storage lease: the connect-refusal node red ("original pre-resource SQLite refusal leaked exact owner admission").
- R1, `close_descriptor` lets an uncertain close be retried: `recovery_descriptor_close[*-temporary|file_sync]` red at `len(calls) == 1`. R2+R3, neither `close_descriptor` nor `retire` marks a failed descriptor close uncertain: all 6 nodes red at `owner in repo._backup_native_operations and owner.uncertain`; R2 or R3 alone left `parent` green.
- C (TASK-47518, product unchanged): with the two lines that compare `self.app_module.TTSVoiceBundlePortabilityService` deleted as a temporary edit, the 9 bundle nodes pass without their marks (12/12), and with the marks they XPASS(strict) (9 failed), so the marks force their own removal. With that edit plus a `_ConfiguredBundleSource.check` that returns at once, the 8 drift nodes go red and `normal` stays green.

**Stopped at the product (AC #1 not met for 22 nodes).** No product file changed. Both findings are filed with the evidence, and each affected node is strict-xfailed through `_run_known_defect_child` (`Tests/TTS/test_profile_repository_maintenance.py`). That helper raises `KnownProductDefect` only when the child's output shows every expected observation, so a node fails if it passes (XPASS strict) or fails any other way.
- TASK-47518 (product bug, 9 bundle nodes): in the shipped app, the first `_ensure_tts_voice_bundle_service()` on a configured store raises `AttributeError: module 'tldw_chatbook.app' has no attribute 'TTSVoiceBundlePortabilityService'` from `bind_app_bundle_service` -> `_ConfiguredBundleSource.check`. The probe output is in the task. `STTS_Window._load_voice_bundle_service` swallows it ("unavailable"). Because the service was assigned before the binding raised, the next call returns it unbound, without its drift checks. A two-line candidate fix (stop comparing the app module's name) was run only as a temporary edit; what the binding should compare is the owner's call.
- TASK-47519 (owner call, 13 nodes): on the helper path the exact owner replays an uncertain live close (`never_replayed[False-live]`). The cleanup's PASSIVE checkpoint fails with SQLITE_LOCKED while an uncertain reference blob is open, so the parent close never runs and the blob is never retired (6 blob nodes; probed). An uncertain snapshot reader is also kept as a `_ProfileMigrationValidationOwner`, whose `close_sqlite` retries it on `repo.close()`, and a failed restore leaves the store `unavailable` (6 snapshot nodes; probed). `never_replayed[True-live]` passes only because that same checkpoint fails first on the closed handle.

**Verification (base ad05860944, macOS, Python 3.12.11, through run.sh, `RUN_NO_CONFIG_PATH=1`; no log counted below contains "Operation not permitted").**
| File (whole, -n 4) | Before | After |
|---|---|---|
| `test_profile_exact_native_maintenance.py` | 22 failed, 18 passed | 23 passed, 7 xfailed (10 nodes retired) |
| `test_profile_backup_snapshot_maintenance.py` | 9 failed, 34 passed | 37 passed, 6 xfailed |
| `test_profile_repository_lifecycle.py` | 4 failed, 187 passed | 191 passed |
| `test_profile_sqlite_helper_lifecycle.py` | 28 failed, 37 passed | 65 passed |
| `test_profile_service_maintenance.py` | 9 failed, 19 passed | 28 passed |
| `test_voice_bundle_maintenance.py` | 9 failed, 71 passed | 71 passed, 9 xfailed |
| `test_profile_repository_maintenance.py` (helpers added) | 20 passed | 20 passed |
- One whole-file bundle run at load ~44 had one other red, `test_selected_external_path_has_ordinary_declared_admission[export-True]`, which this branch does not touch. Its child exited non-zero, and the `--tb=line` log kept no traceback. It passed 3 of 3 alone at -n 4, and in the whole-file rerun above.
- Tests/TTS at -n 4: 5,491 passed, 88 failed, 99 errors, 61 skipped, 22 xfailed (10:47). None of the 187 red ids is in the seven files this branch changes. All 187 were re-run alone at head: 184 are red again, so they are intrinsic (the Kokoro/Chatterbox config-redirect family is TASK-45911/#4225, the loose-voice family is TASK-46506/#4204, and the rest are other unlaned files). The 3 that passed alone are order-dependent. `test_local_provider_contracts.py::test_higgs_configured_dtype_reaches_pinned_v2_constructor[bfloat16|float32]` fail with `RecoveryRequired: raw_resources_not_retired` after earlier tests in the same process, as TASK-46516 recorded. The same serial order (helper lifecycle, lifecycle, exact native, snapshot, then `test_local_provider_contracts.py`) turned all four Higgs dtype nodes red with this branch's files, and turned the same four red with the four files swapped back to ad05860944 (then restored, `git diff --quiet HEAD -- Tests/`). So it is not this change. `test_profile_store_lock.py::test_spawned_shared_lease_bounds_restore_before_stage_and_rebinds_open` (`'restore_failed' == 'lock_timeout'`, spawned processes at load ~40) passed alone.
- Serially (the lane's flags), each of the six files: exact native 23 passed, 7 xfailed; snapshot 37 passed, 6 xfailed; lifecycle 191 passed; SQLite helper 65 passed; profile service 28 passed; voice bundle 71 passed, 9 xfailed.
- The light job's selection for this branch (`tier_policy.select_changes`, not full): 10 targets, run with `RUN_NO_CONFIG_PATH=1` at -n 4: 489 passed, 22 xfailed, no "Operation not permitted".
- `ruff check --select F` and `ruff format --check` are clean on the seven test files; `Tests/lint/ruff_gate.py` exits 0; `scripts/preflight.sh` passes ("all derived-artifact checks passed").
- Not run: a Linux container. The guarantees are POSIX helper-path ones, and TASK-46516's Linux run of the sibling file passed, but no Linux run of these six files exists yet (the first lane run would be one).
- A note on the earlier -n 4 recovery-descriptor finding: dev's file passes those 6 nodes serially (6 passed) and fails the 3 `[True-*]` at -n 4, as H explains.

**AC #4: proposed lane lines.** This task edits no workflow. All six files use the per-test sandbox: none is in `Tests/conftest.py`'s bootstrap lists or has a `bootstrap_profile` marker, and every config or app read in them happens in a private child with its own `HOME` and `TLDW_CONFIG_PATH`. So they go among the sandboxed targets, after TASK-46516's proposed `Tests/TTS/test_profile_configured_source_maintenance.py` line if that lands first, and otherwise directly after the anchor below. The strict-xfail nodes belong in the lane: a lane run is what forces their marks off once TASK-47518 or TASK-47519 lands.
- `.github/workflows/derived-artifacts.yml`, job `pr-fast-lane-arch`, step "Run the architecture-review tests", directly after `            Tests/Architecture/test_console_message_dom_id_derivations.py \`:
  ```
              Tests/TTS/test_profile_exact_native_maintenance.py \
              Tests/TTS/test_profile_backup_snapshot_maintenance.py \
              Tests/TTS/test_profile_repository_lifecycle.py \
              Tests/TTS/test_profile_sqlite_helper_lifecycle.py \
              Tests/TTS/test_profile_service_maintenance.py \
              Tests/TTS/test_voice_bundle_maintenance.py \
  ```
- `Tests/CI/test_ci_queue_pressure_contract.py`, `ARCH_REVIEW_TARGETS`, directly after `    "Tests/Architecture/test_console_message_dom_id_derivations.py",`. The contract asserts the step's exact list, so both edits land together:
  ```
      # TASK-47503: TTS exact-native, snapshot, lifecycle, SQLite-helper,
      # profile-service and voice-bundle maintenance on the helper path
      # (sandboxed; 13 nodes strict-xfailed for TASK-47519).
      "Tests/TTS/test_profile_exact_native_maintenance.py",
      "Tests/TTS/test_profile_backup_snapshot_maintenance.py",
      "Tests/TTS/test_profile_repository_lifecycle.py",
      "Tests/TTS/test_profile_sqlite_helper_lifecycle.py",
      "Tests/TTS/test_profile_service_maintenance.py",
      "Tests/TTS/test_voice_bundle_maintenance.py",
  ```
- The job's header comment, in its usual form:
  ```
      # TASK-47503: six Tests/TTS maintenance suites on the helper path
      # (sandboxed), on no lane before: 438 tests, 13 strict-xfailed for
      # TASK-47519, about 10 min serially here.
  ```
- Cost, measured serially with the lane's flags (`-p no:xdist --timeout=180`) at load 20-30: exact native 24 s, snapshot 69 s, lifecycle 199 s, SQLite helper 112 s, profile service 74 s, voice bundle 117 s; 595 s in all. The one `pr-fast-lane-arch` run found among the 40 most recent successful runs (2026-12-15 01:29-01:40Z) took 11.1 min of its 20-min cap, so all six together would likely exceed the cap. Owner options: (a) the five child-process files (396 s) in `pr-fast-lane-arch`, with `test_profile_repository_lifecycle.py` (199 s, 191 tests) in a job with headroom; (b) a new job for the six; (c) all six here with a raised cap. Re-measure in CI either way. Not measured on Linux: the helper-path proofs need a POSIX helper, and the child-process nodes import the app cold (8-10 s each on Linux per TASK-46516).
- Coverage limit (as for TASK-46516): `pr-fast-lane-arch` runs only on full-tier runs. On a light-tier PR these files run only when the light job selects them.

**What remains (why the task stays In Progress).** AC #1 is unmet for 13 nodes, all owned by TASK-47519 (the exact-native and snapshot uncertain-close nodes). They are traced and filed but not fixed, because the fix is product-side. Review round 1 fixed TASK-47518's 9 nodes in this branch (below). When TASK-47519 lands, its strict-xfail marks must come off (XPASS(strict) fails the node); then tick AC #1 here.

**Done (2026-12-16).** TASK-47519, in the same PR, fixes the 13 nodes on the product side and removes their strict-xfail marks (no `xfail` is left in `test_profile_exact_native_maintenance.py` or `test_profile_backup_snapshot_maintenance.py`). Every one of the 81 nodes is now fixed or retired, so AC #1 is met. The lane lines above are still a proposal: the owner picks option (a), (b) or (c) in a later workflow change.

Files: `Tests/TTS/test_profile_sqlite_helper_lifecycle.py`, `Tests/TTS/test_profile_service_maintenance.py`, `Tests/TTS/test_profile_repository_lifecycle.py`, `Tests/TTS/test_voice_bundle_maintenance.py`, `Tests/TTS/test_profile_exact_native_maintenance.py`, `Tests/TTS/test_profile_backup_snapshot_maintenance.py`, `Tests/TTS/test_profile_repository_maintenance.py` (new `_configured_test_app`, `_run_known_defect_child`, `KnownProductDefect`), `backlog/docs/lessons-testing-evidence.md` (two entries), `backlog/tasks/task-47518 - ...`, `backlog/tasks/task-47519 - ...` (filed). No product file changed, so the size budgets, Tests/Architecture and the bundle check do not apply.

**Review round 1 (coordinator, 2026-12-15).** Each item is its own commit.
- **TASK-47518 fixed here, by the coordinator's decision (8cbfb4e982).** `_ConfiguredBundleSource.check` drops its read of the `TYPE_CHECKING`-only `tldw_chatbook.app.TTSVoiceBundlePortabilityService`. `bind_app_bundle_service` now clears `_tts_voice_bundle_service` and re-raises when its binding raises, so a failed bind never leaves an unbound service published.
  - The 9 bundle marks are removed and those nodes pass. New regression test: `test_failed_app_bundle_binding_publishes_no_unbound_service`.
  - Controls: C2 (the check accepts everything) turns the 8 drift nodes red; C3 (no clear) turns the new test red; C4 (the clause back) turns 10 red with the AttributeError.
  - Tests/Architecture serially: 2 failed, 1,612 passed. Both reds are base reds: they fail identically with `profile_source.py` reverted.
  - Details are in TASK-47518, now Done. That leaves 13 of the original 81 nodes open, all TASK-47519's.
- **M-1 (75dc1beec0).** TASK-47519 now classifies each finding against ADR-126:
  - 1 (live close replayed) and 3a (snapshot reader close retried via `close_sqlite`) contradict :598 and :1584 (phases 14b/14e). Engineering, mirroring the Windows `attempted_connections`.
  - 2 (BLOB never retired: the pre-close PASSIVE checkpoint fails SQLITE_LOCKED) contradicts ruling98 (:753-755). Engineering.
  - 3b (a failed restore leaves the store `unavailable`; 14e :694-695) is the only owner-or-test question.
- **M-2 (46e8ad1a6d).** Each child now prints its finding's evidence, and each strict-xfail mark requires it as well as the failing line:
  - "exact live close attempt 2";
  - "pre-close checkpoint: OperationalError: database table is locked" (the retained owner's own PASSIVE checkpoint, run only after the drain or the parent close failed; superseded in round 2 by an observation of the product's own cleanup step);
  - "snapshot reader close attempt 2 from close_sqlite";
  - "state after failed run: UNAVAILABLE".

  Checks, each a temporary test edit restored with `cmp`:
  - The 13 marked nodes stay XFAIL.
  - An early injected RuntimeError turned every marked node FAILED: live 1 of 1, BLOB 6 of 6, snapshot 6 of 6.
  - Suppressing only the evidence turned BLOB 6 of 6 and snapshot 6 of 6 FAILED, not absorbed.
- **N-1 (3fd1010fc8).** Filed TASK-47522: the Windows exact native owner's accounting has no Windows test (the 10 retirements; TASK-46515 covers only the source pin).
- **Re-runs (CI-like, `RUN_NO_CONFIG_PATH=1`, -n 4, no "Operation not permitted").**
  - The six files together, three times: 425 passed, 13 xfailed each time.
  - The bundle file whole: 81 passed.
  - The light job's selection from ad05860944: 11 targets (it now samples `Tests/Architecture/test_ctrl_s_binding_contract.py` too), 510 passed, 13 xfailed.
  - `ruff check --select F` is clean, `Tests/lint/ruff_gate.py` exits 0, and `scripts/preflight.sh` passes.
- The lane proposal above still applies. Its comment's "22 strict-xfailed for TASK-47518/TASK-47519" now reads "13 strict-xfailed for TASK-47519", and the bundle file gains one test (438 tests in the six files; 439 after round 2).

**Review round 2 (coordinator, 2026-12-15).**
- **I-1 (f48f95ff4e).** Round 1 left nothing pinning the *original* bundle class: a class substituted before the first build gained a configured source (the reviewer's probe). ADR-126 :868-872 keeps custom constructor routes ordinary. The fix:
  - `voice_bundle_service._ORIGINAL_BUNDLE_SERVICE_CLASS` (as `profile_service._ORIGINAL_PROFILE_SERVICE_CLASS`);
  - `_bind_published_bundle_service` declines, ordinarily, unless the service and the module's name are that class;
  - `_ConfiguredBundleSource.check` also requires it.

  New matrix mode `[substituted_class]` is red on the previous product ("a custom route gained a source") and green now. NC-I1 (the pre-pin bind guard) turns it red with `TTSVoiceBundleError` from the new check clause. TASK-47518's round-1 "pinned three ways" claim is corrected there. `voice_bundle_service.py` has no size row, gains no inventory symbol (a module constant writes nothing), is not in `BUNDLE_MODULES`, and gains no import.
- **M-2 (c528d2be7a).** A comment at the clear-on-failure says why the dropped service is not closed: its construction allocates no native resources. Revisit if that changes.
- **M-1 (60e96183e4).** The BLOB marker's evidence now comes from the product. The child wraps `profile_repository._run_with_restore_progress` and prints the failure of the step the repository runs there: "product cleanup checkpoint_once: OperationalError: database table is locked". The test-run PRAGMA is gone. The other three strings were already product-observed. Checks, each a temporary test edit restored with `cmp`:
  - The six BLOB nodes stay XFAIL.
  - An early RuntimeError gives 10 FAILED.
  - With the observer removed, 6 FAILED and 4 passed: none absorbed.
- **Re-runs (CI-like, `RUN_NO_CONFIG_PATH=1`, no "Operation not permitted").**
  - The six files together at -n 4, three times: 426 passed, 13 xfailed each time (439 tests; the bundle file gains `[substituted_class]`).
  - The bundle file whole: 82 passed.
  - Tests/Architecture serially (`-p no:xdist --timeout=2400`): 2 failed, 1,612 passed, 5 skipped. Both are the base reds already fixed on dev (`_NoteFileNamer.create` owner-inventory drift; `app_lookup_census` UI 1,309 against pin 1,310), with output identical to round 1.
  - Light selection from ad05860944: 11 targets, 511 passed, 13 xfailed.
  - `ruff check --select F` is clean, and `ruff format` adds no hunk (`profile_source.py` keeps base's one).
  - `Tests/lint/ruff_gate.py` exits 0, and `scripts/preflight.sh` passes.
<!-- SECTION:NOTES:END -->
