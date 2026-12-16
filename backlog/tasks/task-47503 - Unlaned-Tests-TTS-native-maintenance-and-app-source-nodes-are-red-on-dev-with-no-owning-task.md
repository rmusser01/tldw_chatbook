---
id: TASK-47503
title: Unlaned Tests/TTS native-maintenance and app-source nodes are red on dev with no owning task
status: To Do
assignee: []
created_date: '2026-12-14 23:50'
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
- [ ] #1 Each listed red is traced to its cause commit and fixed on the side that is wrong (test or product), or retired with the reason recorded in the notes
- [ ] #2 Each fixed or rewritten node has a negative control that turns it red
- [ ] #3 The six files pass alone and in a Tests/TTS run at -n 4; any red left is named with the task that owns it
- [ ] #4 Lane entries for the fixed files are proposed
<!-- AC:END -->
