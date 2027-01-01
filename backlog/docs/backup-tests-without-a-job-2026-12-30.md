# Backup tests that no regular job runs, 2026-12-30

`Tests/Backup_Recovery` holds 492 test files. 399 of them are named in no file under `.github/workflows/`. A pull request runs one of these files only when it changes that test or something close to it. Otherwise a failure is seen only in the complete run in `test.yml`, which last skipped the core tests (2026-10-03). This page says which of them fail on dev, why, and how they could run regularly. It changes no workflow: that is the owner's decision (ADR-366).

**State tested:** dev 0dd8cc6063, on macOS with Python 3.12, from 2026-12-29 to 2026-12-30. Linux was not run. [PR 4623](https://github.com/rmusser01/tldw_chatbook/pull/4623) repairs two of the 399 files, `test_recovery_control_inventory.py` and `test_workflow_census.py`, and adds them to the nightly job. Its repairs were in place during the test, so this page covers the other **397**. When this page was written, dev was at d7cb13ba53, with no change to these tests or to a workflow.

## Result

**In what ran on macOS, no failure means that a backup silently loses data.** Four of the causes are faults or gaps in the app, and for two more this is not decided yet. In each of them the app refuses to go on instead of losing something.

| | Files |
| --- | ---: |
| Passed (six of them skip all their cases on macOS) | 366 |
| Failed, cause already in a task | 13 |
| Failed, cause new | 21 |
| Not run: an open PR repairs them | 4 |
| Not run: hold no test function | 4 |
| **All** (397, and 11 that a workflow names but does not run regularly) | **408** |

The 400 files that ran hold 7,090 cases: 6,857 passed, 128 were skipped and 105 failed. Every failure was repeated alone. 22 of the 105 passed on the repeat: 14 fail only when a certain other file runs before them in the same process (TASK-62617), and 8 fail only when the machine is busy.

## Faults and gaps in the app

| Task | What happens |
| --- | --- |
| TASK-64871, [PR 4635](https://github.com/rmusser01/tldw_chatbook/pull/4635) | Chats and subscriptions in one database file: the app refuses to open the chats from the second start on. The file stays unchanged |
| TASK-62615 (new) | With a workspace open in Settings, the check for unsaved work has no answer, so a backup that has to pause the app is refused |
| TASK-62616 (new) | Reading agent runs inside a settings step is refused. Whether the Console does this today was not established |
| TASK-46502 | With a custom `research_db_path` whose file was never created, a complete backup is refused. The task waits for the owner's decision |
| TASK-46505 (app or test: open) | A restored search index stays refused although it was approved |
| TASK-46500 (app or test: open) | After a crash at one certain step of a restore, two rules disagree about the reason for the refusal. The restore stays blocked either way |

## Causes

New, each with its own task:

| Task | Side | Cases | What |
| --- | --- | ---: | --- |
| TASK-62615 | app | 1 | Settings cannot say whether an open workspace card is saved, so a backup is refused |
| TASK-62616 | app | 11 | An agent-run read inside a settings step is refused with "execution_identity_unavailable" |
| TASK-62617 | test | 14 | Three tests of a failed close leave locks behind and turn later test files red |
| TASK-62618 | test | 9 | Fixed time limits fail nine backup test cases on a busy machine |
| TASK-62619 | test | 6 | Tests that watch who closes a folder handle still expect the close in the function that opened it |
| TASK-62620 | test | 10 | Three lifetime test files write logs to folders that do not exist everywhere |
| TASK-62621 | test | 2 | The parent-close failure test replaces a constructor with one that lacks its newer argument |
| TASK-62622 | test | 3 | The rollback group preview test replaces a function with one that lacks its newer arguments |
| TASK-62623 | test | 2 | The Canvas import test's scope does not say whether the chat is temporary |
| TASK-62624 | test | 1 | The MCP settlement test expects a teardown that a timed-out call no longer starts |
| TASK-62625 | test | 5 | Five review cases expect silence when an MCP approval fails after the user left the page |
| TASK-62626 | test | 3 | A diagnostics test expects a failed note save to be recorded without "immediate" |
| TASK-62627 | test | 2 | Two tests of the sealed-archive hash still expect a charge for every read |
| TASK-62628 | test | 2 | The Console tray layout test expects the workspace search box to be rebuilt |

The new causes were proven by a run in which only that one thing was changed, in memory, and the tests then passed. Two are different. For TASK-62617 and part of TASK-62618, the tests pass alone. For TASK-62625, the run only showed which message the test objects to. The causes that were already in a task were compared by their error text and not proven again, except TASK-43110.

Already in a task:

| Task | Cases | Note |
| --- | ---: | --- |
| TASK-64871, [PR 4635](https://github.com/rmusser01/tldw_chatbook/pull/4635) | 5 | See above |
| TASK-48534, [PR 4496](https://github.com/rmusser01/tldw_chatbook/pull/4496) (draft) | 14 | Tests of the read allowance of a mobile rollback: a stand-in lacks a newer argument (12), a count is out of date (2) |
| TASK-62387, [PR 4628](https://github.com/rmusser01/tldw_chatbook/pull/4628) | 4 | Opening a store loads settings |
| TASK-46502 | 2 | See above |
| TASK-42241 | 2 | The task names no cause. Found now: one test counts how often settings are read and how often readiness is worked out, and the app does both in another rhythm today. In the other, the stand-in for `screen.query_one` lacked `sync_sessions` in one run |
| TASK-46503 | 2 | The test's Console screen is never mounted, so the app cannot rule out unsaved text and refuses |
| TASK-46505 | 2 | See above |
| TASK-46500 | 1 | See above |
| TASK-43110 | 1 | 20 s watchdog in the capture script; passes with 100 s |

One further case, `test_unsaved_editors.py::test_a_settings_form_nothing_stages_counts_until_it_is_saved`, failed once and then passed twice alone. It has no task.

TASK-46190 lists the reds of 2026-12-12. Of its files, `test_restore_container_topology.py`, `test_merged_startup_worker_retirement.py`, `test_runtime_complete_capture.py`, `test_tts_retained_references_roundtrip.py`, `test_note_import_receipts_roundtrip.py` and `test_selected_local_options_roundtrip.py` pass now on macOS.

**Expected on Linux:** `test_compound_chat_source_lifetimes.py` passes here (43 cases), but writes logs straight into `/private/tmp`, a folder that Linux does not have. It is part of TASK-62620.

## Time

The 389 files of the 397 that ran took 1,100 minutes of test time on this Mac, with at most four processes and often at a load above 30. Four cases that the nightly job also runs took 283 s here on a calm machine and 401 s on the Linux runner, without their set-up: the runner is about 1.4 times slower. The nightly "Backup_Recovery owner suites" job needed 43 minutes for 1,176 cases with four workers (2026-12-29).

One complete pass on a GitHub runner with four workers therefore takes somewhere between four hours (scaled by the number of cases) and six and a half (scaled by these times, which a busy Mac made longer). Only a run on Linux can say more. The ten slowest files take a third of it: `test_mobile_owning_transactions.py` alone needs up to 58 minutes of test time.

## Proposal

**One more nightly job that runs one seventh of these files, so that every file runs once a week.**

- **The list makes itself.** The job takes every `test_*.py` in the folder that no workflow file names, sorted, and every seventh of them, starting with the weekday. A new test file is covered without an edit. Today this gives parts of 57 files. When files come or go, the parts shift, so a file can wait a little longer than a week.
- **Exceptions stand in a small list of their own, outside `.github/workflows/`:** tests to leave out, and further files to add. A test that is left out in a workflow file, or only mentioned in a comment there, would take its whole file off the list.
- **Cost:** about 35 to 80 minutes on one runner each night, or four to six and a half runner-hours a week. The parts are uneven (110 to 226 minutes of test time). A limit of 90 minutes for the job may be enough, which the trial run has to show.
- **Time per test:** the usual limit of 300 s is too short. Ten cases of these files that pass took longer here, up to 467 s, so the job needs a higher `--timeout`.
- **Packages:** at least what the two nightly backup jobs install together, `build` and `chromadb` included.
- **No `--maxfail`:** a red test must not hide the others. The release run uses `--maxfail=1` in each of its six slices, so it shows at most six reds at a time.
- **Before it is switched on:** repair or deselect the known reds, otherwise the job is red from the first night. TASK-62617 and TASK-62618 come first, because they make other files red or fail at random. Then run all seven parts once by hand on Linux, where none of this has been tried.

Other ways:

| Way | For | Against |
| --- | --- | --- |
| All files on one night a week, in five parallel jobs | All results at once | Five runners at the same time, when the shared pool is often short |
| Only the fast files every night | Quick answer | The slow ones, mostly for the mobile rollback, stay unseen |
| No regular run, repair before a release | No cost | What happened now: reds stay unseen for weeks |

Eleven further files are named in a workflow but do not run regularly. Six are only in `backup-recovery-qualification.yml`, which is started by hand and has no run on record. `test_default_service_replacement.py` appears only in a comment. Of four files only single tests run. The job above would not pick them up by itself, so they belong on the list of additions.

## All files

Seconds are the test time of the first run on this Mac, mostly on a busy machine. `(new)` marks a task that comes with this page.

| File | Cases | Result | Seconds |
| --- | ---: | --- | ---: |
| `test_absent_sqlite_dependencies.py` | 10 | passed | 24 |
| `test_activation.py` | 22 | passed | 2 |
| `test_activation_agents.py` | 47 | passed | 137 |
| `test_activation_binding.py` | 65 | passed | 23 |
| `test_activation_mcp.py` | 49 | 1 failed: TASK-62624 (new) | 171 |
| `test_activation_mcp_remote.py` | 29 | passed | 66 |
| `test_activation_model_artifacts.py` | 58 | passed | 83 |
| `test_activation_notes.py` | 20 | passed | 48 |
| `test_activation_openai_reconnect.py` | 56 | passed | 126 |
| `test_activation_skills.py` | 25 | passed | 61 |
| `test_actor_pack_boot_physical_ownership.py` | 5 | passed | 48 |
| `test_admission.py` | 45 | passed | 18 |
| `test_admission_closed_gate.py` | 7 | passed | 5 |
| `test_admission_device_renumber.py` | 5 | passed | 4 |
| `test_admission_diagnostics.py` | 9 | passed | 0 |
| `test_admission_evidence_reuse.py` | 39 | passed, 1 skipped | 16 |
| `test_admission_path_resolution.py` | 26 | passed | 26 |
| `test_admission_runtime.py` | 5 | passed | 5 |
| `test_agent_runs_recovery_schema.py` | 36 | passed | 30 |
| `test_agent_worktree_directory_admission.py` | 5 | passed | 7 |
| `test_ancestor_creation_intent_reuse.py` | 4 | passed | 3 |
| `test_archive_group_scope.py` | 12 | passed | 1 |
| `test_archive_hash_buffer.py` | 4 | 2 failed: TASK-62627 (new) | 1 |
| `test_archive_reader.py` | 48 | passed | 15 |
| `test_archive_writer.py` | 34 | passed | 15 |
| `test_audio_history_admission.py` | 4 | passed | 4 |
| `test_audio_history_lock_inventory.py` | 6 | passed | 18 |
| `test_audio_owner_maintenance.py` | 5 | passed | 5 |
| `test_backup_pause_refusal_names_work.py` | 2 | passed | 254 |
| `test_bare_offload_leases.py` | 9 | passed | 24 |
| `test_bare_offload_leases_services.py` | 24 | passed | 139 |
| `test_bootstrap.py` | 31 | passed | 11 |
| `test_bootstrap_registry_reader.py` | 7 | passed | 2 |
| `test_bound_config_companions.py` | 25 | passed | 19 |
| `test_bound_config_siblings.py` | 19 | passed | 76 |
| `test_briefing_audio_dependencies.py` | 15 | passed, 15 skipped | 0 |
| `test_briefing_audio_restore.py` | 1 | passed, 1 skipped | 0 |
| `test_builtin_safety_directory.py` | 19 | passed | 290 |
| `test_caller_cache_retirement.py` | 11 | passed | 68 |
| `test_canvas_policy_maintenance.py` | 12 | passed | 31 |
| `test_canvas_policy_worker.py` | 10 | passed (3 of its tests run every night) | 75 |
| `test_canvas_view_binding_lifetime.py` | 11 | 2 failed: TASK-62623 (new) | 29 |
| `test_capture.py` | 45 | passed | 24 |
| `test_capture_admission.py` | 16 | passed | 3 |
| `test_capture_root_order.py` | 8 | passed | 0 |
| `test_capture_sqlite_materialization.py` | 48 | passed | 86 |
| `test_chachanotes_history_restore.py` | 26 | 2 failed: TASK-64871 (PR 4635) (known) | 197 |
| `test_change_review_revert_retirement.py` | 2 | passed | 31 |
| `test_character_completed_display_memo.py` | 1 | passed | 2 |
| `test_character_current_read_lifetime.py` | 43 | passed | 74 |
| `test_character_known_conversation_refresh.py` | 17 | passed | 58 |
| `test_character_publication_receipt_native.py` | 2 | passed | 4 |
| `test_character_refresh_batch_entry_controls.py` | 10 | passed | 22 |
| `test_character_refresh_batch_source_controls.py` | 16 | passed | 31 |
| `test_character_refresh_finite_batch.py` | 43 | passed | 138 |
| `test_character_scope_check_one_helper.py` | 21 | passed | 62 |
| `test_character_settled_check_loop_cost.py` | 16 | passed | 60 |
| `test_chatbook_reference_relocation.py` | 19 | 2 failed: TASK-62618 (new) | 147 |
| `test_chroma_collection_lifetimes.py` | 15 | passed | 45 |
| `test_citation_credential_coverage.py` | 15 | passed | 47 |
| `test_compound_chat_source_lifetimes.py` | 43 | passed | 105 |
| `test_config_binding_writes.py` | 47 | passed | 336 |
| `test_config_companion_epoch_strict.py` | 1 | passed | 2 |
| `test_config_companion_missing_record_eligibility.py` |  | not run: [PR 4606](https://github.com/rmusser01/tldw_chatbook/pull/4606) repairs it |  |
| `test_config_companion_post_reuse_drift.py` | 1 | 1 failed: TASK-62619 (new) | 2 |
| `test_config_companion_r4_affected.py` | 5 | 5 failed: TASK-62619 (new) | 12 |
| `test_config_companion_review_regressions.py` | 7 | passed | 21 |
| `test_config_file_retirement.py` |  | not run: [PR 4606](https://github.com/rmusser01/tldw_chatbook/pull/4606) repairs it |  |
| `test_config_lock_inventory.py` | 8 | passed | 7 |
| `test_config_native_lock_order.py` | 6 | passed | 13 |
| `test_config_test_support.py` | 14 | passed | 6 |
| `test_console_artifacts_roundtrip.py` | 1 | passed | 92 |
| `test_console_backup_worker_retirement.py` | 67 | 1 failed: TASK-62387 (PR 4628) (known) | 86 |
| `test_console_bounded_layout.py` | 8 | passed | 99 |
| `test_console_browser_service_dictionary.py` | 1 | passed | 9 |
| `test_console_browser_two_scope_finite.py` | 17 | passed | 138 |
| `test_console_canvas_config_order.py` | 15 | passed | 106 |
| `test_console_dispatch_lock_exclusion.py` | 6 | passed | 0 |
| `test_console_guidance_readiness.py` | 2 | 2 failed: TASK-42241 (known) | 23 |
| `test_console_maintenance.py` | 7 | passed | 46 |
| `test_console_progress_timer.py` | 1 | passed | 2 |
| `test_console_projection_config_lifetime.py` | 5 | passed | 12 |
| `test_console_provider_derivation.py` | 7 | passed | 159 |
| `test_console_read_retirement.py` | 9 | passed | 140 |
| `test_console_resume_character_lifetime.py` | 4 | passed | 12 |
| `test_console_tray_layout.py` | 5 | 2 failed: TASK-62628 (new) | 68 |
| `test_console_video_lifetime.py` | 2 | 2 failed: TASK-46503 (known) | 59 |
| `test_context_policy_config_lifetime.py` | 13 | passed | 27 |
| `test_core_dependency_discovery.py` | 4 | passed | 39 |
| `test_core_dictionary_schema.py` | 8 | passed | 56 |
| `test_core_participant_lifetimes.py` | 60 | passed | 35 |
| `test_credential_admission_recovery.py` | 7 | passed | 306 |
| `test_credential_profile_scopes.py` | 8 | passed | 3 |
| `test_crypto.py` | 44 | passed | 19 |
| `test_current_generation_requirements.py` | 12 | passed | 164 |
| `test_data_dir_posture_window.py` | 10 | passed | 1 |
| `test_database_default_spelling.py` | 23 | passed | 1 |
| `test_db_status_maintenance.py` | 8 | passed | 24 |
| `test_default_config_file_lifecycle.py` | 22 | passed | 241 |
| `test_default_profile_selection.py` | 9 | passed | 33 |
| `test_default_service_replacement.py` | 1 | passed (only in a comment) | 569 |
| `test_detached_evidence.py` | 79 | passed | 8 |
| `test_detached_source.py` | 13 | passed, 2 skipped | 0 |
| `test_dictation_maintenance.py` | 10 | passed | 23 |
| `test_directory_metadata_rollback.py` | 15 | 1 failed: TASK-46500 (known) | 118 |
| `test_domain_owners.py` | 88 | 2 failed: TASK-62621 (new) | 103 |
| `test_empty_group_restore.py` | 40 | passed | 334 |
| `test_evals_recovery_migration.py` | 13 | passed | 3 |
| `test_external_partial_reporting.py` | 4 | passed (only in a workflow started by hand) | 5 |
| `test_f9_replacement_unchecked_credentials.py` | 1 | passed | 237 |
| `test_f9_replacement_workflow.py` | 1 | passed | 321 |
| `test_file_inventory.py` | 86 | passed | 39 |
| `test_file_notes_maintenance.py` | 13 | passed | 9 |
| `test_finite_library_workers.py` | 54 | passed | 78 |
| `test_finite_subscription_cache_retirement.py` | 2 | passed | 2 |
| `test_finite_workspace_workers.py` | 27 | passed | 43 |
| `test_first_config_lock.py` | 8 | passed | 1 |
| `test_first_run_restore.py` | 1 | passed | 178 |
| `test_future_selector_registration.py` | 13 | passed | 1 |
| `test_gate_reads_look_now.py` | 11 | passed | 7 |
| `test_generated_media_capture.py` | 1 | 1 failed: TASK-43110 (known) | 44 |
| `test_generated_media_lifetimes.py` | 4 | passed | 72 |
| `test_goal_recovery_schema.py` | 16 | passed | 11 |
| `test_group_capture.py` | 11 | passed | 25 |
| `test_group_cli.py` | 13 | passed | 11 |
| `test_held_sqlite_rollback.py` | 32 | passed | 77 |
| `test_home_notification_retirement.py` | 10 | passed | 13 |
| `test_home_open_task_retirement.py` | 12 | passed | 133 |
| `test_image_edit_maintenance.py` | 5 | passed | 0 |
| `test_inert_extraction_service.py` | 4 | passed | 1 |
| `test_ingest_maintenance.py` | 9 | passed | 7 |
| `test_initial_screen_observation.py` | 8 | passed | 0 |
| `test_installed_validation_maintenance.py` | 7 | passed | 26 |
| `test_isolated_pair_recovery.py` | 4 | passed | 25 |
| `test_isolated_restore.py` | 19 | passed | 288 |
| `test_isolated_synthetic_container.py` | 17 | passed | 13 |
| `test_isolated_tokenizer_container.py` | 26 | passed | 24 |
| `test_isolated_tokenizer_folder_review.py` | 6 | passed | 153 |
| `test_journal_path_validation.py` | 47 | passed | 1 |
| `test_large_recovery_records.py` | 17 | passed | 201 |
| `test_later_created_destinations.py` | 8 | passed | 512 |
| `test_later_failure_diagnostics.py` | 45 | passed | 10 |
| `test_later_rollback.py` | 15 | passed | 240 |
| `test_later_rollback_handoff.py` | 10 | passed | 12 |
| `test_launcher.py` | 33 | passed | 108 |
| `test_lazy_default_owner_discovery.py` | 69 | passed | 3 |
| `test_logging_maintenance.py` | 6 | passed | 1 |
| `test_loop_diagnostics.py` | 5 | passed | 1 |
| `test_manifest_inventory.py` | 13 | passed | 1 |
| `test_mcp_recovery_catalog.py` | 6 | passed | 120 |
| `test_mcp_recovery_catalog_unit.py` | 14 | passed | 3 |
| `test_mcp_recovery_compact.py` | 4 | passed | 63 |
| `test_mcp_recovery_controls.py` |  | not run: [PR 4586](https://github.com/rmusser01/tldw_chatbook/pull/4586) repairs it |  |
| `test_mcp_recovery_native_files.py` | 7 | passed | 0 |
| `test_mcp_recovery_publication.py` | 22 | 5 failed: TASK-62625 (new) | 245 |
| `test_mcp_recovery_review.py` |  | not run: [PR 4586](https://github.com/rmusser01/tldw_chatbook/pull/4586) repairs it |  |
| `test_mcp_retained_history_roundtrip.py` | 1 | passed (only in a workflow started by hand) | 129 |
| `test_mcp_source_lifetimes.py` | 62 | passed | 116 |
| `test_merged_fleet_refusal_cleanup.py` | 4 | passed | 17 |
| `test_merged_service_cache_retirement.py` | 17 | passed | 7 |
| `test_merged_service_producer_maintenance.py` | 43 | passed | 41 |
| `test_merged_startup_worker_retirement.py` | 33 | passed | 202 |
| `test_missing_config_publication.py` | 33 | passed | 23 |
| `test_mobile_artifact_observation.py` | 17 | passed | 1 |
| `test_mobile_builtin_preservation.py` | 11 | passed | 383 |
| `test_mobile_canonical_copy.py` | 2 | passed | 33 |
| `test_mobile_canonical_entry.py` | 8 | passed | 0 |
| `test_mobile_capture_digest_workspace.py` | 16 | passed | 6 |
| `test_mobile_capture_names_budget.py` | 16 | passed | 60 |
| `test_mobile_captured_authority.py` | 27 | passed, 1 skipped | 2822 |
| `test_mobile_captured_authority_custody.py` | 5 | passed, 1 skipped | 593 |
| `test_mobile_captured_authority_generation.py` | 1 | passed | 119 |
| `test_mobile_captured_sqlite.py` | 17 | passed, 1 skipped | 1505 |
| `test_mobile_child_trace_import.py` | 21 | passed | 1711 |
| `test_mobile_chunking_import.py` | 3 | 3 failed: TASK-62387 (PR 4628) (known) | 0 |
| `test_mobile_consolidation_admission.py` | 35 | passed | 676 |
| `test_mobile_consolidation_lifecycle.py` | 57 | passed | 1680 |
| `test_mobile_consolidation_preview.py` | 29 | passed | 82 |
| `test_mobile_content_actors.py` | 21 | passed | 774 |
| `test_mobile_content_backing.py` | 2 | passed | 353 |
| `test_mobile_content_boundaries.py` | 4 | passed | 446 |
| `test_mobile_content_constraints.py` | 2 | passed | 131 |
| `test_mobile_content_graph.py` | 5 | passed | 576 |
| `test_mobile_content_memory.py` | 46 | passed | 591 |
| `test_mobile_content_settings.py` | 22 | passed | 1060 |
| `test_mobile_content_workflows.py` | 13 | passed | 401 |
| `test_mobile_credential_fixture.py` | 6 | passed | 0 |
| `test_mobile_cutover_budget.py` | 5 | passed | 0 |
| `test_mobile_digest_buffer.py` | 16 | 12 failed: TASK-48534 (PR 4496) (known) | 6 |
| `test_mobile_empty_history.py` | 74 | passed | 324 |
| `test_mobile_file_notes_import.py` | 0 | holds no test function |  |
| `test_mobile_held_preview.py` | 8 | passed | 304 |
| `test_mobile_history_capture_inventory.py` | 31 | passed | 37 |
| `test_mobile_history_files.py` | 23 | passed | 1297 |
| `test_mobile_history_revalidation.py` | 18 | passed | 2256 |
| `test_mobile_hybrid_catalog.py` | 3 | 3 failed: TASK-64871 (PR 4635) (known) | 10 |
| `test_mobile_identity_plan.py` | 7 | passed | 923 |
| `test_mobile_import_schema.py` | 45 | passed | 136 |
| `test_mobile_installed_history_config.py` | 46 | passed | 238 |
| `test_mobile_late_budget_recovery.py` | 0 | holds no test function |  |
| `test_mobile_lineage.py` | 4 | passed | 102 |
| `test_mobile_linked_note_capture.py` | 1 | passed | 164 |
| `test_mobile_live_completion.py` | 5 | passed | 160 |
| `test_mobile_mounted_manual.py` | 0 | holds no test function |  |
| `test_mobile_mounted_manual_cleanup.py` | 10 | passed | 1 |
| `test_mobile_native_lineage_semantics.py` | 12 | passed | 1530 |
| `test_mobile_native_operation.py` | 10 | passed, 2 skipped | 1061 |
| `test_mobile_notes_lock_exclusion.py` | 20 | passed | 1 |
| `test_mobile_operation_budget.py` | 9 | passed | 0 |
| `test_mobile_owning_transactions.py` | 28 | 2 failed: TASK-62618 (new) | 3482 |
| `test_mobile_owning_transactions_fix1.py` | 4 | passed | 1064 |
| `test_mobile_plan_manifest.py` | 12 | passed | 608 |
| `test_mobile_preview_lineage.py` | 38 | passed | 13 |
| `test_mobile_private_resume_budget.py` | 1 | passed | 23 |
| `test_mobile_public_consumers.py` | 3 | passed | 356 |
| `test_mobile_public_cutover.py` | 7 | passed, 1 skipped | 1333 |
| `test_mobile_public_enrollment.py` | 12 | 1 failed: TASK-62618 (new) | 343 |
| `test_mobile_public_operator.py` | 3 | 2 failed: TASK-62618 (new) | 297 |
| `test_mobile_restored_observer.py` | 11 | passed | 0 |
| `test_mobile_runs_goals.py` | 7 | passed | 632 |
| `test_mobile_runs_history_limits.py` | 15 | passed | 1183 |
| `test_mobile_runs_preflight.py` | 7 | passed | 797 |
| `test_mobile_runs_selector.py` | 30 | passed | 412 |
| `test_mobile_runs_snapshots.py` | 3 | passed | 338 |
| `test_mobile_safety_distinct_writes.py` | 8 | 2 failed: TASK-48534 (PR 4496) (known) | 3 |
| `test_mobile_safety_geometry.py` | 1 | passed | 219 |
| `test_mobile_safety_parent_groups.py` | 11 | passed | 5 |
| `test_mobile_safety_refusals.py` | 33 | passed | 16 |
| `test_mobile_safety_source.py` | 9 | passed | 340 |
| `test_mobile_schema_matching.py` | 9 | 9 failed: TASK-62617 (new) | 0 |
| `test_mobile_scratch_admission.py` | 0 | holds no test function |  |
| `test_mobile_selector_owners.py` | 22 | passed | 474 |
| `test_mobile_source_control_inventory.py` | 18 | passed | 1938 |
| `test_mobile_source_factoring.py` | 7 | passed | 73 |
| `test_mobile_source_runs24.py` | 6 | passed | 711 |
| `test_mobile_subscriptions_import.py` | 5 | passed | 0 |
| `test_mobile_sync_plan.py` | 19 | passed | 2753 |
| `test_mobile_sync_plan_fix1.py` | 3 | passed | 572 |
| `test_mobile_terminal_event_trees.py` | 10 | passed | 0 |
| `test_mobile_terminal_pricing.py` | 3 | passed | 530 |
| `test_mobile_terminal_pricing_reuse.py` | 11 | passed | 0 |
| `test_mobile_terminal_pricing_shapes.py` | 4 | passed | 0 |
| `test_mobile_trace_plan.py` | 20 | passed | 1721 |
| `test_mobile_workspace_plan.py` | 17 | passed | 1292 |
| `test_model_artifact_maintenance.py` | 11 | passed | 15 |
| `test_model_closure_native.py` | 4 | passed | 0 |
| `test_mounted_console_backup.py` | 3 | passed | 265 |
| `test_native_credential_runner.py` | 145 | passed | 39 |
| `test_native_discovery_sqlite_copies.py` | 26 | passed | 65 |
| `test_native_files.py` | 35 | passed | 2 |
| `test_native_multivolume.py` | 7 | passed, 6 skipped | 2 |
| `test_native_multivolume_replacement.py` | 5 | passed, 5 skipped | 32 |
| `test_native_platform.py` | 14 | passed | 0 |
| `test_navigation_maintenance.py` | 4 | passed | 12 |
| `test_note_import_receipts_roundtrip.py` | 1 | passed | 80 |
| `test_notes_recovery_controls.py` | 10 | passed | 136 |
| `test_notes_recovery_review.py` | 20 | passed | 128 |
| `test_notes_replica_recovery.py` | 18 | passed | 13 |
| `test_observation_window_switch.py` | 47 | passed, 6 skipped | 1 |
| `test_operational_participant_lifetimes.py` | 100 | passed | 59 |
| `test_participant_lifetimes.py` | 32 | 5 failed: TASK-62617 (new) | 15 |
| `test_participants.py` | 16 | 2 failed: TASK-62618 (new) | 19 |
| `test_pause_probe_seen_at_once.py` | 5 | passed | 0 |
| `test_pause_refusals.py` | 13 | passed | 3 |
| `test_persona_observation_budget.py` | 10 | passed | 0 |
| `test_persona_visual_lifetimes.py` | 24 | 5 failed: TASK-62620 (new) | 62 |
| `test_personal_collection_restore.py` | 13 | passed | 31 |
| `test_portable_relocation_resume.py` | 13 | passed | 119 |
| `test_portrait_performance_restore.py` | 1 | passed | 197 |
| `test_preserved_absent_scope.py` | 18 | passed | 76 |
| `test_preserved_group_paths.py` | 39 | passed | 108 |
| `test_profile_catalog.py` | 23 | passed | 1 |
| `test_profile_list_refresh.py` | 3 | passed | 2 |
| `test_profile_open.py` | 27 | passed | 231 |
| `test_profile_requirements.py` | 3 | passed | 53 |
| `test_project_semantic_lifetime.py` | 2 | passed | 31 |
| `test_projection_dependency_lock.py` | 6 | passed | 1 |
| `test_projection_publication.py` | 15 | 2 failed: TASK-46505 (known) | 58 |
| `test_projection_recovery.py` | 22 | passed | 89 |
| `test_prompt_count_admission.py` | 3 | passed | 2 |
| `test_provenance_catalogs.py` | 6 | passed | 2 |
| `test_provider_recovery_native_files.py` | 3 | passed | 0 |
| `test_publication_finalization.py` | 27 | passed | 47 |
| `test_python_age.py` | 63 | passed | 23 |
| `test_qualification_cache.py` | 20 | passed | 1 |
| `test_rag_definition_capture.py` | 4 | passed | 91 |
| `test_rag_definition_credentials.py` | 54 | passed | 24 |
| `test_rag_definition_relocation.py` | 25 | passed | 7 |
| `test_rag_definition_settlement.py` | 11 | passed | 20 |
| `test_rag_discovery.py` | 10 | passed | 10 |
| `test_rag_model_recovery_controls.py` | 11 | passed | 422 |
| `test_rag_pipeline_admission.py` | 6 | passed | 5 |
| `test_rag_profile_admission.py` | 10 | passed | 38 |
| `test_rag_retained_roundtrip.py` | 1 | passed (only in a workflow started by hand) | 109 |
| `test_raw_file_single_flush.py` | 3 | passed, 3 skipped | 0 |
| `test_raw_lock_stream_parent_posture.py` | 2 | passed | 4 |
| `test_raw_lock_stream_preparation.py` | 4 | passed | 8 |
| `test_raw_native_retirement.py` | 9 | passed | 12 |
| `test_raw_parent_preparation.py` | 19 | passed | 13 |
| `test_raw_participant_lifetimes.py` | 55 | passed | 80 |
| `test_raw_pin_evidence_eligibility.py` | 2 | passed, 1 skipped | 1 |
| `test_raw_related_source_preparation.py` | 7 | passed | 11 |
| `test_raw_source_coordinator_io.py` | 10 | passed | 14 |
| `test_reading_lock_inventory.py` | 9 | passed | 12 |
| `test_reconnect_entry_read.py` | 7 | passed | 0 |
| `test_recovered_local_discovery.py` | 9 | passed | 23 |
| `test_recovered_media.py` | 36 | passed | 39 |
| `test_recovered_media_crashes.py` | 2 | passed | 4 |
| `test_recovered_media_details.py` | 17 | passed | 15 |
| `test_recovered_media_direct_messages.py` | 12 | passed | 45 |
| `test_recovered_media_messages.py` | 16 | passed | 68 |
| `test_recovered_media_relocation.py` | 14 | passed | 40 |
| `test_recovery_cli_actions.py` | 3 | passed | 10 |
| `test_recovery_copies.py` | 7 | passed | 43 |
| `test_recovery_model_imports.py` | 1 | passed | 0 |
| `test_recovery_profile_terminal.py` | 5 | passed | 27 |
| `test_recovery_release_gate.py` | 25 | passed (only in a workflow started by hand) | 12 |
| `test_recovery_restart.py` | 15 | passed | 352 |
| `test_recovery_restart_keyring.py` | 8 | passed | 558 |
| `test_recovery_restart_windows.py` | 4 | passed | 0 |
| `test_recovery_service.py` | 31 | passed | 290 |
| `test_related_path_admission.py` | 7 | passed | 2 |
| `test_remaining_sqlite_participant_lifetimes.py` | 84 | passed | 18 |
| `test_replacement.py` | 22 | passed | 161 |
| `test_replacement_abort.py` | 16 | passed | 105 |
| `test_replacement_admission_recovery.py` | 14 | passed | 341 |
| `test_replacement_publication_scopes.py` | 11 | passed | 604 |
| `test_research_staging_discovery.py` | 9 | passed | 1 |
| `test_response_rules_restore.py` | 65 | passed (3 of its tests run every night) | 165 |
| `test_restart_observation.py` | 11 | passed | 12 |
| `test_restore_asset_dependencies.py` | 16 | passed | 12 |
| `test_restore_container_topology.py` | 7 | passed | 17 |
| `test_restore_control_observations.py` | 12 | passed | 3 |
| `test_restore_destinations.py` | 54 | passed | 18 |
| `test_restore_shared_directories.py` | 11 | passed | 1 |
| `test_retained_config.py` | 30 | passed | 49 |
| `test_retirement_finalization.py` | 8 | passed | 70 |
| `test_retirement_only_rollback.py` | 12 | passed | 31 |
| `test_review_restore_credentials.py` | 4 | passed | 902 |
| `test_review_restore_credentials_concurrency.py` | 3 | passed | 1 |
| `test_review_restore_credentials_kept_folders.py` | 2 | passed | 211 |
| `test_rollback_credential_store_classification.py` | 40 | passed | 5 |
| `test_rollback_credentials.py` | 70 | passed | 1201 |
| `test_rollback_dependency_preflight.py` | 7 | passed | 0 |
| `test_rollback_group_scope.py` | 41 | 3 failed: TASK-62622 (new) | 2 |
| `test_rollback_stray_log.py` | 25 | passed | 231 |
| `test_runtime_cache_revisit.py` | 2 | passed | 15 |
| `test_runtime_complete_capture.py` | 5 | passed | 182 |
| `test_runtime_maintenance.py` | 4 | passed | 6 |
| `test_runtime_native_poll.py` | 9 | passed | 14 |
| `test_runtime_owner_capture.py` | 6 | passed | 93 |
| `test_runtime_producer_settlement.py` | 19 | passed | 148 |
| `test_runtime_refusal_readmission.py` | 5 | passed | 22 |
| `test_runtime_startup_handoff.py` | 8 | passed | 99 |
| `test_same_call_admission_dedup.py` | 22 | passed | 14 |
| `test_saved_generation_roundtrip.py` | 6 | passed (only in a workflow started by hand) | 95 |
| `test_scheduler_maintenance.py` | 6 | passed | 10 |
| `test_scheduler_native_pause_intent.py` | 1 | passed | 4 |
| `test_selected_local_options_roundtrip.py` | 18 | passed | 154 |
| `test_selected_owner_absence.py` | 13 | passed | 113 |
| `test_selected_owner_finish.py` | 3 | passed | 244 |
| `test_selective_discovery_scope.py` | 17 | passed | 37 |
| `test_selective_restore_service.py` | 6 | passed | 560 |
| `test_service_storage.py` | 16 | passed | 3 |
| `test_settings_file_participant_lifetimes.py` | 44 | passed | 100 |
| `test_settings_finish.py` | 2 | passed | 162 |
| `test_settings_group_integration.py` | 8 | passed | 4 |
| `test_settings_preservation_evidence.py` | 11 | passed | 5 |
| `test_settings_rag_definition_actions.py` | 17 | passed | 37 |
| `test_settings_rag_group_destination.py` | 7 | passed | 1 |
| `test_settings_worker_retirement.py` | 8 | passed | 50 |
| `test_shared_chatbook_registry.py` | 17 | 1 failed: TASK-46502 (known) | 30 |
| `test_sidebar_source_lifetime.py` | 1 | passed | 3 |
| `test_skills_chatbooks_capture.py` | 19 | passed | 115 |
| `test_skills_chatbooks_lifetimes.py` | 22 | passed | 138 |
| `test_skills_recovery_native_files.py` | 1 | passed | 0 |
| `test_skills_recovery_review.py` | 24 | passed | 259 |
| `test_speech_delivery_maintenance.py` | 9 | passed | 50 |
| `test_speech_initialization_maintenance.py` | 16 | passed | 84 |
| `test_speech_model_lease_drain.py` | 3 | passed | 6 |
| `test_sqlite_inside_config_scope.py` | 12 | 11 failed: TASK-62616 (new) | 11 |
| `test_staged_credential_admission.py` | 9 | passed | 4 |
| `test_startup_config_timing.py` | 29 | passed | 1 |
| `test_startup_owner_retirement.py` | 7 | passed | 95 |
| `test_startup_pending_readmission.py` | 4 | passed | 58 |
| `test_startup_readmission_continuity.py` | 4 | passed | 2 |
| `test_startup_scaffolding_discovery.py` | 42 | passed | 6 |
| `test_startup_timing_diagnostic.py` | 9 | passed | 0 |
| `test_startup_unlock.py` | 33 | passed (1 of its tests runs every night) | 58 |
| `test_storage_ancestry_walk.py` | 8 | passed | 2 |
| `test_storage_initialization_wait.py` | 7 | passed | 17 |
| `test_task22_discovery_contracts.py` | 9 | passed | 9 |
| `test_task37_original_hook_pin.py` | 1 | passed | 1 |
| `test_temporary_media_capture.py` | 35 | passed | 383 |
| `test_thread_diagnostics.py` | 95 | 3 failed: TASK-62626 (new) | 20 |
| `test_tts_producer_maintenance.py` | 13 | passed | 13 |
| `test_tts_profile_lock_inventory.py` | 8 | passed | 80 |
| `test_tts_retained_references_roundtrip.py` | 2 | passed (only in a workflow started by hand) | 148 |
| `test_unsaved_editors.py` | 216 | 1 failed: TASK-62615 (new); 1 failed: passed alone twice, only slow (known) (some of its tests run every night) | 944 |
| `test_visual_cold_import.py` | 2 | passed | 1 |
| `test_visual_identity_lifetimes.py` | 33 | 5 failed: TASK-62620 (new) | 106 |
| `test_windows_acl_fixture.py` | 25 | passed, 3 skipped | 1 |
| `test_windows_admission_evidence_window.py` | 50 | passed, 50 skipped | 0 |
| `test_windows_metadata_prerequisites.py` | 29 | passed, 29 skipped | 0 |
| `test_workflow_recovery_schema.py` | 27 | passed | 160 |
| `test_workspace_probe_source_fallback.py` | 13 | passed | 32 |
| `test_workspace_project_index_owner.py` | 6 | passed | 8 |
| `test_workspace_shadow_roundtrip.py` | 1 | 1 failed: TASK-46502 (known) | 13 |
