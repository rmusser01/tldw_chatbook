---
id: TASK-45911
title: Unlaned test files fail closed under the per-test config redirect
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 09:18'
updated_date: '2026-12-11 12:22'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/conftest.py
  - Tests/Backup_Recovery/config_test_support.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/conftest.py::isolate_test_environment` points `TLDW_CONFIG_PATH` at a per-test directory with `setenv`. The config source imported at collection stays bound to the bootstrap profile, so the config participant admission refuses the first uncached config read with `RecoveryRequired("raw_source_selection_changed")` (since #2642, 24094f23d5, merged 2026-09-16). Files enrolled in the `keep_bootstrap_profile` set avoid this. Files that are not enrolled have failed closed ever since.

No CI lane runs these files, so nobody saw them fail. A 2026-12-11 local sweep of dev 4d35801ee9 found the signature in Tests/Agents (for example, every node but 2 in `test_project_instruction_path_targets.py`; bisected to #2642), Tests/App (`test_submit_library_ingest_job.py`, 34 nodes), Tests/Audio and Tests/Auth_Account. Many more "error == done" run-status assertions in Tests/Agents look like the same error swallowed into a run result.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every test file whose local failures on dev are this signature passes locally, both alone and in its directory's run, and the task notes list each file with its before and after counts
- [x] #2 Each file either keeps the bootstrap profile (enrolled with a comment naming the signature and the evidence) or selects its own config with `select_config_source`, and a file that writes config does not share those writes across tests
- [x] #3 A negative control shows one representative file going red again without its fix
- [ ] #4 Failures in the same files with a different cause are filed or fixed rather than hidden by the enrollment
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Collect every failing file from the finished sweep chunks (sweep2 logs at dev 4d35801ee9).
2. Run each file alone before and after a temporary enrollment, with a probe that records every RecoveryRequired("raw_source_selection_changed") per test node, so swallowed forms ('error' == 'done', refused tools) are attributed by evidence, not by guess.
3. For each signature file, check for config writes or config re-selection; enroll readers in `keep_bootstrap_profile` (one comment per group, per-file before/after counts, dev sha), and move writers or env re-selectors to `select_config_source`.
4. Re-run each fixed file alone and its directory at -n 4; list different-cause failures (alone or not) for filing, fixing only one-line root causes in files already touched.
5. Negative control: drop one representative enrollment, show red, restore.
6. Re-check the sweep folder for newly finished chunks and repeat.
7. Verification: preflight, ruff F, ruff_gate, touched directories at -n 4, Tests/CI, Tests/Backup_Recovery, Tests/Architecture serially (compared with a detached dev worktree).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
In the 13 sweep chunks that had finished, 38 unlaned files failed on dev with the `raw_source_selection_changed` admission signature: 260 red nodes. 37 join `keep_bootstrap_profile`. The 38th, `test_canvas_settings.py`, has one writer node, which now selects its own config with `select_config_source`. 244 of the 260 nodes now pass alone and in their directory. The 16 left are different-cause reds: 10 were already red for another reason and 6 were hidden behind the signature. All are listed below. Three files also needed a test-side fix. **Still open:** AC #1 covers every directory, and the sweep had finished only the chunks under "Sweep coverage". AC #4 waits on filing the different-cause list. The task stays In Progress until both are closed.

**Attribution.** A scratch pytest plugin (never committed) wrapped `RecoveryRequired.__init__` and logged every `raw_source_selection_changed` with its test node and the app frames that raised it. A second hook logged every `_write_raw_cli_config_unlocked` call (dropped for the final runs: by wrapping the writer it turned five `test_hook_permissions.py` nodes red, which pass 83/83 without it). Each candidate file was run alone (`-p no:xdist`) twice on dev 2bb0e6277d (+ the filing commit): once as-is, and once with a temporary enrollment switch (removed before commit). A file counts as this signature only when the probe tied its red nodes to the raise and enrolling removed the raise from them. Most reds were swallowed forms: `assert 'error' == 'done'` (the run's config reads in `run_log.setting`, `ToolCatalog.__init__` and the prompt resolver), a refused tool (`local_tool_provider._default_specs`), pricing fallbacks (`pricing_catalog.__init__`), and FleetChat teardown faults ("parent has N unused turn(s)", the run died before using its scripted turns). The sweep's directory reds and the alone reds were the same node sets: no order dependence.

**Config writes.** None of the 37 enrolled files writes the selected config. In the first group's directory runs, with the write hook on, every write came from files outside the set (`test_hook_permissions.py`, `test_preset_fallback.py`, `test_app_shutdown.py`), and `test_dictation_buffer_duration_persistence.py` asserts the file is untouched. A static check of the later seven found no config writer; `test_canvas_settings.py` writes only the file it now selects.

**Test-side fixes.** `test_bulk_reader_evaluation.py::test_live_entry_point_preserves_configured_model_prices[*]` re-selected config with a bare `TLDW_CONFIG_PATH` setenv, which the admission refuses on either profile; it now uses `select_config_source`. `test_canvas_settings.py::test_canvas_settings_persist_and_reload_from_disk` did the same and then wrote the file; it now uses `select_config_source` too (34/34 alone, not enrolled). AC #4, a different cause in a touched file: six `test_project_instruction_path_targets.py` nodes patch `config.get_cli_setting`; once enrolled they failed with `config_directory_selection_unavailable` from the real sandbox-root lookup (`get_user_data_dir`). The helper now pins `file_operation_tools._resolve_sandbox_config` to a tmp path, as `Tests/Tools/test_glob_grep_files.py` does.

**Per-file counts** (distinct red nodes. Sweep dir = the sweep's directory run on dev 4d35801ee9, whose test trees for these files are identical to 2bb0e6277d. Alone before = `-p no:xdist` on 2bb0e6277d (for the Canvas/Character_Chat/Chat_Grammars group, on this branch before their enrollment; their files are unchanged from 2bb0e6277d). Alone after and dir after (-n 4) = this branch. Nodes = the file's total. The 16 nodes left are the different-cause reds below.)

| File | Sweep dir | Alone before | Alone after | Dir after | Nodes |
|---|---|---|---|---|---|
| `Agents/test_agent_budget_cache_aware.py` | 2 | 2 | 0 | 0 | 11 |
| `Agents/test_agent_runtime_preparation.py` | 1 | 1 | 0 | 0 | 8 |
| `Agents/test_agent_service_on_step.py` | 5 | 5 | 0 | 0 | 5 |
| `Agents/test_agent_service_review_state_scope.py` | 7 | 7 | 0 | 0 | 8 |
| `Agents/test_agent_step_incremental_persistence.py` | 8 | 8 | 0 | 0 | 34 |
| `Agents/test_agents_internal_prompts.py` | 1 | 1 | 0 | 0 | 7 |
| `Agents/test_ask_user_tool.py` | 9 | 9 | 0 | 0 | 13 |
| `Agents/test_bulk_reader_evaluation.py` | 15 | 15 | 0 | 0 | 28 |
| `Agents/test_bulk_reader_preset.py` | 1 | 1 | 0 | 0 | 1 |
| `Agents/test_fleet_pruned_identity.py` | 9 | 9 | 0 | 0 | 11 |
| `Agents/test_fleet_send_to_agent.py` | 15 | 15 | 0 | 0 | 17 |
| `Agents/test_fleet_stop_semantics.py` | 9 | 9 | 0 | 0 | 9 |
| `Agents/test_gate_run_scoping.py` | 1 | 1 | 0 | 0 | 5 |
| `Agents/test_library_name_reservation.py` | 2 | 2 | 1 | 1 | 12 |
| `Agents/test_project_instruction_path_targets.py` | 37 | 37 | 0 | 0 | 39 |
| `Agents/test_run_skill_script_runtime_tool.py` | 3 | 3 | 0 | 0 | 10 |
| `Agents/test_run_webhooks.py` | 8 | 8 | 0 | 0 | 40 |
| `Agents/test_search_run_log_runtime_tool.py` | 4 | 4 | 0 | 0 | 45 |
| `Agents/test_tool_protocol.py` | 1 | 1 | 0 | 0 | 13 |
| `Agents/test_trace_agent_lineage.py` | 7 | 7 | 0 | 0 | 7 |
| `Agents/test_web_search_failure_run.py` | 1 | 1 | 0 | 0 | 1 |
| `Agents/test_workspace_context_note_prompt.py` | 1 | 1 | 0 | 0 | 3 |
| `App/test_submit_library_ingest_job.py` | 34 | 34 | 2 | 2 | 153 |
| `App/test_unhandled_exception_event.py` | 3 | 3 | 0 | 0 | 3 |
| `Audio/test_audio_integration.py` | 1 | 1 | 0 | 0 | 10 |
| `Audio/test_diarizer_local.py` | 6 | 6 | 0 | 0 | 76 |
| `Audio/test_dictation_buffer_duration_persistence.py` | 2 | 2 | 0 | 0 | 2 |
| `Audio/test_dictation_capture_release.py` | 2 | 2 | 0 | 0 | 4 |
| `Auth_Account/test_auth_account_scope_service.py` | 2 | 2 | 0 | 0 | 23 |
| `Auth_Account/test_server_auth_account_service.py` | 2 | 2 | 0 | 0 | 8 |
| `Canvas/test_canvas_settings.py` | 1 | 1 | 0 | 0 | 34 |
| `Canvas/browser/test_canvas_live_repair.py` | 1 | 1 | 1 | 1 | 1 |
| `Canvas/browser/test_canvas_served_flow.py` | 28 | 28 | 12 | 12 | 61 |
| `Canvas/test_hidden_run_scope.py` | 5 | 5 | 0 | 0 | 5 |
| `Canvas/test_integration_diagnostic_privacy.py` | 2 | 2 | 0 | 0 | 4 |
| `Canvas/test_startup_deferral.py` | 15 | 15 | 0 | 0 | 23 |
| `Character_Chat/test_character_generation.py` | 8 | 8 | 0 | 0 | 19 |
| `Chat_Grammars/test_server_chat_grammars_service.py` | 1 | 1 | 0 | 0 | 6 |
| **Total** | 260 | 260 | 16 | 16 | |

**Negative control.** Dropping `test_project_instruction_path_targets.py` from the set turns 31 of its 39 nodes red again, every one `RecoveryRequired: raw_source_selection_changed` (37 on dev; the six nodes now pinned to a sandbox root no longer reach the admission). Restored: 39 passed.

**Different cause, left for filing (reproduce alone unless noted):**

- `Tests/Agents/test_canvas_tool_provider.py::test_real_review_batch_does_not_trust_invalid_canvas_owners[copied|lookalike|disabled|stale]` (4): `reviewed == []`, expected `[("canvas_create",)]`; the call never reaches the ordinary review batch. Already `bootstrap_profile`; no signature raised. Cause not obvious.
- `Tests/Agents/test_denial_provenance.py::test_new_tool_result_field_does_not_shift_subclass_positionals`: `ChildResult(False, "", "failed", None, "child").extra == ""`; a new positional `ToolResult` field shifts subclass positionals.
- `Tests/Agents/test_library_tool_provider.py::test_direct_catalog_lists_all_24_descriptor_tools` and `Tests/Agents/test_library_name_reservation.py::test_library_reservation_is_one_derived_immutable_union`: 21 Library descriptors, the tests pin 24.
- `Tests/Agents/test_local_tool_worker_failure_copy.py::test_goal_stops_after_a_worker_failure_without_confirmed_effects[*]` (14): `termination_reason` is `permission_refused`, expected `unknown_effect`. These nodes also raise the signature (swallowed), but enrolling leaves the same 14 red, so the file is not enrolled; whoever fixes them should re-check the profile.
- `Tests/Agents/test_local_tools_integration.py` (7: the five `test_find_load_path_*`/`test_todo_create_*` nodes and `test_watchlists_progressive_disclosure_load_permission_and_invoke[*]` x2): tool lists now lead with `find_tools`/`load_tools`, and two `'' == ' — '` copy pins. Already `bootstrap_profile`.
- `Tests/Agents/test_workflow_launch_freshness.py::test_exclusion_after_native_preparation_retains_original_unknown_custody`: its child (`Tests/Backup_Recovery/test_home_citation_retirement._run`) exits 1 and `G_EXCLUDED_PATH_RETAINED_ORIGINAL_CUSTODY` is not in the last 7000 chars of the DEBUG-flooded stdout. Already `bootstrap_profile`.
- `Tests/App/test_construct_runtime_imports.py::test_construct_time_runtime_imports_stay_within_the_allowlist`: `TldwCli.__init__` newly imports `tldw_chatbook.Utils.path_programs`, not on the allowlist.
- `Tests/App/test_submit_library_ingest_job.py::TestIngestJobOptionsWiring::test_undispatchable_provider_records_skip_reason`: provider `custom` now resolves to `api_name='custom-openai-api'` instead of a skip reason. Red with and without enrollment; no signature.
- `Tests/App/test_submit_library_ingest_job.py::test_folder_refusal_occurs_before_any_admitted_child`: hidden by the signature until enrolled, then `AttributeError: module 'tldw_chatbook.app' has no attribute 'uuid'`. The uuid use moved to `app_ingest_queue.py` in ee257a709f (TASK-33011, 2026-09-27); patching `tldw_chatbook.app_ingest_queue.uuid` is the likely one-line fix. Not fixed here: the file is enrolled, not edited.
- `Tests/Audio/test_native_duplex_bridge.py` (2 failed, 23 errors), `Tests/Audio/test_native_duplex_stream.py` (28), `Tests/Audio/test_voice_process_core.py::test_exact_native_terminal_preserves_two_transcripts_and_seal_order[False|True]`: environment, the native component is not built here (`KeyError: 'TLDW_NATIVE_DUPLEX_ROOT'`, `No module named 'tldw_voice_aec'`).
- `Tests/Canvas/browser/test_canvas_served_flow.py` (12, enrolled): `test_actual_child_control_refusal_keeps_terminal_usable[snapshot|old-version|absent-broker]` and `test_actual_chatbook_console_finalizes_canvas_create_and_update[normal-False|normal-True|read-publication-False|read-publication-True]` (7, already `bootstrap_profile`-marked): "terminal evidence missing fresh text or visible text-layer repaint: 'CHATBOOK_CANVAS_CREATED'". `test_canonical_adversarial_corpus_stays_in_served_product_route` and `test_mounted_production_authority_renders_and_settles_submit[False|True|failed]` (4, hidden by the signature): "browser traffic escaped trusted Canvas route: request". `test_served_shell_assets_are_declared_for_wheel_and_source_archive`: the served static set now also has `static/qrcodegen.js` and `static/mobile/*`.
- `Tests/Canvas/browser/test_canvas_live_repair.py::test_actual_child_failed_preview_repairs_only_confirmed_unsent_draft` (enrolled, hidden by the signature): the served terminal never shows 'Composer' within 45 s.
- `Tests/Canvas/browser/test_canvas_native_flow.py::test_native_console_create_publication_automatically_opens_browser`: "create publication did not invoke native opener" (0 == 1). `test_real_tool_publication_keeps_same_revision_pin_until_follow` was red once in the -n 4 directory run (5 s visibility timeout, load 7.8) and passes alone: timing.
- `Tests/Canvas/browser/test_canvas_process_restart.py::test_owned_parent_and_all_children_restart_revokes_exact_durable_v2`: "owned process acknowledgement absent: state.json".
- `Tests/Character_Chat/test_world_info_diagnostics.py` (3: `test_diagnostics_classifies_disabled_secondary_and_budget`, `test_high_priority_entry_survives_budget_over_low_priority`, `test_low_book_token_budget_is_honored`): `'skipped:budget' == 'fired'`. `test_dictionary_attachment_index.py::TestParityWithTheOldScan` (2): "used-by diverged for dictionary id 1". `test_visual_identity_assets.py::test_samira_package_data_patterns_are_explicit_and_bounded`: the patterns now lead with `py.typed`.
- `Tests/ChaChaNotesDB` (12; the directory already keeps the bootstrap profile, no signature): "semantic mutation authorization required for message delete / attachment insert" (`test_chachanotes_db_properties.py::TestCascadeAndLinkingProperties::test_hard_deleting_conversation_cascades_to_messages`, `test_chachanotes_db.py::TestMessageAttachmentsTable::test_hard_delete_cascades_attachments`, `test_message_generation_metadata.py::test_cascade_delete_with_message`, `::test_swap_rejects_message_without_position_zero_image`); legacy migrations fail with "'CharactersRAGDB' object has no attribute 'is_memory_db'" (`test_character_persona_runtime_parity.py::test_legacy_v13_rows_default_runtime_and_discovery_metadata`, `test_chat_conversation_parity.py::TestConversationParity::test_legacy_rows_default_to_global_scope_and_null_workspace`, `::test_legacy_character_rows_backfill_character_assistant_identity`); `test_console_dispatch_checkpoint_repository.py` (3: `test_continuation_handoff_failure_rolls_back_both_owners[continuation_write|handoff_delete]` DID NOT RAISE IntegrityError, `test_continuation_handoff_atomically_transfers_ownership_and_sync_intent` CONFLICT, expected COMMITTED); `test_migration_atomicity.py::TestEntryVersionGuards::test_every_migration_step_has_an_entry_version_guard` (v85->v86 onward have no entry-version guard); `test_provider_continuation.py::test_generic_ancestor_edit_atomically_tombstones_all_descendant_checkpoints` (checkpoint payload differs).
- `Tests/Benchmarks/test_console_trace_growth.py::test_console_trace_growth_release_gate[append]`: `TraceSurfaceChangeRefused: unsupported_surface_change` at turn 104. `test_character_qualification_fixture.py` (18 red in the sweep's directory run, "The destination must be below an OS temporary directory") passes 28/28 alone.
- `Tests/Backup_Recovery`: no red node raised the signature (probe over the whole -n 4 run). This branch 194 red nodes, sweep 196, 189 in both. The 5 red only here (`test_mounted_console_backup.py::test_mounted_console_complete_capture_and_resumed_writes[console]`, `test_skills_chatbooks_lifetimes.py::test_actual_content_native_lifetimes[chatbooks]`, `test_startup_readmission_continuity.py::test_config_edit_keeps_native_bound_startup`, `::test_native_startup_completion_waits_without_timer_polling[False|True]`) pass alone. The 7 red only in the sweep are all `test_raw_related_source_preparation.py`. This is the directory-run interference TASK-45910 tracks; the largest red files are `test_rag_definition_relocation.py` (20), `test_activation_mcp.py` (16), `test_mcp_recovery_controls.py` (15), `test_briefing_audio_dependencies.py` (15 errors) and `test_guarded_raw_evidence_reuse.py` (13).

**Sweep coverage.** Finished when this branch was cut (sweep of dev 4d35801ee9, non-UI directories, Architecture/Performance excluded): ACP (8 passed), Actor_Packs (242 passed), Agents, App, Audio_Services (34 passed), Audio, Auth_Account, Backup_Recovery, Benchmarks, Canvas, ChaChaNotesDB, Character_Chat, Chat_Grammars. Pending: Chat (running at 04:10 PST) and every directory after it alphabetically. AC #1 is not closed until those are swept and any signature file there is fixed the same way.

**Verification.** Preflight passed. `ruff --select F` is clean on every changed .py. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, baseline 1099). Tests/CI at -n 4 on the final head: 2449 passed, 2 skipped. Directory runs at -n 4, load 6 to 19, with every red listed above: Tests/Agents 29 failed, 5856 passed; Tests/App 3 failed, 411 passed; Tests/Audio 33 failed and 23 errors, 1662 passed (native duplex environment, plus one `test_duplex_transport.py::test_dropped_route_awaitable_still_owns_native_teardown` red at load 18.9 that passes 68/68 alone); Tests/Auth_Account 31 passed; Tests/Canvas 16 failed, 1214 passed; Tests/Character_Chat 6 failed, 1266 passed; Tests/Chat_Grammars 14 passed; Tests/Backup_Recovery 179 failed and 15 errors, 7385 passed (sweep: 181 and 15). Tests/Architecture serially (`-p no:xdist --timeout=2400`): base 2bb0e6277d + 7c8d531053 1609 passed, 5 skipped; head 8871c118f7 1609 passed, 5 skipped. No failures either side, so no size-ratchet row was re-pinned.
**Filed (coordinator, 2026-12-11).** The different-cause reds from the 13 finished chunks are filed by area: TASK-45915 (Agents), TASK-45916 (App), TASK-45917 (Canvas browser), TASK-45918 (Character_Chat), TASK-45919 (ChaChaNotesDB), TASK-45920 (Benchmarks trace growth). Audio native duplex stays unfiled: the native component is built only by the voice release workflow. The Backup_Recovery directory-run interference is TASK-45910. AC #1 and #4 stay open for the chunks after Chat_Grammars, which the sweep has not finished.

### Continuation (2026-12-11/12, branch `arch/unlaned-config-reds-2`, base dev 9fa0329ed0)

Scope: the 55 directories left by the first half. Done: 41 directories plus the 81 files directly under `Tests/` (commit 65f79f0ee7) and 12 more directories (commit f33ba9ea24). **Not done: `Tests/Chat`.** Its before-run was stopped at 36% (load near 50, over two hours to go) and nothing in it was edited.

**Method.** I used the first half's probe, which only logs, plus a seeded shuffle of module, then class, then function. pytest-randomly is not installed in the venv, so the probe does the shuffling. "Before" is an unshuffled `-n 4` run on the unedited tree at 9fa0329ed0. "After" is two shuffled `-n 4` runs with the block, seeds 11 and 4242. "Alone" means each red file run by itself with `-p no:xdist`.

**Enrollment.** One self-contained block sits above `isolate_test_environment` in `Tests/conftest.py`, and `keep_bootstrap_profile` gains one predicate line.
- 44 directories enroll whole, matched on the first path component under `Tests/`.
- 73 files enroll one by one. Three of them sit directly under `Tests/`. The other 70 are in TTS, Notes, RAG, Subscriptions and Local_Ingestion. Enrolling those five directories whole broke files that never had the signature. In one shuffled run, `TTS/test_profile_reference_repository.py` went from 1 red to 78. In-file teardown errors and database errors appeared in the other four directories.
- 12 files stay out (`_T45911_NOT_ENROLLED`), each with its reason on its line.

**Writers (deviation from the brief).** Some enrolled tests do write the shared config:
- ProductionApp app start-up (`_stamp_new_profile_library_lifecycle`)
- settings saves
- `RuntimePolicy/test_runtime_policy_full_app.py`
- `Skills/test_skills_library_flow.py`
- `RAG/test_first_run_import.py`
- `Web_Scraping/test_search_backend_settings.py`
- `Tools/test_file_tool_sandbox.py`

The probe saw `_restore_bootstrap_profile_config` (TASK-36478) write the bytes back at teardown after every such write: 102 of 107 writer nodes in G3 and 10 of 10 in G2. The other 5 (Widgets settings panels) restore through their own `isolated_config` fixture, and they wrote the bootstrap config before enrollment as well. So no write is shared across tests, and these files stay enrolled. Taking them out brings the signature back. `select_config_source` does not work for full-app tests: the Live trash test shows modules that bound a config function at import fail with `config_source_not_installed`. If you want them out anyway, add one `_T45911_NOT_ENROLLED` line per file.

**Test-side fixes.** Every bare `TLDW_CONFIG_PATH` setenv in these files now calls `select_config_source`, passing the namespaces of any modules that bind config at import:
- Utils: `test_config_api_key_resolution`, `test_config_import_hygiene` (three sites), `test_config_nested_settings`
- Library: `test_library_collections_config`
- Live: `test_library_media_trash_paging_closeout`
- QA: `test_console_notes_workspace_uat`, `test_console_watchlists_workflow_uat`
- RuntimePolicy: `test_server_context_provider`
- Skills: `test_skill_script_service`
- Widgets: `test_console_endpoint_template_params`
- integration: `test_first_run_pocket_tts_flow`
- Tests root: `test_user_data_dir_isolation`
- Local_Ingestion: `test_transcription_config_reaches_backend`
- RAG: `test_active_config_resolution`
- TTS: `test_stts_settings_reconfiguration`, `test_studio_preferences`
- Tools: `test_shared_search_backend`, `test_web_deep_search`
- Web_Scraping: `test_deep_search_pipeline`

Separately, `Skills/test_skill_script_service.py::test_plan_for_script_does_not_read_the_whole_file_into_memory` now unpatches `Path.read_bytes` and `Path.open` before teardown. The bootstrap restore reads through those methods, so the patch would otherwise fail the restore.

**Per-directory counts.** Each cell is distinct red nodes, with the signature count in brackets. "Before" is the unshuffled `-n 4` run. A is seed 11 and B is seed 4242.
- G3: ROOT is the 81 files directly under `Tests/`. Audio, Auth_Account, Chat_Grammars and Live are not enrolled.
- G2: Tools A and B are reruns of `Tests/Tools` alone after it went back to directory level.
- G2 TTS: A still had the nine backend files below enrolled; B is the final state, with them out.

| Directory | Before (sig) | After A | After B | Nodes |
|---|---|---|---|---|
| Audio | 55(0) | 55(0) | 57(0) | 1725 |
| Auth_Account | 0(0) | 0(0) | 0(0) | 31 |
| Chat_Grammars | 0(0) | 0(0) | 0(0) | 14 |
| Collections | 1(1) | 0(0) | 0(0) | 15 |
| Diarization | 2(2) | 0(0) | 0(0) | 26 |
| Evals | 64(56) | 2(0) | 6(0) | 937 |
| Evaluations_Interop | 1(1) | 0(0) | 0(0) | 46 |
| External_Connectors | 1(1) | 0(0) | 0(0) | 10 |
| Feedback | 1(1) | 0(0) | 0(0) | 15 |
| integration | 40(33) | 19(0) | 19(0) | 164 |
| Internal_Prompts | 15(1) | 13(0) | 13(0) | 88 |
| Library | 47(42) | 9(0) | 8(0) | 4189 |
| Live | 8(1) | 8(0) | 8(0) | 591 |
| LLM_Calls | 7(3) | 4(0) | 4(0) | 2560 |
| MCP | 45(10) | 20(0) | 21(0) | 2081 |
| MCP_Governance | 1(1) | 0(0) | 0(0) | 14 |
| Media | 5(5) | 0(0) | 0(0) | 358 |
| Outputs | 1(1) | 0(0) | 0(0) | 12 |
| ProductionApp | 35(31) | 19(0) | 17(0) | 106 |
| QA | 8(4) | 7(0) | 7(0) | 90 |
| RAG_Admin | 21(21) | 0(0) | 0(0) | 89 |
| RAG_Eval | 4(1) | 3(0) | 3(0) | 372 |
| Research | 8(8) | 1(0) | 0(0) | 268 |
| ROOT | 49(33) | 43(0) | 45(0) | 1164 |
| RuntimePolicy | 33(32) | 1(0) | 1(0) | 445 |
| Scheduling | 54(46) | 9(0) | 11(0) | 1130 |
| Server_Runtime | 2(2) | 0(0) | 0(0) | 13 |
| Skills | 52(49) | 6(0) | 5(0) | 602 |
| STT | 36(35) | 1(0) | 1(0) | 946 |
| Study_Interop | 2(2) | 0(0) | 0(0) | 146 |
| Sync_Interop | 3(2) | 1(0) | 1(0) | 680 |
| Text2SQL_Interop | 1(1) | 0(0) | 0(0) | 12 |
| Tools_Interop | 1(1) | 0(0) | 0(0) | 10 |
| Translation | 1(1) | 0(0) | 0(0) | 11 |
| User_Governance | 1(1) | 0(0) | 0(0) | 10 |
| Utils | 40(36) | 76(2) | 12(0) | 2616 |
| Web_Scraping_Interop | 1(1) | 0(0) | 0(0) | 11 |
| Web_Server | 1(1) | 0(0) | 0(0) | 335 |
| WebClipper | 1(1) | 0(0) | 0(0) | 11 |
| Widgets | 15(9) | 9(0) | 8(0) | 884 |
| Workspaces | 11(7) | 9(0) | 28(0) | 1118 |
| Writing_Interop | 1(1) | 0(0) | 0(0) | 58 |

| Directory | Before (sig) | After A | After B | Nodes |
|---|---|---|---|---|
| Chatbooks | 76(76) | 15(0) | 19(0) | 774 |
| Chunking | 300(298) | 2(0) | 3(0) | 885 |
| Event_Handlers | 17(17) | 0(0) | 0(0) | 57 |
| Local_Ingestion | 158(158) | 5(0) | 10(0) | 487 |
| Notes | 169(162) | 52(0) | 56(0) | 4247 |
| RAG | 189(186) | 9(0) | 15(0) | 1023 |
| RAG_Search | 99(98) | 4(0) | 6(0) | 528 |
| Subscriptions | 221(206) | 37(0) | 47(0) | 1094 |
| Tools | 218(213) | 33(7) | 36(6) | 2535 |
| Transcription | 69(44) | 43(0) | 43(0) | 237 |
| TTS | 357(224) | 307(0) | 328(144) | 5772 |
| Web_Scraping | 125(125) | 22(0) | 20(0) | 387 |

**Isolation.** No shuffled run shows a bootstrap write that outlives its test. Results by group:
- **G3.** Seed 11 had 2 signature reds, both in `test_config_import_hygiene.py`, fixed afterwards. Seed 4242 had 0. All 101 red or edited files were then run alone, and none showed the signature. Three enrollment-induced reds came up and were handled:
  - `MCP/test_permission_store.py` patches `Path.read_bytes` past the restore, so it is unenrolled.
  - `Utils/test_optional_deps.py` asserts that the redirect raises, so it is unenrolled.
  - The `test_skill_script_service.py` teardown, fixed as described above.

  Reds that pass alone are order effects of the shuffle:
  - `Utils/test_startup_polish_regressions.py` (65): the process-global splash `EFFECTS_REGISTRY` is emptied.
  - `test_effective_config_path_memo.py`
  - `Research/test_local_research_engine.py` (module-global counter)
- **G2.** Not checked alone; see Environment. The shuffled runs show no signature except in the files left out on purpose.

**Negative control.** I deleted the `RAG_Admin` line from `_T45911_DIRECTORIES` and ran `Tests/RAG_Admin` at `-n 4`: 21 failed and 68 passed, and all 21 had the signature (21 before). With the line restored, 89 passed.

**Signature reds still red (AC #1 still open):**
- `Tests/Chat`: not done.
- Nine TTS backend files, 144 nodes, left unenrolled: `chatterbox_initialization_lifecycle`, `chatterbox_validation`, `higgs_validation`, `kokoro_download_hardening`, `kokoro_encoded_audio_limits`, `kokoro_encoded_audio`, `kokoro_onnx_lifecycle`, `kokoro_pytorch_runtime` and `kokoro_validation`. Under the shared profile they fail `raw_resources_not_retired` instead. The cause is that `kokoro.py:337` reads config inside a `loose_voice_lifetime` scope (`config_participants.py:541`).
- `Tools/test_local_tool_sensitive_paths.py`, 6 nodes, left unenrolled: its credential-path tests collide in the shared HOME.
- Enrolled, but now failing at the directory guard (`config_directory_selection_unavailable` / `_changed`) because the tests mock `get_cli_setting` / `get_user_data_dir`:
  - `test_database_path_privacy.py` (23)
  - `test_prompt_dump_storage.py` (4)
  - `Utils/test_embedding_cache_path.py` (1)
  - `Skills/test_skill_script_service.py::test_scratch_root_inside_skill_directory_is_rejected`
- Left with a different cause after `select_config_source`:
  - `QA/test_console_notes_workspace_uat.py`: no local provider is composed.
  - `Live/test_library_media_trash_paging_closeout.py`: `TTS/adapter_bootstrap.py:118` still holds the old config source.
  - `integration/test_first_run_pocket_tts_flow.py`: `_VoiceFlowApp` has no `audio_output`.
- Order-dependent signature in files not enrolled, under shuffling only: `Tools/test_workspace_tool_executor.py::test_parent_exclusions_survive_root_replacement_and_worker_env_stripping`, raised in its worker child.

**Different cause (AC #4 still open).** 1037 node entries are listed in `.worktrees/_arch-sdd/unlaned2-different-cause.md`: 353 in G3, 637 in G2 and 47 in Tools. Each entry gives the E line, whether the node failed alone, and a cause marked EVIDENCE or GUESS. None were filed or fixed here. The three #4092 WindowsPath nodes are listed as fixed by #4092 and are not enrolled.

**Environment.** From about 00:20Z on 2026-12-12, macOS refused reads under `~/Documents` in bursts (`PermissionError: [Errno 1] Operation not permitted`). This broke several long runs: G2 pass B once, Tools pass B twice, and preflight. Some G2 reds are EPERM, and the list marks them.

**Lane candidates.** These directories had 0 reds in both shuffled runs: Collections, Diarization, Evaluations_Interop, External_Connectors, Feedback, MCP_Governance, Media, Outputs, RAG_Admin, Server_Runtime, Study_Interop, Text2SQL_Interop, Tools_Interop, Translation, User_Governance, Web_Scraping_Interop, Web_Server, WebClipper, Writing_Interop and Event_Handlers. Research had 1 red in one run and 0 in the other.
**Verification (continuation).**
- `ruff check --select F` on the 20 changed .py files: 7 findings, all in `Tests/Web_Scraping/test_deep_search_pipeline.py`. Dev 9fa0329ed0 has the same 7 in that file.
- `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, baseline 1099).
- `Tests/CI` at `-n 4`: 2450 passed, 2 skipped.

Not completed, because of the EPERM bursts:
- `./scripts/preflight.sh`: every try failed on files it could not read, with 8 to 11 `Operation not permitted` lines each.
- `Tests/Backup_Recovery`: stopped at 16% on both the branch and dev after 25 minutes. The block enrolls nothing under Backup_Recovery.
- `Tests/Architecture` on this branch: collection was refused twice.

The dev baseline for Architecture is complete. A clean worktree at 9fa0329ed0, run serially, gave 41 failed, 5 errors and 1563 passed at load 20-50.
<!-- SECTION:NOTES:END -->
