---
id: TASK-45911
title: Unlaned test files fail closed under the per-test config redirect
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 09:18'
updated_date: '2026-12-13 02:20'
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

**Verification.** Preflight passed. `ruff --select F` is clean on every changed .py. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, baseline 1099). Tests/CI at -n 4 on the final head: 2449 passed, 2 skipped. Directory runs at -n 4, load 6 to 19, with every red listed above: Tests/Agents 29 failed, 5856 passed; Tests/App 3 failed, 411 passed; Tests/Audio 33 failed and 23 errors, 1662 passed (native duplex environment, plus one `test_duplex_transport.py::test_dropped_route_awaitable_still_owns_native_teardown` red at load 18.9 that passes 68/68 alone); Tests/Auth_Account 31 passed; Tests/Canvas 16 failed, 1214 passed; Tests/Character_Chat 6 failed, 1266 passed; Tests/Chat_Grammars 14 passed; Tests/Backup_Recovery 179 failed and 15 errors, 7385 passed (sweep: 181 and 15). Tests/Architecture serially (`-p no:xdist --timeout=2400`): base 2bb0e6277d + 7c8d531053 (landed as de7917793d) 1609 passed, 5 skipped; head 8871c118f7 (landed as 2f81ad6d21) 1609 passed, 5 skipped. No failures either side, so no size-ratchet row was re-pinned.
**Filed (coordinator, 2026-12-11).** The different-cause reds from the 13 finished chunks are filed by area: TASK-45915 (Agents), TASK-45916 (App), TASK-45917 (Canvas browser), TASK-45918 (Character_Chat), TASK-45919 (ChaChaNotesDB), TASK-45920 (Benchmarks trace growth). Audio native duplex stays unfiled: the native component is built only by the voice release workflow. The Backup_Recovery directory-run interference is TASK-45910. AC #1 and #4 stay open for the chunks after Chat_Grammars, which the sweep has not finished.

### Continuation (2026-12-11/12, branch `arch/unlaned-config-reds-2`, base dev 647f3e6484)

Scope: the 55 directories left by the first half. Done: 37 directories and three files directly under `Tests/` (commit bc2251b0bb), then 7 more whole directories and the files of 5 more directories (commit c1d0c2f3b5). The review rounds below revised both. **Not done: `Tests/Chat`.** Its before-run was stopped at 36% (load near 50, over two hours to go) and nothing in it was edited.

**Enrollment.** One block sits above `isolate_test_environment` in `Tests/conftest.py` (from line 1613), `keep_bootstrap_profile` gains one predicate line, and `pytest_runtest_teardown` (line 331; the restore call is at 350) runs the block's profile restore.
- 43 directories enroll whole, matched on the first path component under `Tests/`.
- 68 files enroll one by one: 2 directly under `Tests/` (`test_database_path_privacy.py`, `test_websearch_config.py`) and 66 in Local_Ingestion (12), Notes (5), RAG (19), Subscriptions (21) and TTS (9). Enrolling those five directories whole broke files that never had the signature: in one shuffled run `TTS/test_profile_reference_repository.py` went from 1 red to 78, and the other four showed in-file teardown and database errors.
- 13 files in enrolled directories stay out (`_T45911_NOT_ENROLLED`), each with its reason on its line.
- `_t45911_restore_profile_state` records the eight kinds of shared-profile state file and the paths under three directory trees before each enrolled test. Once the test's fixtures are torn down, `pytest_runtest_teardown` puts those files back and removes every path the test added under the trees (finding 2 below, review rounds 2 to 4). A file under a tree that a test changes or deletes is not restored.

**Shared profile.** Enrolled tests share their xdist worker's bootstrap profile (config, HOME, data directory). The guarantee: after every enrolled test, the config bytes and the state files the block lists are handed back, every path the test added under the listed trees is removed, and test-side writes elsewhere go to the test's own tmp path or are removed. A file under a tree that a test changes or deletes is not restored. Rows in the shared databases are not restored (see below). `_restore_bootstrap_profile_config` (TASK-36478) restores the config bytes. A scratch pytest plugin (never committed) snapshots the worker's bootstrap root around every test. The first version of this paragraph said every other kind it reported had been fixed; the second review reproduced leftovers it had missed (review round 2, I1). Since the round-2 fixes, a probe over every enrolled entry, re-run on the entries fixed after it, finds only these left, on purpose:
- rows in the profile's shared databases. Full-app tests create those databases and write to them. The second re-review's probe saw these change:
  - `tldw_chatbook_subscriptions.db` 25 times, library collections 20, `agent_runs.db` 17, ChaChaNotes 4 and prompts 3;
  - workspaces, media and RAG indexing once each.

  Most of the writes come from `ProductionApp/test_chat_composition_retirement.py`, `ProductionApp/test_app_unhandled_exception_keepalive.py`, `RuntimePolicy/test_runtime_policy_full_app.py` and `ProductionApp/test_personas_library_root_state.py`. They are left on purpose: many bootstrap_profile tests already write them, and swapping a SQLite file back under connections the app may still hold is not safe. A test here cannot rely on those tables starting empty;
- lock files (`config.toml.lock`, and the flock `.instance.lock`: the lock is the flock, not the file);
- the app log;
- empty directories the app creates on first use. These are `rag_profiles`, `research_paste_staging`, `actor_pack_imports`, `llamacpp_snapshots`, `models/managed`, `models/embeddings`, `temp/chatbooks`, `temp/imports`, `chromadb`, `projection-dependencies` and `tool_sandbox`, and they hold no data.

**Config writers.** Some enrolled tests write the shared config: ProductionApp start-up (`_stamp_new_profile_library_lifecycle`), settings saves, `RuntimePolicy/test_runtime_policy_full_app.py`, `Skills/test_skills_library_flow.py`, `RAG/test_first_run_import.py` and `Web_Scraping/test_search_backend_settings.py`. The first pass's write hook saw `_restore_bootstrap_profile_config` write the bytes back at teardown after every such write: 102 of 107 writer nodes in one group and 10 of 10 in the other. The other 5 (Widgets settings panels) restore through their own `isolated_config` fixture. So these files stay enrolled. `select_config_source` does not work for full-app tests: modules that bound a config function at import fail with `config_source_not_installed` (the Live trash test needed every loaded consumer rebound, finding 5).

**Test-side fixes (first pass).** Every bare `TLDW_CONFIG_PATH` setenv in these files now calls `select_config_source`, with the namespaces of the modules that bind config at import:
- Utils: `test_config_api_key_resolution`, `test_config_import_hygiene` (three sites), `test_config_nested_settings`
- Library: `test_library_collections_config`
- Live: `test_library_media_trash_paging_closeout`
- QA: `test_console_notes_workspace_uat`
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

### Review round (2026-12-12)

An independent review raised seven findings. Each was checked, then fixed as follows.

1. **Vacuous HOME guard.** `Tests/test_user_data_dir_isolation.py:59` now selects the config source before HOME changes. The selection re-executes config.py, so selecting after the change let an import-time HOME snapshot pass `test_get_user_data_dir_honors_home_set_after_import` (`:73`). `_clear_settings_cache` (`:36`) drops the caches of the config module the test started with, captured at setup, both at setup and again at teardown (`_drop_settings_caches`, `:28`). Monkeypatch teardown undoes the source `_isolate` selects. Control: a scratch copy of config.py with a module-level `Path.home()` snapshot in `get_user_data_dir` made `honors_home_set_after_import` and `ignores_xdg_data_home` fail (2 failed, 6 passed). config.py was restored: sha256 bfe01ed4b368… matches dev.
2. **Shared-profile writes.** The probe above ran over every enrolled entry. It missed some leftovers, which review round 2 fixed. Each mutator:
   - `Tools/test_file_tool_sandbox.py` (junk ChaChaNotes DB and `-wal`, `mcp_permissions.json`, `tool_sandbox/`) and `Tools/test_local_tool_sensitive_paths.py` (planted credentials): un-enrolled. Each now selects its own per-test config in an autouse fixture (`:13` and `:74`). 16/16 and 57/57 pass.
   - `Chatbooks/test_chatbook_export_directory_default.py:229`: the test points HOME at its own tmp path, so the old export stays its own.
   - `Tools/test_git_tool_sensitive_paths.py:105`: `_own_home` gives each test its own HOME before a test makes HOME a repository.
   - `Skills/test_skill_script_service.py:13` and `Skills/test_script_output_retention.py:16`: `_own_tool_sandbox` keeps kept-run directories (with their artifacts) out of the profile's `tool_sandbox`. The retention test's pruning had been deleting other tests' runs.
   - `Utils/test_sensitive_paths.py:220`: the six-byte `some_future_state_file.db` marker is removed, pass or fail.
   - `config.toml.bak` and `config.toml.corrupt-*`: the probe found no enrolled node that leaves either.
   - Full-app, scheduler and RAG tests leave state files on every run: `runtime_policy.json` in server mode (1 node), MCP server targets (5 nodes, 2 files), the hook permission store (3 files), the research paste index (2 files), the scheduler heartbeat (26 nodes, 9 files) and the projection dependencies of the profile's default collection (92 nodes, 14 files in RAG_Search and Tools). No test-side fix exists for these: full-app tests cannot redirect one write, and a per-test HOME brings the signature back. So `_t45911_restore_profile_state` (`Tests/conftest.py:1928`, list at `:1819`) restores those files' bytes, or removes them, after each enrolled test, as a per-test sandbox would start without them. A probe run over ProductionApp, RuntimePolicy, Scheduling and RAG_Search with the first four files restored still showed the hook store and the paste index, so those two were added. Its only reds not red on dev were 2 `Scheduling/test_scheduler_loop.py` timing nodes; dev fails other nodes of that file the same way when the file runs alone. The probe over the final full branch run shows none of the six; review round 2 added more.
   - Stale comments that promised a per-test HOME or config now name the shared profile: `RAG/test_first_run_import.py:916-948`, `Tools/test_file_tool_sandbox.py` (it is per-test again), `Tools/test_git_tool_sensitive_paths.py:36-41`, `Tools/test_web_tool_impls.py:918-921`, `Chatbooks/test_chatbook_export_directory_default.py:229-233`, `Utils/test_sensitive_paths.py` (two).
3. **Same-order counts.** Both sides now run the same paths unshuffled at `-n 4` (table below). Reds the branch adds were traced node by node:
   - `RuntimePolicy/test_runtime_policy_bootstrap.py::test_explicit_runtime_policy_path_never_gains_default_directory_authority` patched `DEFAULT_CONFIG_PATH`, which `config._resolve_effective_config_path` (an `lru_cache` keyed on HOME and the override) does not key on. With one HOME per worker, the next test without an override read its tmp path. It now clears that cache on both sides of the patch (`:101`). Control, `-p no:xdist`, the pair in that order: without the fix 1 failed, 1 passed; with it 2 passed; dev 2 passed.
   - `Tools/test_file_tool_sandbox.py:319-320` (asserts per-test HOME and config): passes un-enrolled.
   - `TTS/test_legacy_bridge.py::test_legacy_modules_import_without_optional_audio_dependencies`: passes (1 passed alone; 0 reds in the full run).
   - `Web_Scraping/test_article_extractor.py` (3 nodes): they reached the egress guard once the signature stopped swallowing them. The new `public_egress_dns` fixture (`:29`) answers the guard's DNS lookups with a public address, so no network is touched.
   - The remaining full-run-only reds are listed under "Reds only the branch has" below.
   - The conftest header no longer claims "Every red left has a different cause".
4. **studio_preferences write counter.** `TTS/test_studio_preferences.py:632` patches the writer on the config module the store actually imports at write time, after each `_store()` selects a new source. Control: a scratch copy that forces one extra write fails with `assert 2 == 1`.
5. **`select_config_source` namespaces.**
   - `Live/test_library_media_trash_paging_closeout.py:1484`: `_loaded_config_consumers` rebinds every loaded app module that holds a config function (`TTS/adapter_bootstrap`'s `get_user_data_dir` among them). The `config_source_not_installed` raise is gone; the test still fails on the separate TASK-31971 cause (`'fresh' == 'stale'`).
   - `Utils/test_config_nested_settings.py:268` (`test_library_ingest_browse_location_audit_fix`): the stale holder was the `library_browse_location` namespace the method actually reads, taken now from the method's `__globals__`. Control: with a scratch plugin that re-imports that module before the test, the old binding failed with `config_source_not_installed` and the new one passed.
   - `QA/test_console_watchlists_workflow_uat.py`: this branch's edit is reverted, and all of `Tests/QA` is out of enrollment. Any change to that file makes the PR smoke also run `Tests/UI/test_console_watchlists_mounted_uat.py`, which TASK-45973 owns. Its 3 signature nodes moved to TASK-45973.
6. **Enrollments that only swapped one fail-closed code for another.**
   - `test_prompt_dump_storage.py:38` and `Local_Ingestion/test_quick_ingest_db_path.py:64`: each now selects a real config of its own and is not enrolled. 4 failed → 4 passed and 1 failed → 3 passed.
   - `test_database_path_privacy.py:72`: `_write_data_dir_settings` writes the data-directory settings into the real selected config, so the directory guard sees what the test means. 25 → 2 red. The 2 left have a different cause (listed below).
   - `TTS/test_tts_app_ownership.py`: stays enrolled, 4 → 2 red. One of the 2 is red on dev without the signature; the other now fails a path assertion.
   - `TTS/test_legacy_bridge.py`: stays enrolled, 1 → 0 red.
   - `Utils/test_embedding_cache_path.py`: un-enrolled (commit e75b571363). Its one node patches `get_user_data_dir`, so enrolled it only traded the signature for `config_directory_selection_unavailable`.
7. **Nits.**
   - Counts: every entry in the conftest now carries its same-order count. The Tools and Utils figures no longer mix in files that are not enrolled.
   - File count: 68 files enroll one by one (2 root + 66). The old "73" counted files that are now un-enrolled.
   - `Tools/test_workspace_tool_executor.py` is enrolled. The earlier note called it not enrolled.
   - `Skills/test_skill_script_runner.py` stays excluded (`Tests/conftest.py:1777`): enrolled at 647f3e6484 (with #4092), `test_sandbox_unsupported_raises_before_any_spawn` still errors at teardown with `cannot instantiate 'WindowsPath'` (21 passed, 1 error).
   - The conftest and these notes now cite only dev 647f3e6484 and this branch's own commits, and the counts are re-measured there.
   - `Skills/test_skill_script_service.py:586`: the `Path.read_bytes`/`Path.open` patches end in a `monkeypatch.context()`, failed or not.
   - `_real_config` helpers (`Utils/test_config_api_key_resolution.py:75`, `Utils/test_config_import_hygiene.py:97`, `Utils/test_config_nested_settings.py:65`, `Local_Ingestion/test_transcription_config_reaches_backend.py:52`): the selection lasts only for the `with` block, and the test's own config is selected again on exit. Control: with the selection left in place, `test_transcribe_dispatches_on_the_configured_provider` ran `transcribe()` under the scratch config and failed loading its model; with the scoping, 40 passed across the four files.

**Same-order counts.** Distinct red nodes in one unshuffled `-n 4` run over the same paths: dev 647f3e6484 (before) and fec154ecdb (after; `Utils/test_embedding_cache_path.py`, un-enrolled at e75b571363, was measured alone), both under the per-label TMPDIR `run.sh`, EPERM reds left out. A run that died at collection was repeated. "Nodes" is the entry's node count. Over the 111 enrolled entries: 2176 red before, 248 after.

| Directory | Before | After | Nodes | Branch-only, pass alone |
|---|---|---|---|---|
| Chatbooks | 76 | 9 | 774 |  |
| Chunking | 298 | 0 | 878 |  |
| Collections | 1 | 0 | 15 |  |
| Diarization | 2 | 0 | 26 |  |
| Evals | 64 | 2 | 937 |  |
| Evaluations_Interop | 1 | 0 | 46 |  |
| Event_Handlers | 17 | 1 | 57 |  |
| External_Connectors | 1 | 0 | 10 |  |
| Feedback | 1 | 0 | 15 |  |
| integration | 39 | 19 | 162 |  |
| Internal_Prompts | 15 | 14 | 88 |  |
| Library | 46 | 8 | 4186 |  |
| LLM_Calls | 8 | 5 | 2560 | 1 |
| MCP | 20 | 10 | 1989 | 1 |
| MCP_Governance | 1 | 0 | 14 |  |
| Media | 5 | 0 | 358 |  |
| Outputs | 1 | 0 | 12 |  |
| ProductionApp | 35 | 18 | 106 | 1 |
| RAG_Admin | 21 | 0 | 89 |  |
| RAG_Eval | 4 | 3 | 372 |  |
| RAG_Search | 100 | 2 | 528 |  |
| Research | 8 | 0 | 268 |  |
| RuntimePolicy | 33 | 1 | 445 |  |
| Scheduling | 55 | 11 | 1130 | 1 |
| Server_Runtime | 2 | 0 | 13 |  |
| Skills | 51 | 4 | 581 |  |
| STT | 36 | 1 | 946 |  |
| Study_Interop | 2 | 0 | 146 |  |
| Sync_Interop | 3 | 1 | 680 |  |
| Text2SQL_Interop | 1 | 0 | 12 |  |
| Tools | 194 | 10 | 2449 | 3 |
| Tools_Interop | 1 | 0 | 10 |  |
| Transcription | 69 | 43 | 237 |  |
| Translation | 1 | 0 | 11 |  |
| User_Governance | 1 | 0 | 10 |  |
| Utils | 10 | 5 | 2541 |  |
| Web_Scraping | 125 | 17 | 387 |  |
| Web_Scraping_Interop | 1 | 0 | 11 |  |
| Web_Server | 1 | 0 | 333 |  |
| WebClipper | 1 | 0 | 11 |  |
| Widgets | 13 | 7 | 881 | 1 |
| Workspaces | 20 | 35 | 1118 | 22 |
| Writing_Interop | 1 | 0 | 58 |  |

| File | Before | After | Nodes | Branch-only, pass alone |
|---|---|---|---|---|
| Local_Ingestion/test_audio_model_dir_routing.py | 2 | 0 | 2 |  |
| Local_Ingestion/test_book_ingestion_chunking.py | 4 | 0 | 16 |  |
| Local_Ingestion/test_engine_version_stamp.py | 2 | 0 | 8 |  |
| Local_Ingestion/test_ingest_option_wiring.py | 79 | 0 | 89 |  |
| Local_Ingestion/test_ingest_template_persistence.py | 7 | 0 | 7 |  |
| Local_Ingestion/test_ingest_template_resolution.py | 22 | 0 | 65 |  |
| Local_Ingestion/test_local_file_ingestion.py | 6 | 0 | 34 |  |
| Local_Ingestion/test_parse_url_routing.py | 3 | 0 | 3 |  |
| Local_Ingestion/test_transcribe_cpp_ingestion.py | 4 | 0 | 5 |  |
| Local_Ingestion/test_video_download_cookies.py | 9 | 0 | 9 |  |
| Local_Ingestion/test_video_egress_guard.py | 5 | 0 | 7 |  |
| Local_Ingestion/test_web_article_ingestion.py | 11 | 0 | 13 |  |
| Notes/test_note_backlink_query.py | 10 | 0 | 11 |  |
| Notes/test_note_import_executor.py | 135 | 0 | 141 |  |
| Notes/test_notes_scope_service_library_canvas.py | 14 | 0 | 16 |  |
| Notes/test_notes_sync_legacy_migration.py | 2 | 0 | 33 |  |
| Notes/test_notes_sync_version_states.py | 1 | 0 | 9 |  |
| RAG/simplified/test_chroma_persist_directory.py | 2 | 1 | 9 |  |
| RAG/simplified/test_chunking_algorithms.py | 16 | 0 | 17 |  |
| RAG/simplified/test_collection_fingerprint.py | 1 | 0 | 13 |  |
| RAG/simplified/test_collection_indexes.py | 1 | 0 | 10 |  |
| RAG/simplified/test_compatibility.py | 10 | 0 | 10 |  |
| RAG/simplified/test_index_isolation_integration.py | 1 | 0 | 8 |  |
| RAG/simplified/test_rag_service_basic.py | 23 | 1 | 26 |  |
| RAG/simplified/test_search_service.py | 1 | 0 | 27 |  |
| RAG/simplified/test_search_signature_contract.py | 2 | 0 | 5 |  |
| RAG/simplified/test_store_error_degradation.py | 5 | 0 | 7 |  |
| RAG/simplified/test_vector_store_selection.py | 6 | 0 | 32 |  |
| RAG/test_active_config_resolution.py | 22 | 0 | 37 |  |
| RAG/test_chunking_service.py | 10 | 0 | 17 |  |
| RAG/test_config_profiles.py | 42 | 0 | 46 |  |
| RAG/test_config_unification_parity.py | 1 | 0 | 2 |  |
| RAG/test_first_run_import.py | 25 | 0 | 27 |  |
| RAG/test_lazy_embeddings_rag_dependency_check.py | 1 | 0 | 6 |  |
| RAG/test_parent_child_adapter.py | 7 | 0 | 7 |  |
| RAG/test_scope_store_filtering.py | 11 | 2 | 25 |  |
| Subscriptions/test_app_watchlists_db_wiring.py | 2 | 0 | 2 |  |
| Subscriptions/test_briefing_cast.py | 21 | 2 | 67 |  |
| Subscriptions/test_briefing_presets_db.py | 3 | 1 | 25 |  |
| Subscriptions/test_briefing_selection.py | 17 | 0 | 26 |  |
| Subscriptions/test_briefing_service.py | 24 | 0 | 42 |  |
| Subscriptions/test_daily_report_demo.py | 13 | 0 | 17 |  |
| Subscriptions/test_feed_server.py | 1 | 0 | 51 |  |
| Subscriptions/test_item_persist.py | 9 | 0 | 9 |  |
| Subscriptions/test_server_watchlists_service.py | 1 | 0 | 17 |  |
| Subscriptions/test_subscriptions_smoke.py | 2 | 1 | 2 |  |
| Subscriptions/test_url_monitor_off_loop.py | 3 | 0 | 3 |  |
| Subscriptions/test_watchlist_check_in_flight_guard.py | 6 | 1 | 6 |  |
| Subscriptions/test_watchlist_check_now_source_id.py | 2 | 0 | 2 |  |
| Subscriptions/test_watchlist_content_kind_producer.py | 13 | 0 | 24 |  |
| Subscriptions/test_watchlist_failure.py | 35 | 0 | 84 |  |
| Subscriptions/test_watchlist_feed_api_in_flight_guard.py | 5 | 3 | 5 |  |
| Subscriptions/test_watchlist_preview_service.py | 4 | 0 | 4 |  |
| Subscriptions/test_watchlist_scope_service.py | 3 | 0 | 19 |  |
| Subscriptions/test_watchlists_db_instance_and_off_loop.py | 11 | 0 | 17 |  |
| Subscriptions/test_watchlists_operation_coordinator.py | 11 | 0 | 15 |  |
| Subscriptions/test_watchlists_service_off_loop.py | 22 | 2 | 22 |  |
| test_database_path_privacy.py | 25 | 2 | 57 |  |
| test_websearch_config.py | 1 | 0 | 1 |  |
| TTS/test_alltalk_backend.py | 4 | 0 | 4 |  |
| TTS/test_legacy_backend_registry.py | 1 | 0 | 15 |  |
| TTS/test_legacy_bridge.py | 1 | 0 | 82 |  |
| TTS/test_local_provider_contracts.py | 21 | 4 | 25 |  |
| TTS/test_openai_compatible_endpoint.py | 12 | 0 | 88 |  |
| TTS/test_stts_audio_cpp_generation.py | 6 | 0 | 78 |  |
| TTS/test_tts_app_ownership.py | 4 | 2 | 45 |  |
| TTS/test_tts_connection_error_copy.py | 1 | 0 | 4 |  |
| TTS/test_tts_logging_privacy.py | 4 | 0 | 23 |  |

Not enrolled, same run (before -> after, of nodes):
- `Local_Ingestion/test_quick_ingest_db_path.py`: 1 -> 0 of 3
- `QA`: 4 -> 4 of 90
- `test_prompt_dump_storage.py`: 4 -> 0 of 4
- `integration/test_first_run_pocket_tts_flow.py`: 1 -> 1 of 2
- `Library/test_library_collections_config.py`: 2 -> 0 of 3
- `MCP/test_permission_store.py`: 0 -> 0 of 84
- `Skills/test_skill_script_runner.py`: 0 -> 0 of 21
- `Tools/test_file_tool_sandbox.py`: 7 -> 0 of 16
- `Tools/test_local_tool_sensitive_paths.py`: 6 -> 0 of 57
- `Tools/test_shared_search_backend.py`: 13 -> 0 of 13
- `Utils/test_config_api_key_resolution.py`: 8 -> 0 of 9
- `Utils/test_config_import_hygiene.py`: 6 -> 0 of 12
- `Utils/test_config_nested_settings.py`: 16 -> 0 of 16
- `Utils/test_embedding_cache_path.py`: 1 -> 1 of 1
- `Utils/test_optional_deps.py`: 0 -> 0 of 37
- `Widgets/test_console_endpoint_template_params.py`: 2 -> 0 of 3

**Reds only the branch has.** 30 nodes, red on the branch side and green on dev, all in directory entries: Workspaces 22, Tools 3, and 1 each in LLM_Calls, MCP, ProductionApp, Scheduling and Widgets. All 30 passed when their 17 files ran again on the branch at `-n 4` (657 passed; that run's one failure, `ProductionApp/test_backup_restore_end_to_end.py::test_f9_created_archive_restores_and_opens_through_actual_controls[selected_encrypted]`, is red in the dev run too, and its one error was `private_sqlite_helper_timeout`). A scratch fd probe logged each worker's open file count after every test. By cause:
- Load timing (19): the Workspaces native change review files (`test_native_change_review_git`, `_git_custody`, `_initialization`, `_ownership`), at 307 to 514 open fds. These files are timing-bound on dev as well: run as a group on dev at load 35 they gave 64 failed and 26 errors; on the branch, at a lower load, 24 failed.
- Worker past 1,000 open files (6): `MCP/test_control_plane_tool_execute.py` (1), `Tools/test_workspace_tool_executor.py` (1), `Tools/test_workspace_worker_test_support.py` (1, `filedescriptor out of range in select()`), `Workspaces/test_native_confirmed_undo.py` (2) and `Workspaces/test_project_semantic_search.py` (1). Three workers reached 1,251 to 1,524 fds. `select()` cannot watch an fd above 1023, and admission checks that catch the `ValueError` refuse quietly. The open fds are SQLite files under other tests' `tmp_path` that are never closed (top: Chatbooks import tests, `Notes/test_note_import_executor.py`, `MCP/test_character_authoring.py`, `Library/test_media_chunk_tool_service.py`). The leak is on dev too, not added by the branch. In the same-order dev run the workers peaked at 963, 1,324, 1,793 and 2,168 open files (branch: 526, 1,251, 1,512 and 1,524). A serial run of nine of the top leakers gave 1,438 on dev and 1,286 on the branch. An earlier fd-probed branch run (before the restore fixture) had 123 nodes of this kind, mostly MCP streamable HTTP and Tools remote sessions; the final one had 6. Filed as TASK-45985.
- One-off flakes (5): `LLM_Calls/test_llamacpp_bounded.py` (6 different nodes fail in each of two dev runs of that file), `Scheduling/test_scheduler_loop.py::test_reload_request_during_tick_is_not_erased_before_sleep` (red in the earlier dev run and in a dev file run), `ProductionApp/test_backup_restore_end_to_end.py` `[encrypted_credentials]` (its sibling is red in this dev run), `Tools/test_remote_transport_call.py::test_no_marker_exit_127_is_interpreter_missing` and `Widgets/test_console_endpoint_template_modal.py::test_template_modal_llama_url_placeholder_explains_both_defaults`. Each passed in both earlier branch runs, as well as alone.
Neither the RuntimePolicy cache red nor any profile-state red recurred in the final run. That run's profile probe missed leftovers that review round 2 found and fixed.

**Signature reds still red (AC #1 still open):**
- `Tests/Chat`: not done.
- Nine TTS backend files, 144 nodes, left unenrolled: `chatterbox_initialization_lifecycle`, `chatterbox_validation`, `higgs_validation`, `kokoro_download_hardening`, `kokoro_encoded_audio_limits`, `kokoro_encoded_audio`, `kokoro_onnx_lifecycle`, `kokoro_pytorch_runtime` and `kokoro_validation`. Under the shared profile they fail `raw_resources_not_retired` instead. The cause is that `kokoro.py:337` reads config inside a `loose_voice_lifetime` scope (`config_participants.py:541`).
- `QA/test_console_watchlists_workflow_uat.py`: 3 nodes, moved to TASK-45973 (finding 5).
- `Utils/test_embedding_cache_path.py`: 1 node, patches `get_user_data_dir` (finding 6).
- Left with a different cause once the signature was fixed:
  - `test_database_path_privacy.py::test_explicit_root_does_not_create_a_default_selection_lock`: the explicit root's admission creates `~/.config` in the test's HOME (`[...'/home/.config'] == []`).
  - `test_database_path_privacy.py::test_two_default_roots_require_explicit_selection`: `PrivatePathError: operation_failed: ambiguous_default_data_root` comes out of `Backup_Recovery/raw_participants.py:999-1000` instead of the refusal the test expects.
  - `TTS/test_tts_app_ownership.py::test_app_captures_profile_repository_path_without_constructing_owner`: the captured repository path is the bootstrap profile's, not the path the test expects.
  - `integration/test_first_run_pocket_tts_flow.py`: `_VoiceFlowApp` has no `audio_output`.

**Different cause (AC #4 still open).** 1037 node entries are listed in `.worktrees/_arch-sdd/unlaned2-different-cause.md`: 353 under its group G3 ("41 directories plus files directly under Tests/"), 637 under G2's 11 directories (Chatbooks, Chunking, Event_Handlers, Local_Ingestion, Notes, RAG, RAG_Search, Subscriptions, Transcription, TTS, Web_Scraping), and 47 under Tools, the 12th later directory, listed on its own (353 + 637 + 47 = 1037). Of G3's 353, 83 come from paths the first enrollment commit (bc2251b0bb) never enrolled: Audio 57, Live 8, and 18 from seven root files (`test_application_state_ownership.py` 3, `test_bootstrap_profile_config_reset.py` 1, `test_config_save_settings_semantics.py` 1, `test_data_root_concurrency.py` 1, `test_keyring_isolation.py` 1, `test_private_profile_coverage.py` 4, `test_remaining_diagnostic_sentinel_matrix.py` 7). Each entry gives the E line, whether the node failed alone, and a cause marked EVIDENCE or GUESS. That list was made against the shuffled runs; the same-order run above is the current count. None were filed or fixed in the continuation; review round 3 fixed one. The list itself is not in the repo: it is a scratch file in the local `.worktrees/_arch-sdd/` directory, outside any branch, and was never committed. The counts in this paragraph are the only part of it recorded here.

**Negative control (first pass).** I deleted the `RAG_Admin` line from `_T45911_DIRECTORIES` and ran `Tests/RAG_Admin` at `-n 4`: 21 failed and 68 passed, and all 21 had the signature (21 before). With the line restored, 89 passed.

**Environment.** macOS refused reads under `~/Documents` in bursts (`PermissionError: [Errno 1] Operation not permitted`) through the whole round. Runs that died at collection were repeated, and EPERM reds are left out of every count. From 03:39Z to 03:48Z on 2026-12-12, a stale bootstrap `.pending` marker in the shared system TMPDIR failed every run with `bootstrap_creation_unsettled`. The files those runs touched were re-run on both sides under the per-label TMPDIR `run.sh`, and the final counts above come from runs made entirely under it.

**Lane candidates.** These directories had 0 reds after: Chunking, Collections, Diarization, Evaluations_Interop, External_Connectors, Feedback, MCP_Governance, Media, Outputs, RAG_Admin, Research, Server_Runtime, Study_Interop, Text2SQL_Interop, Tools_Interop, Translation, User_Governance, Web_Scraping_Interop, Web_Server, WebClipper, Writing_Interop.

**Verification (review round).**
- `./scripts/preflight.sh` (run.sh `sh` mode) at e75b571363: all derived-artifact checks passed, no EPERM.
- `ruff check --select F` on the 32 changed .py files: 8 findings, the same 8 dev 647f3e6484 has in the same files (`RAG/test_first_run_import.py` 1, `Web_Scraping/test_deep_search_pipeline.py` 7).
- `Tests/lint/ruff_gate.py` (run.sh `python` mode): RATCHET OK, 1065 findings, baseline 1099.
- `Tests/CI` at `-n 4`: 2454 passed, 2 skipped at ffe091f913, no EPERM.
- `Tests/Architecture` serially (`-p no:xdist --timeout=2400`) at e75b571363: 9 failed, 1600 passed, 5 skipped. 7 of the failures came with EPERM lines and passed on re-runs without EPERM (the two files that read the whole source tree took 5 and 2 tries). The 2 left are red on dev too: `test_app_string_lookup_census.py::test_app_string_lookups_match_their_pin[UI]` and `::test_no_new_private_app_attribute_lookups`. Dev 647f3e6484, same command and run.sh: 3 failed, 1606 passed, 5 skipped, no EPERM: the same 2, plus `test_console_controllers_define_their_self_attributes.py::test_no_test_sets_or_reads_the_console_controllers_app` (`only 0 test modules were scanned`), which passes on the branch. No node is red only on the branch.
- PR smoke: `tier_policy.select_changes` over `git diff --name-status 647f3e6484 HEAD` selects 23 files. At e75b571363, `-n 4`: 760 passed, 4 failed, no EPERM. The same selection on dev: 233 failed and 34 errors, mostly the signature, and the 4 branch reds are among them:
  - `QA/test_console_notes_workspace_uat.py::test_console_agent_reads_then_updates_configured_workspace_note`: no local provider (`assert None is not None`).
  - `TTS/test_stts_settings_reconfiguration.py::test_mixed_provider_save_retires_only_effectively_changed_provider`: `assert 2 == 1`.
  - `Skills/test_skill_script_service.py::test_workflow_script_refuses_before_retained_scratch_creation`: `SimpleNamespace` has no `attempt`.
  - `Live/test_library_media_trash_paging_closeout.py::test_live_real_database_media_trash_walkthrough`: TASK-31971.

  All 4 are fixed in the round below.

### Rebase and PR smoke round (2026-12-12)

**Rebases.** The branch was rebased five times, onto dev 87e7233194, cc43a46197, 02768d14b8, e3a25ae404 and then dc428ba9d5, with no conflicts. The only file both sides changed is `Tests/conftest.py`: dev added `_REAL_SQLITE_CONNECT` (TASK-45923), which is outside this block. The commits named above are from before the rebases. Their new SHAs:

| Before | Now |
|---|---|
| 1f92c5fa1f | bc2251b0bb |
| fdc3570e43 | c1d0c2f3b5 |
| c69329db2b | 7055a74524 |
| 459226abd7 | fec154ecdb |
| 7d25484947 | e75b571363 |
| b02b43138d | ffe091f913 |

**What dev changed, and the block.** Most of dev's new tests are in directories that are not enrolled: Watchlists, Backup_Recovery, Chat, UI, DB, Wizards and CI. `Tests/QA`, `Tests/Watchlists` and `Tests/UI` stay out (#4134 and #4153 own them).
- The tests of dev's changed Subscriptions briefing code are the 21 enrolled Subscriptions files plus `Scheduling/test_briefing_handler.py`. After the first rebase, all 484 of their nodes gave the same outcome as in the final same-order run.
- #4079 added two test files to enrolled directories and changed a third:
  - `Workspaces/test_local_folder_binding_admission.py` (new) and `Workspaces/test_worktree_activity.py` (changed) pass enrolled.
  - `Tools/test_external_file_scan.py` (new) has 11 of 19 nodes red with `worker_crashed`. They are the same 11 on dev cc43a46197, where the file is not enrolled, at `-n 4` and serially, so the cause is not the signature.

**PR smoke.** `tier_policy.select_changes` over `git diff --name-status origin/dev...HEAD` selects the same 23 files after each rebase. On the first rebased tree, the 4 reds were the only reds. Each was traced to a shipped product change the test had not followed, which the signature had hidden:

| Node | Cause | Fix | Negative control |
|---|---|---|---|
| `Skills/test_skill_script_service.py::test_workflow_script_refuses_before_retained_scratch_creation` | 03a5b2a69b (native bounded planning): the task-scope check reads `workflow.attempt.purpose` | the fake workflow carries an execution attempt, as `Agents/test_workflow_policy.py`'s does | task-scope check patched out: DID NOT RAISE |
| `TTS/test_stts_settings_reconfiguration.py::test_mixed_provider_save_retires_only_effectively_changed_provider` | 742d7aff31: stored TTS keys outrank the env var (ADR-012), so a stored-key change is effective | ElevenLabs is now pinned at revision 2 with its host closed; the effective key must be the stored one | stored key left unchanged: `assert 1 == 2` |
| `QA/test_console_notes_workspace_uat.py::test_console_agent_reads_then_updates_configured_workspace_note` (renamed `..._selected_folder_note` in review round 2) | 180fefc29d: file tools root at the chat's selected folder or its scratch, never at `[console] workspace_root` (pinned by `test_default_chat_local_provider_uses_scratch_not_config_or_cwd`) | composes with `project_root=workspace`; the config keeps a decoy root that must stay unused and empty | tools rooted at the configured value: the root assertion fails |
| `Live/test_library_media_trash_paging_closeout.py::test_live_real_database_media_trash_walkthrough` | 99aad792d2 (task-31275) and 92540a6542 (TASK-45400.2), plus two waits that raced | see TASK-31971, now Done | Restore without the re-read: "Restore never re-read the normal Media page." |

All four tests keep their assertions. Each changed pin cites the commit that changed the behaviour.

Not fixed here, and needs an owner's call: `[console] workspace_root` is still edited in the MCP hub's Tools mode and still read by the change-review banner. That banner describes the setting as the root of the agent's file tools, which it has not been since 180fefc29d.

**Verification (tree on dev cc43a46197, before review round 2).** The final tree's runs saw EPERM bursts, and the rules for those reds were:
- Every red that came with EPERM, or with a conftest `ImportError` caused by one, passed on a serial re-run.
- One serial smoke run had a single `private_sqlite_helper_unavailable` red, in `Chat/test_console_approval_scope_journeys.py`. It passed on the next serial run.

| Check | Branch | Dev cc43a46197 |
|---|---|---|
| PR smoke, one process per file, `-n 4` | 18 files green on the first run; the other 5 hit EPERM and passed serially; 766 passed | |
| PR smoke, serial like the light job | 19 files green on the first run; 3 hit EPERM and 1 helper-unavailable, and all 4 passed on a second serial run; 766 passed | |
| Live walkthrough, serial | 4 of 4 green on the first rebased tree; the whole file green in every smoke run since | |
| `Tests/CI` `-n 4` | 2451 passed, 2 skipped; 8 failed in an EPERM burst, and all 8 passed serially | |
| `Tests/Architecture`, serial | 14 reds after EPERM-free serial re-runs, all also red on dev: `test_module_size_ratchet` 8 (modules #4079 and #4143 grew), `test_app_string_lookup_census` 3, `test_agents_chat_boundary` 1, `test_backup_owner_inventory` 1, `test_recovery_entrypoints` 1 (`Tools/external_file_scan.py` is unclassified). None is red only on the branch; every other red came with EPERM or EINTR and passed on a serial re-run (up to three tries) | the same 14 |
| `ruff check --select F`, 32 changed files | 8 | the same 8 |
| `ruff_gate.py` | RATCHET OK, 1065 (baseline 1099) | |
| preflight | all checks pass | |

### Review round 2 (2026-12-12)

A second independent review raised three Important and nine Minor findings. All twelve are fixed, and the branch is rebased onto dev 02768d14b8. Commits 2f208faf48 to a1b3f668fb, then this notes commit.

**I1. Leftovers in the shared profile.** The reviewer's probe plugin, with its snapshot narrowed to the running worker's own bootstrap root, ran over every enrolled entry at `-n 4`: 27,493 nodes in 41 minutes. It was run again on the entries fixed after it.
- Test-side fixes (commit 4101c1b3f6):
  - `_own_tool_sandbox` keeps agent run logs and script output out of the profile's tool sandbox. Files: `Skills/test_skill_remote_fetch.py:37`, `MCP/test_character_tool_permission_rows.py:40` and `Workspaces/test_native_change_review_ownership.py:19`.
  - `Skills/test_e2e_run_skill_script.py` got the same fixture at first, but commit a1b3f668fb dropped it again:
    - The file's only leftover was an empty `tool_sandbox/skill_script_output/`, which the app creates on first use.
    - The fixture put the file into the PR smoke selection, and with it `test_console_run_registers_private_in_memory_run_log_authority`. That test was red before this round: it fails at `run_log_available` on the branch and at the signature on dev. It is an open item.
  - `Utils/test_sensitive_paths.py` removes every directory it creates, pass or fail, through `_directory_for_this_test` (`:22`): `~/.ssh`, `themes`, `chromadb` and its collection, `rag_profiles`, `some_subdir` and `tool_sandbox`.
  - `Workspaces/test_workspace_folder_bindings.py` removes its `some_subdir`.
  - The deep-search config tests in `Tools/test_web_deep_search.py` and `Web_Scraping/test_deep_search_pipeline.py` no longer set `users_name = 'test'`, which made the app create a data folder for that user. Neither asserts on it.
- Restore extended (commit 2f208faf48), for full-app and native-runtime writes that no single patch can redirect:
  - `config/ui_state.toml` and the crash-forensics `faulthandler.log` join `_T45911_PROFILE_STATE` (`Tests/conftest.py:1819`).
  - New `_T45911_PROFILE_TREES` (`:1835`) removes whatever a test adds under `persona_visual` (the coordinator-store-failure test's 60+ PNG pack), `collections_archives` (each full app's offline archive) and `change_review` (native change review's shadow git repositories). The `change_review` root reaches the data directory through `change_tracking.py:367` and `:408` and `recovery.py:12`.
- What is left after the fixes: app databases, lock files, the app log, and empty directories the app creates on first use. The block header (`Tests/conftest.py:1613`) and the "Shared profile" paragraph above now say exactly this.

**I2. The TTS re-pin had lost its discriminating case** (commit 9d94718b04).
- `TTS/test_stts_settings_reconfiguration.py:888` sets `HIGGS_MODEL_PATH` and saves a new Higgs model path. The environment outranks the saved path in `legacy_bridge`, so Higgs must stay at revision 1 with its host open.
- The ElevenLabs and Kokoro checks now read the config the save handed the registry (`registry._slots[...].config`), not a projection the test computed itself.
- Negative controls:
  - A saved Higgs path that outranks the env var, i.e. retiring on the saved change, fails with `assert 2 == 1`.
  - The reviewer's env-first ElevenLabs mutation fails with `assert 1 == 2`.
  - The unmutated test passes.

**I3. The Live geometry helper accepted a hidden reader at every size** (commit 90cc599d05).
- `_assert_media_reader_geometry` takes the size, and `LIST_STAGE_SIZES` (`:279`) allows a hidden reader only at 80x24, the one walk size in 92540a6542's band.
- `test_reader_geometry_rejects_a_hidden_reader_outside_the_list_stage_band` (`:373`) pins this. With a hidden reader allowed at every size (the first fix), that test fails with DID NOT RAISE.
- The same commit makes the committed-delete wait cover the painted status line, a race one run hit (see TASK-31971). It also makes the Trash page wait report the controller state on a timeout.

**M1. The restore ran while the test's monkeypatches were still active** (commit 2f208faf48).
- The fixture (`:1928`) now only records the state at setup. `pytest_runtest_teardown` (`:331`) restores it after every fixture has been torn down, using `glob`/`open`/`os`, not `Path` methods.
- Editing that hook is the one change outside the block; the review asked for it.
- `MCP/test_permission_store.py` stays excluded: its `Path.read_bytes` patch still reaches `_restore_bootstrap_profile_config`, which runs in `isolate_test_environment`'s teardown.

**M2. The restore could delete or badly recreate files** (same commit).
- A file that cannot be read is recorded as unknown, never removed or rewritten.
- Rewrites are staged and renamed into place at the file's old mode, and missing parent directories are recreated.
- Red/green for M1 and M2: a scratch test file in `Tests/Utils`, run with `-p no:xdist`, checked four cases:
  - a state file created under a patched `Path.glob`;
  - a file that was unreadable at the start and readable at the end;
  - a state file whose directory was removed;
  - a 0o600 file that was removed.

  The old conftest gave 4 failed and 1 error; the new one passed all 8. The old one left the created file, unlinked the once-unreadable one, raised `FileNotFoundError` on the missing directory, and recreated the last file at 0o644.

**M3. The RuntimePolicy cache clear** (commit e5318b120c).
- `test_runtime_policy_bootstrap.py:104` patches inside `monkeypatch.context()` and clears the cache inside it and again in a `finally` after it.
- A scratch plugin recorded whether `DEFAULT_CONFIG_PATH` was back to its original value at each clear. The old version gave `[False, False]`; this one gives `[False, True]`.

**M4. The QA decoy root** (commit 54c84534c1).
- `QA/test_console_notes_workspace_uat.py:139` now requires `_compose_local_provider()` to return `(None, None)` with the decoy configured and no folder selected. The two vacuous checks are gone.
- The module docstring, `SEED_LINE`, the test name (now `test_console_agent_reads_then_updates_selected_folder_note`) and its docstring say "selected folder".
- Negative control: a composition that roots the tools at the configured `workspace_root` (the pre-180fefc29d behaviour) fails the new check. The unmutated test passes.

**M5. TASK-31971** (commit 4c6636bf87).
- What timed out in September at 45706ae57 is stated as unknown, with which causes existed then.
- The chronology claim is gone, and the base is 02768d14b8.
- Done still holds. After the round-2 fixes, the walk passed 8 of 9 serial runs. The ninth failed at 80x24 with `HelperUnavailableError` (`private_sqlite_helper_unavailable`, discounted on this Mac).

**M6. Stale references.**
- Line numbers in this file point at commit 99cb220d4d: `Tests/conftest.py:1928`/`:1819`, `Tools/test_file_tool_sandbox.py:319-320` and `Live/...:1484`.
- The SHA table above maps to the commits on dc428ba9d5 (updated in round 4).
- TASK-45985 cites the branch commit by its current SHA.
- The scope line now says 37 directories and three root files (commit bc2251b0bb), then 7 whole directories and 5 file-by-file ones (commit c1d0c2f3b5).

**M7.** The note about `_drop_settings_caches` now says it drops the caches of the module captured at setup, at setup and at teardown.

**M8.** The different-cause list (AC #4) is not in the repo. The paragraph above now says where it is and that only its counts are recorded here.

**M9. TASK-45985.** The unproven garbage-collection and admission-check claims are gone. The description now says what the fd plugin actually listed.

**Verification (rebased tree, dev 02768d14b8).**
The runs below discount reds that came with EPERM or `private_sqlite_helper_unavailable` only after a serial re-run passed.

| Check | Branch | Dev 02768d14b8 |
|---|---|---|
| PR smoke (`tier_policy.select_changes`, 23 files), one process per file, `-n 4` | 23 of 23 green on the first run, 667 passed | |
| PR smoke, serial like the light job | 23 of 23 green, 667 passed | |
| `Tests/CI` `-n 4` | 2458 passed, 2 skipped; 1 failed when a private-profile child could not import conftest (EPERM), and it passed serially | |
| `Tests/Architecture`, serial | 17 failed. One was an EPERM read and passed serially; the other 16 are all red on dev | 16 failed, no EPERM |
| `ruff check --select F`, 36 changed files | 8 | the same 8 |
| `ruff_gate.py` | RATCHET OK, 1065 (baseline 1099) | |
| preflight | all checks pass | |

The 16 Architecture reds dev has:
- `test_module_size_ratchet`, 10 modules: `agent_runtime`, `agent_service`, `local_tool_provider`, `console_chat_controller`, `console_chat_store`, `console_interrupt_rounds`, `console_provider_gateway`, `composer_run_controls`, `watchlists_collections_screen` and `registry_service`;
- `test_app_string_lookup_census`: 3;
- `test_agents_chat_boundary`, `test_backup_owner_inventory` and `test_recovery_entrypoints`: 1 each.

The selection no longer holds `Tools/test_web_deep_search.py` and `Tools/test_web_tool_impls.py`: the light job's 20-file cap now picks other changed files. Both passed in the edited-files run (43 passed) and the earlier smoke runs respectively.

### Review round 3 (2026-12-13)

The re-review at the round-2 head found no Critical or Important issues and five Minor ones. All five are fixed, and the branch is rebased onto dev e3a25ae404 with no conflicts (later onto dc428ba9d5). The commits are 4839faa381, 1b9121bc6e and eb455884c7, then this notes commit.

1. **The consumer restore now always runs** (4839faa381).
   - `pytest_runtest_teardown` runs `_t45911_restore_after_teardown` in a `try` and `restore_config_source_consumers()` in its `finally`. A restore that raises still fails the teardown, and the consumers are still restored.
   - Control: a scratch test selected a config source, then turned a recorded state file into a directory, so the restore's `os.replace` raised `IsADirectoryError`. A second test checked that the config-source installs had been drained.
     - With the old hook, the second test failed.
     - With the new one it passes.
     - In both, the first test shows the restore's error as a teardown error.
2. **The shared-profile guarantee no longer overclaims** (4839faa381 and this commit).
   - The block header and the "Shared profile" paragraph now list what is restored.
   - They state that rows in the shared databases are left on purpose, with the probe's counts and the reason.
   - The header's stray line breaks are fixed.
3. **Scope counts agree.** The different-cause paragraph was reworded to match the scope line. Round 4 corrected it again: the 353 are the list's G3 group, not the first commit's entries.
4. **The Skills e2e red is fixed** (1b9121bc6e).
   - `Skills/test_e2e_run_skill_script.py::test_console_run_registers_private_in_memory_run_log_authority` was red with or without a private tool sandbox. Traced once:
     - ed75116d83 (2026-09-02, the content stall watchdog) reads `resolution.provider` unguarded on every streamed turn. Before it, the bridge's resolution reads sat inside an observability `try`/`except`.
       - From then on, the fixture's `resolution=object()` failed the scripted plain turn before it logged anything: the MANIFEST said status `error`, `record_count` 0, and `logs.0001.txt` was empty.
       - 1ad2b49d7d (2026-09-07) only made `.model` the first attribute read, when `model` is set; that is the `'object' object has no attribute 'model'` seen today. (Round 3 credited it wrongly; round 4 corrected this.)
     - 75945d049d (2026-09-12, bounded run-log pages) counts a run log as available only once it holds a complete record. Before that, an empty segment file was enough. So the test, added in b0219b3644 (2026-08-23), went red at 75945d049d.
   - The fixture now passes a real `ConsoleProviderResolution`. The file's 8 tests pass.
   - Negative control: with `RunLogWriter.append` patched to a no-op, the test fails with `run_log_available(...) is False`.
   - No new task was needed; AC #4 counts this node as fixed.
5. **The band test matches its own message** (eb455884c7).
   - The geometry helper's reader checks carry `reader hidden at {size}` and `reader has no area at {size}`, and the band test matches `reader hidden at \(100, 30\)`.
   - Control: allowing a hidden reader at every size still gives DID NOT RAISE; unmutated, the test passes.

**Verification (tree on dev e3a25ae404).**
This was a heavy EPERM window, with machine load up to 50. Every red that came with EPERM (or with a conftest `ImportError`, or a census that read files as empty) was re-run serially until a clean run; the table gives the clean result. One run showed `private_sqlite_helper_unavailable`: a `test_backup_owner_inventory.py` run that was also hit by EPERM. Its clean re-run has only dev's 1 red.

| Check | Branch | Dev e3a25ae404 |
|---|---|---|
| PR smoke (`select_changes`, 23 files, now with `Skills/test_e2e_run_skill_script.py`), one process per file, `-n 4` | 21 files green on the first run. `Chat/test_console_approval_scope_journeys.py` and `test_smoke.py` hit EPERM and passed serially. 662 passed | |
| PR smoke, serial like the light job | 21 files green on the first run. The Chat file (EPERM on migration reads) and `Chatbooks/test_chatbook_export_directory_default.py` (EPERM at import) passed on clean serial re-runs. 662 passed | |
| `Tests/CI` `-n 4` | 2454 passed, 2 skipped; 5 failed with EPERM, and all 5 passed serially | |
| `Tests/Architecture`, serial | 16 reds after clean re-runs, all also red on dev | the same 16 after clean re-runs |
| `ruff check --select F`, changed files | 8 | the same 8 |
| `ruff_gate.py` | RATCHET OK, 1065 (baseline 1099) | |
| preflight | all checks pass | |

The 16 Architecture reds:
- `test_module_size_ratchet`: 10;
- `test_app_string_lookup_census`: 3;
- `test_agents_chat_boundary`, `test_backup_owner_inventory` and `test_recovery_entrypoints`: 1 each.

Two branch reds were environmental, and both checks pass when run cleanly:
- `test_profile_owned_path_inventory`'s CLI test failed when its subprocess hit EPERM on a different source file each time. The CLI itself passed 3 of 3 when run directly on the branch.
- A census run that read many files as empty gave 12 reds. A clean re-run gave dev's 3.

Dev has since moved to abf3c256bf (#4166, TASK-46140, the helper entry-script retry). It touches no file this branch changes.

### Review round 4 (2026-12-13)

A fresh reviewer confirmed round 3's claims 1, 2, 4 and 5 with controls and raised two Minor findings and four nits. All are fixed below.

The coordinator rebased the branch onto dev dc428ba9d5; the patches were unchanged. This round added b4b6df6f07 and 99cb220d4d, and then this notes commit, which is the last commit. Every branch SHA in these notes now names the commit on dc428ba9d5. Results recorded against an older SHA came from the patch-identical commit before a rebase.

- **M1. The different-cause counts.** The paragraph now matches each number to its group in the list:
  - 353 under G3 ("41 directories plus files directly under Tests/");
  - 637 under G2's 11 directories;
  - 47 under Tools, the 12th later directory.

  83 of G3's 353 come from paths the first enrollment commit never enrolled.
- **M2. Stale SHAs.** Every branch SHA in TASK-45911, TASK-45985 and TASK-31971 was re-derived from `git log` on the rebased branch. This covers:
  - the scope line and the SHA table's "Now" column;
  - round 2's commit list and M6 line;
  - round 3.

  The first half's 7c8d531053 and 8871c118f7 now note that they landed as de7917793d and 2f81ad6d21. The bases now say dc428ba9d5, and the "Before" column is unchanged.
- **Line references.** These point at 99cb220d4d:
  - the block header at 1613;
  - `pytest_runtest_teardown` at 331, with the restore call at 350;
  - `_T45911_PROFILE_STATE` at 1819, `_T45911_PROFILE_TREES` at 1835, the fixture at 1928;
  - the `Skills/test_skill_script_runner.py` exclusion at 1777.
- **Claim 4 attribution** (99cb220d4d for the comment).
  - `git log -S` shows that ed75116d83 (2026-09-02, the content stall watchdog) added unguarded `self._resolution.provider` reads on every streamed turn.
  - At b0219b3644 the bridge's resolution reads sat inside the usage-accounting `try`/`except`.
  - So `object()` has failed the scripted turn since ed75116d83, and 1ad2b49d7d only made `.model` the first attribute read.
  - The test went red at 75945d049d. Round 3's item 4 and the comment at `Tests/Skills/test_e2e_run_skill_script.py:260` now say this.
- **Claim 2 wording** (b4b6df6f07 and this commit).
  - The header and the notes no longer say the trees are handed back. Only the paths a test adds under them are removed; a file under a tree that a test changes or deletes is not restored.
  - "every bootstrap_profile test" now reads "many": 675 of the test files that mention `bootstrap_profile` also build an app or use `run_test`.
- **The import inside the finally** (b4b6df6f07). `pytest_runtest_teardown` now imports `restore_config_source_consumers` inside the `finally`, after the profile restore, so an import failure cannot skip the restore.
  - Control: a scratch test wrote `mcp_server_targets.json` and made the hook's import fail once. A module object that raises on attribute access stood in for `config_test_support` until first use. The next test checked that the file was gone.
    - With the old hook (import before the `try`), that check FAILED.
    - With the new hook it passes.
    - In both, the `ImportError` still shows as a teardown error.

**Verification (99cb220d4d on dev dc428ba9d5).**
- `ruff check --select F` on the 37 changed .py files: 8 findings, the same 8 dev dc428ba9d5 has in those files.
- The changed test file plus two enrolled entries that exercise the hook, `-n 4` (`Skills/test_e2e_run_skill_script.py`, `Tests/RuntimePolicy`, `Utils/test_sensitive_paths.py`): 494 passed, 1 failed, no EPERM. The red is `RuntimePolicy/test_server_client_provider_migration_audit.py::test_legacy_server_client_builder_matches_are_listed_in_migration_audit`, which is red on dev and in every earlier run.
- `Tests/CI` at `-n 4`: 2459 passed, 2 skipped, no EPERM.
- preflight: all checks pass on this tree.
<!-- SECTION:NOTES:END -->
