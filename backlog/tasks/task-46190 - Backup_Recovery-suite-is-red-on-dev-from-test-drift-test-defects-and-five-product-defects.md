---
id: TASK-46190
title: Backup_Recovery suite is red on dev from test drift, test defects and five product defects
status: In Progress
assignee: []
created_date: '2026-12-12 09:07'
labels:
  - backup-recovery
  - dev-red
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 110 Tests/Backup_Recovery nodes fail on dev. Another session measured them on dev 3a9adfec6a: 119 failed and 15 errors in its 340 nodes at -n 4, 3 of them EPERM. The same ids on dev 87e7233194 gave 96 failed and 15 errors with no EPERM (2026-12-12). No PR lane runs most of these files, so their reds sit on dev unseen and hide any real Backup_Recovery regression.

Grouped by cause, the reds are a mix:
- test doubles that predate attributes the product now reads (a restore plan without `retained_configs`, a `run_worker` stub that returns nothing);
- tests that still call removed methods or count reads a newer feature also makes;
- five product defects:
  - two dialogs render user text as markup: the MCP restored-root review dialog and the delete confirmation dialog;
  - the change-review provider's database reads and its revert keep a worker handle open;
  - the MCP permission store shows a store still awaiting its recovery review, through its display getters and its strict reader;
  - app shutdown skips the other app-owned lifecycles when a cancellation arrives while the project index drains.

Each node needs its own cause. This task tracks the burn-down batch by batch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every Backup_Recovery node red on dev 87e7233194 is either green, or points to a filed task that names its product defect or owner decision
- [ ] #2 Each test-side change re-pins to a deliberate product change and cites the commit; no assertion is weakened
- [x] #3 Each product fix has a regression test that fails without it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Status 2026-12-12. Branch arch/bl-br-reds, rebased onto dev 02768d14b8 (the earlier private_sqlite_lock_preservation commit was dropped because dev's b71e21ba48 re-pinned the same line).

**Unit and method.** Counts are pytest node ids, run at -n 4 through run.sh. Every run was grepped for EPERM and helper_unavailable bursts; the affected nodes were re-run serially and those failures are not counted.

**Reconciling the numbers:**
- The Description's measurements: 134 ids red on 3a9adfec6a (119 failed, 15 errors), and 111 red on 87e7233194 (96 failed, 15 errors). The 111 are 110 Backup_Recovery nodes plus 1 Tests/DB node.
- The 20 rag_definition_relocation nodes that 75293e0fb1 re-pins are among the 134 but not the 111.
- The first six commits cleared 50 of the 111:
  - mcp_recovery_controls 15: product fix 06e812e2bf;
  - recovered_media 10 and mcp_recovery_catalog 6: 75293e0fb1;
  - console_read_retirement 3: 9209fb16cf;
  - briefing_audio_dependencies 15 and briefing_audio_restore 1: 47a172537e. These now SKIP without the optional pydub; they are not green.
- That left the 61 ids listed below: 60 Backup_Recovery nodes plus the Tests/DB node.
- At the rebase, 3 of the 61 were already green: navigation_maintenance[flush] (f6e7174135); the Tests/DB node (dev's b71e21ba48); created_owner_rollback[projects] (5/5 green here, no change; a reviewer's runs failed it twice with `release_capability_unavailable` from `qualification._release_for_roots`, which reads the helper and filesystem facts of the machine it runs on, and this branch touches none of that code). Batch 2 turned 31 green and batch 3 turned 9 green. 18 stay red, each with a filed task.

**Product defects fixed (each with a test red before and green after):**
1. **MCP restored-root review dialog** rendered markup (06e812e2bf).
2. **Change-review provider kept worker handles open.**
   - Its reads were owned in 9209fb16cf.
   - Its revert write (revert_paths → update_change_snapshot_reverted), which Console runs on a bare thread when there is no native Undo issuer (non-POSIX), was owned in 2ebd5703ea.
   - Test: test_change_review_revert_retirement[revert].
3. **MCP permission store read unreviewed recovered policy.**
   - f2cff44958 gated the raw display getters. Its message overstated their role: no production code calls them.
   - The real exposure was read_snapshot_strict / read_profile_inventory_snapshot. Workflow effects (check_detailed(strict=True), with no activation gate first), session approvals, the MCP workbench and Tool Packs decide on them, and they answered "allow" from a foreign policy in an unbound fresh root.
   - Gated in cabd65d9dd. Test: test_actual_unbound_fresh_root_never_selects_foreign_context, which now also checks both strict readers and cannot pass through `except PermissionError`.
4. **A cancelled app shutdown skipped every owner after the project index.**
   - The step was added by 8e83a474a5 (merged in #3204, 6ac357de1f), not 729a512a21 as a8119c7123's message says.
   - Impact: on dev, `_shutdown` re-ran the method after a cancellation, so those owners were reached on the retry. The loss was real for direct callers (the on_unmount fallback and tests).
   - a8119c7123 held the cancellation; 05cf385db2 moved the hold into Workspaces/project_index/runtime.close_index_first, so app_lifecycle.py is back to its 2167-line budget. A later owner's own error now keeps the held cancellation as its `__cause__`, so it is never lost.
   - Tests: test_actor_pack_boot_physical_ownership[owned_lifecycles] and Tests/Workspaces/test_project_index_close_first.py (3 nodes).
5. **DeleteConfirmationDialog** rendered user titles as markup (5be0a8c506). Test: test_delete_confirmation_dialog_literal_text.

**Test drift**, each re-pinned with its product commit cited and a negative control:
- credential_admission_recovery (7): e1af5779ef.
- mcp_recovery_review (3): fb57802acd. mcp_recovery_review (2): 3a6f692a46.
- admission_closed_gate (2) and replacement_admission_recovery[unrelated]: f177f84302. For [unrelated] the refusal is layered, so the control is the pre-change file-only removal.
- character scope_check (2) and finite_batch (2): 95ca4bf47b. known_conversation[custom_db]: fd87db07f4.
- missing_config_publication (3): 060f99cdca. rag_profile_admission (3): 2a34af1f0b. bootstrap (1): 6fdf5ecd8f.
- speech_delivery[stop]: 9ec50c6143. Correction to 8b7c4cc824's message, which says no caller sends a Stop that names a message but no lifecycle: message.py:1811-1815 sends one when the Console owns no speech for the message (stop_owner None). Traced: the Console's only TTSPlaybackLifecycle is its speech request's own (message.py:1289); the other two, tts_events.py:1163 (Buddy) and :1315 (hands-free), carry synthetic `buddy-`/`handsfree-` message ids that no Console Stop names. The Console's lifecycle stays `_console_speech_owner` until it ends or is replaced. So a deferred autoplay always carries a lifecycle the Console Stop names, and a lifecycle-less Stop meets no Console autoplay. Not a defect.
- settings_rag write chains (3): c4f25178a4.
- mcp_recovery_catalog, recovered_media, navigation[flush]: see their commits.

**Test defects (never green; no product drift to cite):**
- console_read_retirement "changes" route: it called a method f9a06ff625 had deleted (2026-08-26) before the test was written (b5251e9a6e).
- rag_definition_relocation: its plan double lacked retained_configs, which arrived with the test in b5251e9a6e.
- settings_rag[save_entry]: the save action read the vllm fence (a07658b34b) before the test existed. The later reads (d5841d021c, cbf2257c53) were added on top.
- installed_validation_maintenance study (2) and sqlite (2): wrong selectors and a stale validator double, both hidden until 0710072955 fixed the study_store call.
- skills_chatbooks_lifetimes[scratch|sandbox]: a non-private harness parent (TASK-32560). [chatbooks] was a race against the worker's asyncio.run teardown, fixed with a bounded wait (0f75f04f06).
- test_bootstrap's two unused imports were removed (86babeac65).

**Still red, each pointing to a filed task:** see the list below. TASK-46500 and TASK-46501 are owner decisions; TASK-46502..46508 are defects or harness gaps with their evidence; TASK-42241 is the console_guidance pair.

**AC #1 is open on one point.** All 61 ids are green or point to a filed task. Of the other 50 of the 111, 34 are green. The 16 briefing_audio nodes skip without the optional pydub (47a172537e). They are neither green nor filed. They need one run with pydub installed (nightly-deep.yml installs it) before AC #1 can be ticked.

**The 61 ids** (relative to Tests/Backup_Recovery unless shown in full):
- green: `test_actor_pack_boot_physical_ownership.py::test_actor_pack_boot_retains_physical_outcome[owned_lifecycles]`
- green: `test_admission_closed_gate.py::test_normal_waits_at_closed_requested_gate_before_scanning_roots[True]`
- green: `test_admission_closed_gate.py::test_uncancellable_busy_gate_wait_uses_native_blocking_lock[True]`
- green: `test_bootstrap.py::test_interrupted_registration_leaves_fail_closed_evidence`
- green: `test_character_known_conversation_refresh.py::test_known_conversation_refresh_preserves_native_checks_and_fallbacks[custom_db-5-3-1]`
- green: `test_character_refresh_finite_batch.py::test_active_display_keeps_dynamic_custom_no_argument_dispatch[scope_await-refresh-False]`
- green: `test_character_refresh_finite_batch.py::test_active_display_keeps_dynamic_custom_no_argument_dispatch[scope_await-refresh-True]`
- green: `test_character_scope_check_one_helper.py::test_unchanged_read_overtaken_before_retirement_is_not_unchanged[database-switch]`
- green: `test_character_scope_check_one_helper.py::test_unchanged_read_overtaken_before_retirement_is_not_unchanged[invalidated]`
- red, TASK-42241: `test_console_guidance_readiness.py::test_native_display_pairs_preserve_outputs_and_later_fresh_send_guard`
- red, TASK-42241: `test_console_guidance_readiness.py::test_native_guidance_is_coherent_and_refreshes_after_real_settings_save`
- red, TASK-46503: `test_console_video_lifetime.py::test_console_video_native_completion_precedes_core_pause[adoption]`
- red, TASK-46503: `test_console_video_lifetime.py::test_console_video_native_completion_precedes_core_pause[generation]`
- green: `test_created_owner_rollback.py::test_later_rollback_retires_the_files_a_restore_created[projects]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_publish:before-None]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_retire:native-None]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_retire:observed-None]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_unpublish:native-None]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_unpublish:observed-None]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_unpublish:observed-held]`
- green: `test_credential_admission_recovery.py::test_exact_credential_file_namespace_recovers_actual_move[credential_unpublish:observed-parent]`
- red, TASK-46500: `test_directory_metadata_rollback.py::test_child_rename_without_recorded_directory_timestamp_remains_fenced`
- green: `test_installed_validation_maintenance.py::test_actual_study_quiz_core_aliases_validate_as_one_private_file[False]`
- green: `test_installed_validation_maintenance.py::test_actual_study_quiz_core_aliases_validate_as_one_private_file[True]`
- green: `test_installed_validation_maintenance.py::test_actual_validation_keeps_native_writer_blocked_until_callback_retires[False-sqlite]`
- green: `test_installed_validation_maintenance.py::test_actual_validation_keeps_native_writer_blocked_until_callback_retires[True-sqlite]`
- green: `test_mcp_recovery_review.py::test_actual_captured_retained_mcp_destination_rejects_foreign_mapping`
- green: `test_mcp_recovery_review.py::test_actual_next_restore_reviews_edited_fresh_definitions_and_retains_history`
- green: `test_mcp_recovery_review.py::test_actual_rebackup_retains_fresh_and_historical_mcp_files`
- green: `test_mcp_recovery_review.py::test_actual_review_retains_accepted_native_lifetime[nested]`
- green: `test_mcp_recovery_review.py::test_actual_review_retains_accepted_native_lifetime[worker_cancel]`
- green: `test_mcp_recovery_review.py::test_actual_unbound_fresh_root_never_selects_foreign_context`
- red, TASK-46504: `test_merged_startup_worker_retirement.py::test_startup_worker_retires_own_native_handle[cancel-collections]`
- red, TASK-46504: `test_merged_startup_worker_retirement.py::test_startup_worker_retires_own_native_handle[cancel-offline]`
- green: `test_missing_config_publication.py::test_missing_installed_config_file_uses_existing_scope[runtime.source_state]`
- green: `test_missing_config_publication.py::test_missing_installed_config_file_uses_existing_scope[ui.emoji_recents]`
- green: `test_missing_config_publication.py::test_missing_installed_config_file_uses_existing_scope[ui.state]`
- green: `test_navigation_maintenance.py::test_navigation_maintenance[flush]`
- red, TASK-46502: `test_note_import_receipts_roundtrip.py::test_native_note_import_receipt_restores_with_fresh_passive_reads`
- red, TASK-46508: `test_projection_enhanced_recovery.py::test_actual_enhanced_factory_recovery[fresh]`
- red, TASK-46505: `test_projection_publication.py::test_restored_whole_root_requires_reconciliation[isolated]`
- red, TASK-46505: `test_projection_publication.py::test_restored_whole_root_requires_reconciliation[replace]`
- green: `test_rag_profile_admission.py::test_profile_write_admission[failure]`
- green: `test_rag_profile_admission.py::test_profile_write_admission[selfheal]`
- green: `test_rag_profile_admission.py::test_profile_write_admission[writer]`
- green: `test_replacement_admission_recovery.py::test_recovery_admission_refuses_unproven_missing_roots[unrelated]`
- red, TASK-46501: `test_restore_container_topology.py::test_existing_synthetic_parent_keeps_required_missing_local_container`
- red, TASK-46507: `test_runtime_complete_capture.py::test_actual_app_captures_voice_and_reference_bytes_before_packaging`
- red, TASK-46506: `test_runtime_complete_capture.py::test_known_constructor_selected_voice_root_requires_declaration`
- red, TASK-46502: `test_selected_local_options_roundtrip.py::test_selected_local_options_restore_with_passive_native_reads`
- green: `test_settings_rag_definition_actions.py::test_actual_settings_native_write_and_delivery_chains[crud]`
- green: `test_settings_rag_definition_actions.py::test_actual_settings_native_write_and_delivery_chains[save]`
- green: `test_settings_rag_definition_actions.py::test_actual_settings_native_write_and_delivery_chains[status]`
- green: `test_settings_rag_definition_actions.py::test_paused_settings_dispatch_preserves_result_and_pending_state[save_entry]`
- red, TASK-46502: `test_shared_chatbook_registry.py::test_actual_shared_registry_capture_preserves_both_profile_zip_references`
- green: `test_skills_chatbooks_lifetimes.py::test_script_output_source_refusal_precedes_first_directory_creation[sandbox]`
- green: `test_skills_chatbooks_lifetimes.py::test_script_output_source_refusal_precedes_first_directory_creation[scratch]`
- green: `test_speech_delivery_maintenance.py::test_accepted_speech_delivery[stop]`
- red, TASK-46502: `test_tts_retained_references_roundtrip.py::test_deferred_loose_voice_retains_catalog_and_wav_without_binding`
- red, TASK-46502: `test_workspace_shadow_roundtrip.py::test_native_workspace_shadow_history_restores_with_fresh_passive_reads`
- green: `Tests/DB/test_private_sqlite_lock_preservation.py::test_copy_borrows_one_two_slot_envelope_for_sequential_preparations`

**Verification after the review fixes** (HEAD 0ac634f4fa, 2026-12-12):
- **Changed test files (23) at -n 4:** 349 passed, 3 failed. The 3 hit EPERM and pass serially.
- **The 61 ids at -n 4:** 18 failed, exactly the 18 listed with tasks.
- **Dev smoke selection (28 targets):** 399 passed, 6 failed. The 6 hit EPERM and pass serially.
- **Tests/Architecture serially:** 17 failed. 16 also fail with origin/dev's product files (10 size ratchets, 6 others); 1 was an EPERM in a child and passes serially. app_lifecycle.py is 2167 lines against its 2167 budget.
- **Static checks:** ruff F is clean on all 29 changed .py files; ruff format drift is identical to dev; ruff_gate.py is OK; preflight passes.

**Other dev reds seen while verifying (not this branch's):**
- the module-size ratchet for 10 modules (agent_runtime, agent_service, local_tool_provider, console_chat_controller and 6 more): their line counts are identical on origin/dev;
- 7 Chat/Tools/UI nodes (agent swap/diff, document expansion gate, settings tools section), red with origin/dev's product files.

**Second review fixes** (2026-12-13):
- **Strict permission reads fail closed.** `read_snapshot_strict` read a store whose recovery review was pending, or whose review state could not be checked, as missing. Tool Pack receipt reconciliation then took the referenced set as empty and unlinked receipts older than a day that the real profiles reference; one EPERM during startup was enough. It now raises `PermissionStoreSnapshotError("unavailable")`, so `read_profile_inventory_snapshot` refuses too. Every strict caller fails closed on it: the built-in gate refuses; Tool Pack listing and reconciliation report `authority_unavailable`, import reports `store_invalid` and bind `lifecycle_invalid`; a session approval raises the refusal, as it already did for an unreadable store. The new test in `Tests/MCP/test_permission_store_read_errors.py` fails on the previous seam with `DID NOT RAISE`. The unbound-root recovery test now expects the refusal. A/B over the 14 MCP files red in a broad run (Tests/MCP, Tool_Packs, Workflows, the gate, the workbench, the Backup_Recovery MCP files): both runs fail the same 20 nodes, with this seam and with the previous one.
- **Held cancellation and the owner's own chain.** `close_index_first` attaches the held cancellation as the owner error's cause only when that error has no chain of its own; otherwise it adds a note. New test. `_index_closed` is keyword-only.
- **Git trust dialog.** `SessionGitTrustDialog` escaped the repository path for markup, but `ConfirmationDialog` renders its message literally, so a `[` showed a stray backslash, and the test pinned that backslash. The escape and the now-unused `markup` flag are gone, and the test expects the path as written.
- **Notes.** The Description names the five product defects. The speech trace names the Buddy and hands-free lifecycles.
- **Checks.** The size ratchet run serially gives the same 10 dev rows, none of them a file this branch touches. ruff F is clean on the changed files.
- **Third review (2026-12-13):** no Important findings. While a review is pending, the MCP hub's Permissions profile selector shows its existing disabled "Tool policy profiles unavailable" entry, the same as for any unreadable store. It gives no review-specific hint, because the strict seam deliberately does not tell a pending review from a failed review check, so such a hint could be wrong. The recovery-review dialog remains the way forward. A long docstring line in `close_index_first` is reflowed.
- **Dev red found while verifying, fixed elsewhere:** `Tests/UI/test_tool_profile_app_ownership.py::test_tool_writes_drain_before_a_later_owner_can_fail` (TASK-46510, #4178).
<!-- SECTION:NOTES:END -->
