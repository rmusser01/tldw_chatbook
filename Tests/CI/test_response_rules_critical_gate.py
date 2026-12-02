"""TASK-34807: bounded response-rule contracts in the required existing P0 job."""

import shlex
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/derived-artifacts.yml"
SELECTION = {
    "sandboxed": [
        "Tests/Chat/test_response_rules_preparation_custody.py",
        "Tests/DB/test_response_rules_migration.py::test_historical_migrates_using_installed_sql_without_losing_history[80]",
        "Tests/DB/test_response_rules_migration.py::test_rule_lookup_indexes_without_statistics",
        "Tests/Backup_Recovery/test_canvas_recovery_validation.py",
        # TASK-42516 (2026-11-24): test_chachanotes_native76_compatibility.py's
        # node runs with its whole file in dreams-tracking instead.
        "Tests/Chat/test_console_voice_pair_persistence.py::test_voice_promotion_response_rule_residue_refuses_without_mutation",
        "Tests/DB/test_private_sqlite_inventory.py::test_response_rule_import_dispatch_is_exact_and_validated",
    ],
    "restore": [
        "Tests/Backup_Recovery/test_response_rules_restore.py::test_every_accepted_v80_catalog_migrates_to_its_exact_current_variant",
        "Tests/Backup_Recovery/test_response_rules_restore.py::test_restricted_import_preparation_disables_only_qualified_selected_payload",
        "Tests/Backup_Recovery/test_response_rules_restore.py::test_restricted_historical_restore_migrates_only_disposable_copy[76]",
        "Tests/Personal_Context/test_public_imports.py",
    ],
    "admission-sensitive": [
        "Tests/Chat/test_response_rules_trace_admission.py",
        "Tests/Chat/test_response_rules_goal_intersection.py",
        "Tests/Chat/test_response_rules_runtime.py::test_first_send_checks_stored_global_rule_without_prior_manager_use",
        "Tests/Chat/test_response_rules_runtime.py::test_cancelled_rule_db_call_keeps_real_handle_until_own_cleanup",
        "Tests/Chat/test_response_rules_runtime.py::test_real_completed_tool_work_is_retained_during_native_repair",
        "Tests/Chat/test_response_rules_external_hook.py",
        "Tests/Chat/test_response_rules_write_contention.py",
        "Tests/UI/test_response_rules_modal.py::test_saved_edit_stays_selected_and_pinned_for_next_manager_action",
        "Tests/Chat/test_deepseek_explicit_mode.py",
        "Tests/UI/test_response_rules_modal.py::test_manager_detached_subtree_callbacks_do_not_read_widgets",
        "Tests/UI/test_response_rules_modal.py::test_manager_superseded_reload_cannot_replace_current_scope_rows",
        "Tests/UI/test_response_rules_modal.py::test_manager_reload_preserves_edits_made_while_db_is_pending",
        "Tests/Chat/test_response_rules_builder.py::test_new_learning_timestamps_are_canonical_and_old_offsets_still_parse",
    ],
    # TASK-42533 (round 26): the admission-sensitive step's tail runs in its
    # own profile; it carries no response-rule target, only inherited ones.
    "admission-sensitive 2": [],
    # TASK-43740 (round 30): likewise the traced profile.
    "traced": [],
}
INHERITED = {
    "Run the restore Console P0 regression tests": [
        "pytest",
        # TASK-34100.16.1 (round-24 port): the registered-root file, on no
        # lane before, rides this profile's headroom.
        "Tests/Backup_Recovery/test_registered_root_removed.py",
        # TASK-42560 (round 27): the traced actions file (bootstrap_profile),
        # last, after the sandboxed targets, on the same headroom.
        "Tests/Chat/test_console_trace_action_calls.py",
        # TASK-43740: its functions the traced profile runs.
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_an_action_is_traced_and_so_is_the_next_message",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_an_action_on_the_turn_after_a_skipped_failed_reply",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_after_a_failed_action_the_next_message_is_sent",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_a_refused_action_leaves_the_chat_as_it_was",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_keeps_the_next_messages_captured",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_is_refused_unless_every_earlier_call_failed",
        "--deselect=Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_is_proved_by_every_call_its_turn_sent_before_it",
        # TASK-42656 (round 30 review): the default-config send file, last.
        "Tests/Chat/test_console_default_send_capture.py",
        "--timeout=180",
        "--tb=short",
    ],
    # TASK-43740 (round 30): the fifth profile, exactly the functions the two
    # home steps above deselect.
    "Run the traced Console P0 regression tests": [
        "pytest",
        "Tests/UI/test_console_trace_recovery_after_provider_error.py::test_retry_anyway_is_disabled_when_the_send_changed_its_rows",
        "Tests/UI/test_console_trace_recovery_after_provider_error.py::test_retry_response_resumes_the_request_the_app_still_holds",
        "Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_recovered_retry_keeps_regenerate_and_the_next_turn_captured",
        "Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_replay_that_was_not_sent_changes_no_hook_row_and_no_choice",
        "Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_retry_may_drop_rows_of_turns_off_its_branch",
        "Tests/Chat/test_console_trace_action_calls.py::test_an_action_is_traced_and_so_is_the_next_message",
        "Tests/Chat/test_console_trace_action_calls.py::test_an_action_on_the_turn_after_a_skipped_failed_reply",
        "Tests/Chat/test_console_trace_action_calls.py::test_after_a_failed_action_the_next_message_is_sent",
        "Tests/Chat/test_console_trace_action_calls.py::test_a_refused_action_leaves_the_chat_as_it_was",
        "Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_keeps_the_next_messages_captured",
        "Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_is_refused_unless_every_earlier_call_failed",
        "Tests/Chat/test_console_trace_action_calls.py::test_a_recovered_retry_is_proved_by_every_call_its_turn_sent_before_it",
        # Round 30 review: the prompt mix-in retry file, whole, last.
        "Tests/Chat/test_console_prompt_mixin_retry.py",
        "--timeout=180",
        "--tb=short",
    ],
    "Run the sandboxed Console P0 regression tests": [
        "pytest",
        "Tests/Console/test_console_markdown_export.py",
        "Tests/Chat/test_console_trace_row_sources.py",
        "Tests/Chat/test_console_trace_rewritten_tail.py",
        "Tests/Chat/test_console_trace_provenance.py",  # TASK-41508
        "Tests/Agents/test_continuation_error_reasons.py",  # TASK-34100.3
        "Tests/Chat/test_console_trace_domain_append.py",  # TASK-34100.3
        "Tests/Chat/test_console_trace_domain_append_planner.py",  # TASK-34100.3
        "Tests/Chat/test_continuation_destination_identity.py",  # TASK-34100.3
        "Tests/Architecture/test_wizard_lifecycle_guards.py",
        "Tests/DB/test_chachanotes_v74_auxiliary_failure_reason.py",
        "Tests/UI/test_console_composer_run_controls.py::test_disabled_reason_names_the_queue_state_not_send_or_setup",
        "Tests/UI/test_console_composer_run_controls.py::test_queue_state_labels_match_the_prompt_queue_presentation",
        "Tests/UI/test_console_composer_run_controls.py::test_palette_lists_stop_and_the_composer_menu_actions_class_safe",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_a_dead_content_screen_over_only_the_placeholder_takes_the_loud_exit",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_a_recovery_that_raises_is_logged_before_the_loud_exit",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_retiring_a_dead_screen_resumes_a_worker_awaiting_a_screen_above_it",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_pump_loop_ended_matches_what_textual_does_to_the_pump",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_a_retired_screen_is_torn_down_however_its_loop_ended",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_a_dead_screen_whose_unmount_raises_is_still_dropped",
        "Tests/UI/test_app_keep_alive_dead_screen.py::test_a_screen_handler_error_leaves_only_live_screens_on_the_stack",
        "Tests/UI/test_console_project_instruction_choose_folder.py::test_choose_folder_opens_picker_and_applies_the_chosen_binding[enable]",
        "Tests/UI/test_console_conversation_action_menu.py::test_unwritable_save_path_shows_an_error_and_keeps_the_app_running",
        "Tests/UI/test_console_conversation_action_menu.py::test_save_prompt_closes_without_writing_and_restores_focus[cancel]",
        "Tests/Dreams/test_query_synthesis.py",  # TASK-42008
        # TASK-42525 (round 26): the chained-replacement trace file, on no
        # PR lane before.
        "Tests/Chat/test_console_trace_chained_replacement.py",
        # TASK-42656 (round 30 review): the async MCP snapshot file, sandboxed.
        "Tests/Chat/test_console_async_mcp_snapshot.py",
        # TASK-33621.6 / .70 (round 29): the mounted trace-recovery file,
        # bootstrap_profile and last, after the sandboxed targets. Its mix-in and
        # durable node sets run with their whole files in dreams-boundary
        # (TASK-33621.173, round 30).
        "Tests/UI/test_console_trace_recovery_after_provider_error.py",
        # TASK-43740: its functions the traced profile runs.
        "--deselect=Tests/UI/test_console_trace_recovery_after_provider_error.py::test_retry_anyway_is_disabled_when_the_send_changed_its_rows",
        "--deselect=Tests/UI/test_console_trace_recovery_after_provider_error.py::test_retry_response_resumes_the_request_the_app_still_holds",
        "--deselect=Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_recovered_retry_keeps_regenerate_and_the_next_turn_captured",
        "--deselect=Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_replay_that_was_not_sent_changes_no_hook_row_and_no_choice",
        "--deselect=Tests/UI/test_console_trace_recovery_after_provider_error.py::test_a_retry_may_drop_rows_of_turns_off_its_branch",
        "--timeout=180",
        "--tb=short",
    ],
    "Run the admission-sensitive Console P0 regression tests": [
        "pytest",
        "Tests/UI/test_console_terminal_return_input.py",
        "Tests/Agents/test_provider_tool_schema_conformance.py",
        "Tests/Chat/test_console_tool_definition_rejection.py",
        "Tests/Agents/test_local_tool_provider.py::test_todo_update_delete_rule_is_enforced_by_the_handler_not_the_schema",
        "Tests/Chat/test_console_capture_send_triggers.py",
        "Tests/Chat/test_console_trace_rewritten_history.py::test_captured_sends_after_edit_and_resend_keep_trace_capture",
        "Tests/Chat/test_console_trace_rewritten_history.py::test_captured_sends_after_compact_now_keep_trace_capture",
        "Tests/Chat/test_console_trace_rewritten_tail_planner.py::test_planner_gates_keep_the_rewritten_tail_narrow",
        "Tests/Chat/test_console_trace_rewritten_tail_planner.py::test_a_rewritten_tail_is_bounded_by_its_sequence_span_not_its_row_count",
        "Tests/UI/test_console_blocked_send_recovery.py::test_each_trigger_chat_sends_and_renders_the_reply[system-prompt-before-first-send]",
        "Tests/UI/test_console_blocked_send_recovery.py::test_provenance_failure_recovery_actions_work[retry]",
        "Tests/Chat/test_console_compaction_failure.py",
        "Tests/Chat/test_console_compaction_live_session.py::test_live_automatic_compaction_commits_memory_and_the_send_replies",
        "Tests/Chat/test_console_compaction_live_session.py::test_live_compact_now_succeeds_after_real_durable_sends",
        "Tests/Chat/test_console_compaction_live_session.py::test_live_failed_compaction_records_reason_and_discloses_spend",
        "Tests/Chat/test_console_compaction_live_session.py::test_live_failed_compact_now_says_nothing_changed",
        "Tests/Chat/test_console_compaction_live_session.py::test_live_failure_is_not_rebilled_until_the_policy_changes",
        "Tests/UI/test_console_row_menu_action_sweep.py::test_the_sweep_covers_every_declared_action_constant",
        "Tests/UI/test_console_row_menu_action_sweep.py::test_conversation_row_action_never_ends_the_app",
        "Tests/Wizards/test_first_run_provider_catalog.py::test_wizard_provider_list_is_the_settings_picker_set",
        "Tests/Wizards/test_first_run_provider_catalog.py::test_arrowing_through_every_listed_row_keeps_the_step_live",
        "Tests/Wizards/test_first_run_provider_catalog.py::test_a_raising_step_handler_keeps_the_step_and_the_keyboard",
        "Tests/Wizards/test_first_run_provider_catalog.py::test_next_after_a_step_error_never_exits_the_app",
        "Tests/UI/test_console_hook_review_send_freeze.py::test_the_app_pump_answers_ctrl_q_while_the_enter_review_is_open",
        "Tests/UI/test_console_hook_review_send_freeze.py::test_a_declined_send_review_settles_and_keeps_the_draft",
        "Tests/UI/test_console_hook_review_send_freeze.py::test_allow_all_resumes_the_captured_send_exactly_once",
        # TASK-42525 (round 26, 2026-11-25): the failed-call retry rule file,
        # last; it left dreams-boundary for that job's budget.
        "Tests/Chat/test_console_failed_call_retry_ownership.py",
        "--timeout=300",
        "--tb=short",
    ],
    # TASK-42533 (round 26, 2026-11-24): the admission-sensitive step's tail,
    # moved whole and in order into its own matrix profile.
    "Run the admission-sensitive 2 Console P0 regression tests": [
        "pytest",
        # PR #3345: moved whole from Admission 4 into this existing lane.
        "Tests/Chat/test_workflow_planning_native.py",
        # Round 16 (TASK-41508, TASK-41511): trace files and the capture file.
        "Tests/Chat/test_console_project_instruction_traces.py",
        # TASK-42472 (round 24, 2026-11-24): dev's captured-retry contract, on
        # no lane while the stack refused it.
        "Tests/Chat/test_console_trace_model_retries.py",
        "Tests/Chat/test_console_trace_failed_tool_run.py",
        "Tests/Chat/test_console_trace_discarded_tool_run.py",
        "Tests/Chat/test_console_agent_call_thinking.py",
        "Tests/Performance/test_console_skill_discovery_genuine_capture.py",
        # TASK-42652 (round 30): moved here from the admission-sensitive head.
        # TASK-41319: a wrapped skill collaborator's Send (follow-ups burn-down lanes, 2026-11-18).
        "Tests/Chat/test_console_send_wrapped_skill_collaborators.py",
        # TASK-41642/41643: wrapped collaborators on the received route and in skill
        # discovery, and a subclassed controller's queue (2026-11-19).
        "Tests/UI/test_console_received_route_wrapped_collaborators.py",
        "Tests/UI/test_console_skill_discovery_wrapped_collaborators.py",
        "Tests/UI/test_console_queue_subclass_controller.py",
        # TASK-42342 (2026-11-22): the held prompt mix-in reads, and a
        # controller read started during Close's hook drain.
        "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_a_prompt_mixin_read_and_refuses_a_new_one",
        "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_a_controller_read_issued_during_its_hook_drain",
        # TASK-34975 (PR #3493 port, 2026-11-22): the held context-display read.
        "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_context_display_and_refuses_a_new_read",
        "Tests/Chat/test_console_trace_admission_gc.py::test_collection_between_admission_and_reservation_preserves_exact_revision",
        "Tests/Chat/test_console_trace_admission_gc.py::test_canonical_ancestry_cannot_retain_payload_through_another_owners_policy",
        "Tests/Chat/test_console_retry_json_wire.py::test_json_schema_retry_fence_precedes_actual_http[unchanged-groq]",
        "Tests/Chat/test_console_retry_json_wire.py::test_json_schema_retry_fence_precedes_actual_http[changed-type-groq]",
        "Tests/Chat/test_console_retry_json_identity.py::test_failed_retry_rejects_python_equal_json_changes[true-to-one-response_format-deepseek]",
        "Tests/Chat/test_console_retry_json_identity.py::test_failed_retry_rejects_python_equal_json_changes[unchanged-response_format-deepseek]",
        "Tests/Chat/test_console_native_commit.py::test_owned_native_commit_drains_original_callback_and_connection_after_global_cancel",
        "Tests/Chat/test_console_shared_tool_cache.py::test_stock_cold_adopts_once_and_warm_reuses_without_payload_decode",
        "Tests/Chat/test_console_context_presentation_current.py::test_context_display_retains_exact_native_handle_through_cancel[True]",
        "Tests/UI/test_console_hook_refresh_lifetime.py::test_cancelled_visit_drains_actual_native_custody[True]",
        "Tests/UI/test_console_received_intent_feedback.py::test_actual_send_receives_intent_before_original_configuration_read",
        "Tests/UI/test_console_browser_current_native_lifetime.py::test_current_host_shutdown_drains_original_browser_callback[all_created-False]",
        "Tests/UI/test_console_preparing_current_sources.py::test_preparing_changed_source_after_original_tab_await_replays_full",
        "Tests/UI/test_console_final_poll_completion.py::test_idle_final_poll_waits_for_original_full_refresh",
        "Tests/Performance/test_collections_extraction_shutdown.py::test_collections_shutdown_retains_real_interrupted_settlement[all_created]",
        "--timeout=300",
        "--tb=short",
    ],
    "Run Dreams and Guardian boundary contracts": [
        "pytest",
        "Tests/Backup_Recovery/test_async_file_participant_lifetimes.py",  # TASK-38759, first
        "Tests/Dreams/test_dispatch_currentness.py",
        "Tests/Dreams/test_cycle_service.py::test_mixed_profile_cycle_keeps_topic_and_goal_stories_without_changing_budgets",
        "Tests/Dreams/test_cycle_service.py::test_no_goal_mark_or_list_marker_ever_reaches_the_search",
        "Tests/Dreams/test_cycle_service.py::test_cycle_and_check_cannot_both_spend_the_last_search",
        "Tests/Guardian/test_live_discovery_consent.py",
        "Tests/Guardian/test_captured_dispatch_ownership.py",
        "Tests/Guardian/test_daily_native_lifecycle.py",
        "Tests/Guardian/test_crisis_provenance.py",
        "Tests/Guardian/test_crisis_resources.py",
        "Tests/Backup_Recovery/test_guardian_owner.py",
        "Tests/Backup_Recovery/test_dreams_owner.py",
        "Tests/Backup_Recovery/test_guardian_activation.py",
        "Tests/Backup_Recovery/test_dreams_activation.py",
        "Tests/Backup_Recovery/test_restored_source_first_fetch.py",
        "Tests/Backup_Recovery/test_collections_provenance_owner.py",
        "Tests/Library/test_library_artifacts_dreams.py",
        "Tests/Watchlists/test_runtime_name_literals.py",
        "Tests/Notifications/test_notification_toast_markup.py",
        "Tests/Chat/test_local_server_discovery.py",  # TASK-36532
        "Tests/Chat/test_local_server_discovery_engines.py",  # TASK-38717
        "Tests/Chat/test_provider_tls_failures.py",  # TASK-38717
        "Tests/Architecture/test_guarded_modal_quit_census.py",  # TASK-38747
        "Tests/Chat/test_console_rail_state_prune.py",  # TASK-38722
        "Tests/Backup_Recovery/test_guarded_raw_evidence_reuse.py",  # TASK-38758
        "Tests/LLM_Management/test_vllm_profiles.py",  # TASK-38759
        "Tests/Chat/test_qwencloud_provider_contract.py",  # TASK-38966
        "Tests/Architecture/test_console_agent_bridge_light_surface_wiring.py",  # TASK-34100.5.3.2
        "Tests/Agents/test_full_agent_tools_upgrade.py",  # TASK-34100.5.3.2
        "Tests/App/test_full_agent_tools_upgrade_boot.py",  # TASK-34100.5.3.2
        "Tests/Wizards/test_first_run_tools_posture.py",  # TASK-34100.13
        "Tests/Wizards/test_first_run_appearance_comfort.py",  # TASK-34100.13
        "Tests/Utils/test_startup_splash_policy.py",  # TASK-34100.13
        "Tests/Wizards/test_first_run_full_track_shape.py",  # TASK-34100.13
        "Tests/Wizards/test_first_run_search_step.py",  # TASK-34100.13
        "Tests/Wizards/test_first_run_speech_engine_choice.py",  # TASK-34100.13
        "Tests/Wizards/test_first_run_welcome_copy.py",  # TASK-34100.13
        "Tests/UI/test_library_modal_dismissal.py",  # TASK-38985
        "Tests/UI/test_library_adaptive_reader_closeout.py::test_closeout_single_app_route_cycle",  # TASK-39052
        "Tests/Web_Server/test_mobile_service.py",  # TASK-39049
        "Tests/Web_Server/test_mobile_shared_console.py::test_phone_and_desktop_share_native_light_surface_bridge",
        "Tests/DB/test_sync_log_retention.py",  # TASK-39049
        "Tests/Backup_Recovery/test_console_sync_maintenance.py",  # TASK-39043
        "Tests/Chat/test_automatic_wake_recovery.py",  # TASK-39043
        # PR #3345: the two trace files retain their guarded tail placement.
        "Tests/Chat/test_console_trace_slot_drop.py",
        "Tests/Chat/test_console_child_preset_fallback_trace.py",
        # PR #3345: the 14 stock skill-trust cases moved from recovered suites.
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[cancel]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[recancel]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[shutdown]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[denied]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[ready]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[custom]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[local_winner]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[app_winner]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[runtime_dispose]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[runtime_replacement]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[app_closing]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[helper_binding]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[helper_body]",
        "Tests/Performance/test_console_skill_trust_stock_owned.py::test_stock_console_skill_setup_has_original_owned_lifetime[metadata_body]",
        "--storage-lease-guard",  # TASK-38986
        "--timeout=180",
        "--tb=short",
    ],
    "Run Dreams admission-sensitive contracts": [
        "pytest",
        # TASK-33621.173: the sandboxed mix-in files first.
        "Tests/Chat/test_console_prompt_mixin_composition.py",
        "Tests/Chat/test_console_prompt_mixin_values.py",
        "Tests/Dreams/test_boot_dispatch_admission.py",
        "Tests/Library/test_capture_url_provenance.py::test_actual_capture_first_and_retry_apply_egress_at_every_hop",
        "Tests/Subscriptions/test_local_watchlists_service.py",
        "Tests/Watchlists/test_watchlists_bulk_source_authoring.py",
        "Tests/UI/test_settings_dreams_guardian_native_lifecycle.py",
        # TASK-33621.173: the bootstrap_profile mix-in suites and the durable
        # round-1 file, last.
        "Tests/DB/test_console_prompt_mixins.py",
        "Tests/Chat/test_console_prompt_mixin_admission.py",
        "Tests/Chat/test_console_prompt_mixin_forks.py",
        "Tests/Chat/test_console_prompt_mixin_journey.py",
        "Tests/Chat/test_console_prompt_mixin_caching.py",
        "Tests/Chat/test_console_durable_turn_fix_round1.py",
        "--timeout=300",
        "--tb=short",
    ],
}


#: Where each inherited pytest step runs. TASK-34986 moved the two Dreams
#: steps out of console-p0-gate, verbatim, into dreams-boundary.
STEP_JOBS = {
    "Run the restore Console P0 regression tests": "console-p0-gate",
    "Run the sandboxed Console P0 regression tests": "console-p0-gate",
    "Run the admission-sensitive Console P0 regression tests": "console-p0-gate",
    "Run the admission-sensitive 2 Console P0 regression tests": "console-p0-gate",
    "Run the traced Console P0 regression tests": "console-p0-gate",
    "Run Dreams and Guardian boundary contracts": "dreams-boundary",
    "Run Dreams admission-sensitive contracts": "dreams-boundary",
}


# ADR-103, 2026-11-04: retain the inherited roster while the bounded UI lane
# owns this sweep; the census and P0 contracts enforce exactly-once coverage.
UI_ROUTED_SWEEP = (
    "Tests/UI/test_console_row_menu_action_sweep.py::test_the_sweep_covers_every_declared_action_constant",
    "Tests/UI/test_console_row_menu_action_sweep.py::test_conversation_row_action_never_ends_the_app",
)


def validate(document):
    jobs = document["jobs"]
    commands = {}
    for job_name in sorted(set(STEP_JOBS.values())):
        job = jobs[job_name]
        assert job["timeout-minutes"] == 35
        assert len(job["steps"]) == (8 if job_name == "console-p0-gate" else 5)
        assert (
            job["if"]
            == "needs.preflight.outputs.full == 'true' && (github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && (inputs.nightly || inputs.release || inputs.pr != '' || github.ref != 'refs/heads/dev')))"
        )
        assert not job.get("continue-on-error", False)
        assert job_name in jobs["derived-artifacts"]["needs"]
        for s in job["steps"]:
            if s.get("run", "").lstrip().startswith("pytest"):
                assert STEP_JOBS.get(s["name"]) == job_name, s["name"]
                commands[s["name"]] = s
    assert set(commands) == set(INHERITED)
    for name, inherited in INHERITED.items():
        step = commands[name]
        assert not step.get("continue-on-error", False)
        label = next((label for label in SELECTION
                      if name == f"Run the {label} Console P0 regression tests"), None)
        assert step.get("if") == (
            "${{ !cancelled() && matrix.profile == '" + label + "' }}"
            if label else "${{ !cancelled() }}"
        )
        tokens = shlex.split(step["run"].replace("\\\n", " "), comments=True)
        added = SELECTION[label] if label else []
        for target in added:
            assert tokens.count(target) == 1, target
        assert [token for token in tokens if token not in added] == [
            token for token in inherited if token not in UI_ROUTED_SWEEP
        ]
        assert not {
            "-k",
            "-m",
            "--ignore",
            "--deselect",
            "--collect-only",
        }.intersection(tokens)
        # TASK-43740: a deselect may only hand a node to the traced profile.
        traced = commands.get("Run the traced Console P0 regression tests")
        moved = set(shlex.split(traced["run"].replace("\\\n", " "))) if traced else set()
        for token in tokens:
            if token.startswith("--deselect="):
                assert token.split("=", 1)[1] in moved, token


def test_rule_critical_targets_execute_without_altering_inherited_processes():
    validate(yaml.safe_load(WORKFLOW.read_text()))


def _executable_targets(step):
    tokens = shlex.split(step["run"].replace("\\\n", " "), comments=True)
    return [token for token in tokens if token.startswith("Tests/")]


_ADMISSION_2 = "Run the admission-sensitive 2 Console P0 regression tests"


@pytest.mark.parametrize(
    "name,target",
    [
        (f"Run the {label} Console P0 regression tests", target)
        for label, targets in SELECTION.items()
        for target in targets
    ]
    # TASK-42533: the split-off tail is pinned token by token in INHERITED.
    + [(_ADMISSION_2, t) for t in INHERITED[_ADMISSION_2] if t.startswith("Tests/")],
)
@pytest.mark.parametrize("damage", ["remove", "comment"])
def test_missing_or_comment_only_rule_target_is_rejected(name, target, damage):
    document = yaml.safe_load(WORKFLOW.read_text())
    step = next(
        s
        for s in document["jobs"]["console-p0-gate"]["steps"]
        if s.get("name") == name
    )
    assert target in _executable_targets(step)
    lines = step["run"].splitlines()
    step["run"] = "\n".join(
        ("# " + line if damage == "comment" else "") if target in line else line
        for line in lines
    )
    with pytest.raises(AssertionError):
        validate(document)


@pytest.mark.parametrize(
    "damage",
    [
        "filter",
        "deselect",
        "ignore",
        "collect",
        "continue",
        "condition",
        "cap",
        "aggregate",
    ],
)
@pytest.mark.parametrize("label", ["admission-sensitive", "admission-sensitive 2"])
def test_suppressed_or_weakened_critical_process_is_rejected(damage, label):
    document = yaml.safe_load(WORKFLOW.read_text())
    job = document["jobs"]["console-p0-gate"]
    step = next(
        s
        for s in job["steps"]
        if s.get("name") == f"Run the {label} Console P0 regression tests"
    )
    if damage in {"filter", "deselect", "ignore", "collect"}:
        step["run"] += {
            "filter": " -k never",
            "deselect": " --deselect=" + _executable_targets(step)[0],
            "ignore": " --ignore=Tests/Chat",
            "collect": " --collect-only",
        }[damage]
    elif damage == "continue":
        step["continue-on-error"] = True
    elif damage == "condition":
        step["if"] = "false"
    elif damage == "cap":
        job["timeout-minutes"] = 25
    else:
        document["jobs"]["derived-artifacts"]["needs"].remove("console-p0-gate")
    with pytest.raises(AssertionError):
        validate(document)


UI_PHASE_SELECTION = (
    "Tests/UI/test_response_rules_end_to_end.py::test_learn_repair_reopen_and_exclude_through_console",
    "Tests/UI/test_console_response_rules.py::test_mapped_learning_phase_and_stop_follow_live_helper",
    "Tests/UI/test_console_response_rules.py::test_rule_phase_events_project_only_the_mounted_current_session",
    *UI_ROUTED_SWEEP,
)


def _validate_ui_phase_membership(census_path):
    from scripts.check_ui_pr_gate_census import read_census, shard

    entries = read_census(census_path)
    # The UI lane's own shard count (TASK-34917 took it from four to six).
    total = len(
        yaml.safe_load(WORKFLOW.read_text())["jobs"]["ui-fast-lane"]["strategy"][
            "matrix"
        ]["shard"]
    )
    shards = [shard(entries, index, total) for index in range(total)]
    for target in UI_PHASE_SELECTION:
        assert sum(part.count(target) for part in shards) == 1


def test_native_phase_controls_are_executable_in_required_ui_census():
    _validate_ui_phase_membership(ROOT / "scripts/ui_pr_gate_census.txt")


@pytest.mark.parametrize("target", UI_PHASE_SELECTION)
@pytest.mark.parametrize("damage", ["remove", "comment", "duplicate"])
def test_missing_comment_only_or_duplicate_native_phase_control_is_rejected(
    tmp_path, target, damage
):
    original = (ROOT / "scripts/ui_pr_gate_census.txt").read_text()
    replacement = {
        "remove": "",
        "comment": "# " + target,
        "duplicate": target + "\n" + target,
    }[damage]
    damaged = original.replace(target, replacement)
    path = tmp_path / "census.txt"
    path.write_text(damaged)
    with pytest.raises(AssertionError):
        _validate_ui_phase_membership(path)
