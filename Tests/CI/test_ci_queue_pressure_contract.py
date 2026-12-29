"""Contracts for the bounded fast PR lane and comprehensive CI cadence."""

from __future__ import annotations

import ast
import copy
import fnmatch
import re
import shlex
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_ROOT = PROJECT_ROOT / ".github" / "workflows"
PULL_REQUEST_TYPES = ["opened", "synchronize", "reopened", "ready_for_review"]
PUSH_ONLY_CANCELLATION = (
    "${{ github.event_name == 'push' && github.ref != 'refs/heads/main' }}"
)
PR_TEST_RUNNER = (
    "${{ github.event_name == 'pull_request' && "
    "github.event.pull_request.head.repo.full_name == github.repository && "
    "vars.CI_TEST_RUNNER || 'ubuntu-latest' }}"
)
#: Dev regression jobs retain push cadence until the nightly tier is enabled.
DEV_PUSH = "(github.event_name == 'push' && github.ref == 'refs/heads/dev' && vars.CI_TIERED_ENABLED != 'true') || (github.event_name == 'workflow_dispatch' && inputs.nightly)"
LANES = "needs.preflight.outputs.full == 'true' && (github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && (inputs.nightly || inputs.release || inputs.pr != '' || github.ref != 'refs/heads/dev')))"
#: TASK-43230: the UI lane also runs for a light dev PR whose preflight says `ui`.
UI_LANE = "(needs.preflight.outputs.full == 'true' || needs.preflight.outputs.ui == 'true') && (github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && (inputs.nightly || inputs.release || inputs.pr != '' || github.ref != 'refs/heads/dev')))"
PLUGIN_RECOVERY_UI_TARGETS = (
    "Tests/UI/test_plugins_browse.py::test_restored_plugins_recover_from_the_plugins_screen",
    "Tests/UI/test_plugins_browse.py::test_reset_after_restore_sets_plugins_aside_and_kept_data_reattaches",
)
# TASK-42553 / TASK-41061: Darwin-only native hook and MCP event suites.
NATIVE_HOOK_EVENT_TARGETS = (
    "Tests/Chat/test_native_plugin_hook_preparation.py",
    "Tests/Chat/test_native_v2_mcp_events.py",
)
# TASK-33621.236: the Console dispatch-recovery files, whole (a new test in
# one runs with no lane edit; the four nodes that ran in admission-sensitive 2
# moved here, and ``Tests/CI/test_derived_artifacts_workflow.py`` fails a node
# that runs twice).
DISPATCH_RECOVERY_TARGETS = (
    "Tests/Chat/test_console_dispatch_recovery.py",
    "Tests/Chat/test_console_dispatch_recovery_relaunch.py",
    "Tests/Chat/test_console_dispatch_recovery_fix_round1.py",
    # TASK-45318 (round 33).
    "Tests/Chat/test_console_dispatch_recovery_fix_round2.py",
    "Tests/Chat/test_console_dispatch_recovery_fix_round3.py",
    "Tests/Chat/test_console_dispatch_recovery_fix_round4.py",
)
FAST_LANE_TARGETS = (
    "Tests/CI",
    "Tests/test_smoke.py",
    "Tests/Canvas/test_gateway.py::test_navigation_completion_preserves_independently_current_selection",
    "Tests/MCP/test_approval_timeout_policy.py",
    "Tests/Chat/test_console_approval_scope_journeys.py",
    "Tests/Chat/test_console_relay_approval_integration.py",
    "Tests/Web_Server/test_served_relay_publisher.py",
    "Tests/Chat/test_approval_display_controls.py",
    "Tests/Chat/test_console_approval_feedback.py::test_host_final_arbitration_wins_after_controller_receipt",
    "Tests/Chat/test_console_approval_feedback.py::test_feedback_first_access_is_single_and_binds_only_existing_bridge",
    # TASK-33621.34 (2026-11-22): a refused tool marker's disclosure reads
    # "Sent to the model" (task-32279). Its pin was red on dev for two months
    # with no PR lane running it, after a merge took dev's side of the file.
    # The other three nodes bound the relabel: a tool that ran (any status
    # from success to failed, timed out or stopped) and a result plus diff
    # keep "Full output", and so does a cancelled or timed-out raw-CLI
    # command whose header also reads `blocked`. No bootstrap profile.
    # TASK-42650 (2026-11-28): the whole file now, not those four nodes. Six
    # canvas and Mermaid tests in it fail on CI too (a release-candidate core
    # shard showed one, 2026-11-22): the service's default canvas reader loads
    # config, the per-test profile redirect makes that load refuse
    # (`raw_source_selection_changed`), and the service reads the refusal as
    # Canvas off. They now pass an explicit reader. 137 tests in 5.4 s
    # serially (load 10; the four nodes were 13 tests in 0.8 s). Beside the
    # approval riders, not at the tail, so it does not contend with the tail
    # appends.
    "Tests/Chat/test_console_message_actions.py",
    "Tests/MCP/test_control_plane_bridge.py",
    "Tests/MCP/test_live_server_request_wiring.py",
    "Tests/MCP/test_mcp_import_shapes.py",
    "Tests/Agents/test_execution_capacity.py",
    "Tests/Agents/test_fleet_messages.py",
    "Tests/Agents/test_session_todo_store.py",
    "Tests/DB/test_agent_orchestration_dev_migration.py",
    "Tests/DB/test_agent_run_budget_accounting.py",
    "Tests/DB/test_automatic_work_budget.py",
    "Tests/DB/test_automatic_runtime_owner.py",
    "Tests/DB/test_automatic_wake_attempts.py",
    "Tests/Model_Artifacts/test_operation_leases.py",
    "Tests/Model_Artifacts/test_operation_leases_process.py",
    # The two MCP workbench files left for pr-fast-lane-mcp-workbench (TASK-38716,
    # owner decision 2026-11-28): they were 31% of this lane's test time.
    "Tests/Widgets/test_detach_safe_text_area.py",
    # TASK-45810 (PR #4062): the approval card's prune-safe decision Select.
    "Tests/Widgets/test_prune_safe_select.py",
    "Tests/Web_Server/test_served_tab_isolation.py",
    "Tests/STT/test_parakeet_diagnostics.py",
    "Tests/Library/test_stt_failure_diagnostics.py",
    "Tests/App/test_submit_library_ingest_job.py::TestSubmitLibraryIngestJob::test_retry_can_persist_transcript_with_or_without_prior_stt_attempt",
    "Tests/Architecture/test_console_controllers_define_their_self_attributes.py",
    # TASK-34000.1: a Screen that flushes on navigation must answer the quit
    # walk; quit prompts are awaited only through the choke point; the Notes
    # autosave max-wait arithmetic. Static AST scans (one cached tree walk
    # each) and pure unit tests: a few seconds for the lane in total.
    "Tests/Architecture/test_flush_screens_have_quit_hooks.py",
    "Tests/Architecture/test_quit_flow_prompt_choke_point.py",
    "Tests/Library/test_library_note_autosave_max_wait.py",
    # TASK-34000 wave 1a final review (I2): the fast pins for the export seam
    # (atomic write, no-clobber, symlink write-through, the Report and
    # Collections replace checks) and for every sync status publication
    # carrying its time. About 6 s together; nothing else gated them.
    "Tests/Library/test_library_file_export.py",
    "Tests/Architecture/test_notes_sync_snapshot_construction.py",
    # TASK-34000.24: the link-on-use seam (real registry over a temp
    # WorkspaceDB: written-once, already-linked, no-active, registry-raises,
    # unlink inverse, row-id resolution) and the shared refusal copy that
    # names the workspace, never its id; pure, a few seconds.
    "Tests/Workspaces/test_link_on_use.py",
    "Tests/Workspaces/test_workspace_eligibility.py",
    "Tests/Research/test_server_research_search_service.py::test_paper_search_detail_and_ingest_use_public_client_methods",
    "Tests/Research/test_server_research_search_service.py::test_no_interop_module_calls_private_client_request",
    # TASK-34000.27: the sentence a vetoed nav-bar click gets from Library
    # (the save's own field-naming reason, the Esc path's sentence for
    # the other kinds, the destination in its head); pure, a few seconds.
    "Tests/UI/Library_Modules/test_library_pending_work_veto_notice.py",
    # TASK-32451: every Manage sync folders row is titled with its folder's
    # name through the published snapshot (real runtime over a tmp DB and
    # vault; the honest fallbacks; no path on the snapshot, row or log).
    # About 7 s.
    "Tests/Notes/test_notes_sync_root_display_name.py",
    # TASK-34000.21: Library RAG Answer resolves the persisted
    # `[chat_defaults]` provider AND model (never borrowing one across
    # providers), names both on the line above Run, and the scheduled
    # fallback takes the same pair; pure, about a second.
    "Tests/Library/test_library_rag_answer_provider_resolution.py",
    # TASK-34000.10: leaving a note's Title or Keywords tidies exactly what
    # the save would refuse (edge whitespace, a case-insensitive duplicate)
    # and nothing more; pure, Hypothesis, about two seconds.
    "Tests/Library/test_library_note_field_tidy.py",
    # TASK-34000.19: media, note and conversation keywords ride in an export
    # bundle (manifest tags + the item's own record) and import re-links
    # them; real tmp SQLite through the real creator and importer, about
    # four seconds.
    "Tests/Chatbooks/test_chatbook_keywords_round_trip.py",
    # TASK-34000.12: the Library Notes list filter's matching rule as a
    # table (any order, a partial last word, quotes for a phrase, FTS
    # operators never honoured); pure, no Hypothesis, under a second.
    "Tests/Utils/test_notes_filter_match.py",
    # TASK-34000.11: a typed [[Title]] records a backlink only for exactly
    # one live title match; the [[ picker's candidates and pure helpers
    # (real tmp SQLite, no Hypothesis -- the properties sit in the
    # `_properties.py` sibling outside this lane); about three seconds.
    "Tests/Notes/test_note_links_typed_titles.py",
    # TASK-34000.11 final fix round (I-2): the Preview link policy as a pure
    # table over ``Notes/note_link_policy`` -- refused schemes, control and
    # bidi characters, the case-insensitive scheme, the scheme-less href
    # (no app import, no Hypothesis; well under a second).
    "Tests/Notes/test_note_link_policy.py",
    # TASK-34000.25: the ``[<title>](media://<uuid>)`` source line a note
    # takes from a Media item is pure and refuses anything but a uuid
    # (under a second).
    "Tests/Library/test_library_media_source_link.py",
    # TASK-34000.25 fix round 2: the compose-time gate lookup reads Textual's
    # ``_pending_children``; a Textual change fails here by name (one bare
    # ``run_test``, about a second).
    "Tests/Library/test_library_notes_canvas_pending_lookup.py",
    # TASK-34000.26: a bare Textual app proves the dead-focus heal (about two
    # seconds).
    "Tests/App/test_detached_focus_guard.py",
    # TASK-34000.48: every file-profile comparison and binding commit goes
    # through the newline rule (AST scan of the three sync modules, seconds).
    "Tests/Architecture/test_notes_sync_binding_profile_commits.py",
    # TASK-34000.31: both note exporters write YAML front matter a parser and
    # Add from files… read back for any title (pure renderer + real tmp
    # SQLite through the creator and importer; no app import, no Hypothesis;
    # one shared bundle for every title: 52 tests in 3.3 s at load 24-31,
    # measured 2026-10-24).
    "Tests/Chatbooks/test_note_frontmatter_round_trip.py",
    # TASK-34000.40 (N-33): Ctrl+S is bound once in Library, as the editor
    # Save, and every other ctrl+s binding is on TASK-34000.43's allowlist
    # (AST scan of tldw_chatbook/, no app import, about a second).
    "Tests/Architecture/test_ctrl_s_binding_contract.py",
    # TASK-34000.49: binding.note_version is never a precondition against
    # the live note (AST scan of the executor, under a second).
    "Tests/Architecture/test_notes_sync_version_proxy_sites.py",
    # TASK-34789: the pinned sync root's containment and claimed-inode rules.
    # The file ran in no pull-request lane, so its real-inode test, which only
    # reaches the recycled-number branch on a filesystem that recycles, had
    # never run on Linux before a merge. Plain filesystem unit tests, seconds.
    "Tests/Notes/test_sync_containment.py",
    "Tests/DB/test_subscriptions_db.py::test_base_exception_in_transaction_rolls_back_and_leaves_no_open_transaction[False]",
    "Tests/DB/test_subscriptions_db.py::test_base_exception_in_transaction_rolls_back_and_leaves_no_open_transaction[True]",
    # TASK-34100.5: the first-reply and handoff unit guards -- the direct
    # runtime's unavailable tools never reach the agent catalog, plain arrival
    # words, the missing-revision trace diagnostic, the provider's own reason
    # on a failed first reply, and the cold local first-token window. Pure
    # unit tests, a few seconds together. TASK-34100.3.2 / .5 AC#5 added the
    # first token's grace window and the 'no reply' readiness entry to
    # test_first_token_window.py: 59 tests in 19 s at load 55, 2026-12-10.
    "Tests/Agents/test_mcp_unavailable_builtin_tools.py",
    "Tests/Chat/test_console_arrival_vocabulary.py",
    "Tests/Chat/test_console_trace_missing_revision_diagnostic.py",
    "Tests/Chat/test_first_reply_failure_copy.py",
    "Tests/Chat/test_first_token_window.py",
    "Tests/Architecture/test_surface_swap_guard.py",
    "Tests/Library/test_ingest_analysis_load_settings.py",
    "Tests/Architecture/test_study_handler_service_keywords.py",
    # TASK-38740: the zero-width fold guard still matches Textual (gate-free, <1 s).
    "Tests/Architecture/test_zero_width_fold_guard.py",
    # TASK-25907.23 / 34800: bounded privacy, closed-native and Canvas parity.
    "Tests/Personal_Context/test_context_service.py::test_device_only_additions_cannot_change_context_selection_or_explanation",
    "Tests/Personal_Context/test_context_service.py::test_quarantine_hint_cannot_change_permitted_packing",
    "Tests/Personal_Context/test_context_service.py::test_explanation_uses_the_snapshot_pass_and_excludes_ineligible_records",
    "Tests/Personal_Context/test_context_service.py::test_explanation_expiry_invalidates_without_manifest_revision_change",
    "Tests/Personal_Context/test_context_service.py::test_explanation_rejects_record_version_reuse_of_snapshot_cache_key",
    "Tests/Personal_Context/test_context_service.py::test_explanation_rejects_replacement_profile_with_reused_revisions",
    "Tests/Agents/test_profile_tool_provider.py::test_device_only_reads_hide_content_and_preserve_manual_owner_access",
    "Tests/Personal_Context/test_native_profile_barrier.py::test_v2_manifest_blocks_readable_v1_before_content_authentication",
    "Tests/Personal_Context/test_native_profile_barrier.py::test_compiled_inventory_covers_every_protected_native_call_site",
    "Tests/Personal_Context/test_native_profile_barrier.py::test_reused_operation_rechecks_manifest_after_external_commit",
    "Tests/Personal_Context/test_native_profile_barrier_routes.py::test_real_v1_write_routes_then_current_v2_deny_without_side_effects[record]",
    "Tests/Personal_Context/test_native_profile_barrier_routes.py::test_real_v1_write_routes_then_current_v2_deny_without_side_effects[proposal]",
    "Tests/Personal_Context/test_native_profile_barrier_routes.py::test_exports_deny_before_destination_write",
    "packages/tldw_profile_core/tests/test_v2_aggregates.py::test_duplicate_aware_and_compiled_json_paths",
    "packages/tldw_profile_core/tests/test_v2_aggregates.py::test_every_serializer_revalidates_unsafe_root_state",
    "packages/tldw_profile_core/tests/test_v2_meaning.py::test_fixed_projection_and_json_round_trip",
    "packages/tldw_profile_core/tests/test_v2_meaning.py::test_fixed_digest_and_scope_cannot_transplant_meaning",
    "packages/tldw_profile_core/tests/test_evidence_binding.py::test_complete_identity_changes_when_one_bound_value_changes",
    "packages/tldw_profile_core/tests/test_evidence_binding.py::test_digest_and_instance_admission_revalidate_unsafe_copies",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_inspector_reserves_the_dispatched_request_budget[goal-canvas]",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_inspector_reserves_the_dispatched_request_budget[native-tight]",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_inspector_reserves_the_dispatched_request_budget[fenced-tight]",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_inspector_reserves_the_dispatched_request_budget[unreadable]",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_inspector_reserves_the_dispatched_request_budget[canvas-denied]",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_changes_during_project_preview_discard_snapshot",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_canvas_changes_discard_late_profile_preview",
    "Tests/Chat/test_console_canvas_profile_preview.py::test_preview_runtime_roster_retires_only_its_worker_connection",
    # TASK-38544: cover all general module rows and canonical screen limits.
    "Tests/Architecture/test_module_size_ratchet.py",
    "Tests/Architecture/test_screen_size_ratchet.py",
    # TASK-38699: every Library controller row. TASK-38544 ran only the three
    # changed controllers' nodes, and the Skills overrun they left out sat red
    # on dev. The whole file is pure and takes about a second.
    "Tests/Architecture/test_library_modules_size_ratchet.py",
    "Tests/Prompts_DB/test_prompt_export_mixins.py",
    "Tests/Architecture/test_library_prompts_wiring.py",
    "Tests/Scripts/test_check_textual_worker_contract.py::test_w002_literal_dependency_catchers_preserve_lookup_protection",
    "Tests/Scripts/test_check_textual_worker_contract.py::test_w002_literal_dependency_catchers_do_not_protect_other_clauses",
    "Tests/Architecture/test_persistent_diagnostic_inventory.py::test_literal_dependency_loggers_remain_in_the_diagnostic_inventory",
    # TASK-42147: the reviewed metadata-only rows, red on dev in no PR lane.
    # This file already rides here, so architecture-guards cannot list it.
    "Tests/Architecture/test_persistent_diagnostic_inventory.py::test_reviewed_diagnostic_changes_are_metadata_only",
    "Tests/Chat/test_console_value_layers_skipped_model_defaults.py",
    "Tests/Widgets/test_model_search_picker_list_keys.py",
    # Ruling C16 for the capture fix wave (2026-10-13): six tests it added to
    # files no lane runs (node ids; each under a second, 3 of 3 serial alone).
    # Capture round 2 finding 1: Make default checks the default it writes.
    # TASK-33641.5 gates that file whole in place of its two nodes: the Save
    # as model default and Ctrl+N writer, the ADR-095 D3 quick-mask cases
    # included (89 tests, ~22 s serial, 3 of 3).
    "Tests/Chat/test_console_settings_defaults.py",
    # Capture finding 11: Temperature's range is the provider's own.
    "Tests/Chat/test_sampling_params.py::test_temperature_range_is_the_providers_own",
    # Capture findings 9 and 20, round 1 finding 4: the model picker's lists.
    "Tests/Widgets/test_model_search_picker.py::test_a_saved_model_the_endpoint_serves_is_listed_as_served_now",
    "Tests/Widgets/test_model_search_picker.py::test_saved_only_list_says_catalog_refresh_is_off_when_it_is",
    "Tests/Widgets/test_model_search_picker.py::test_an_unreadable_catalog_setting_is_logged_by_type",
    # Review of #3057, finding 2: the unsaved-work check knows every Settings key.
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_retained_settings_check_knows_every_key_settings_save_state_writes",
    # Its siblings: the check sees a pipeline voice edit, and the key pin
    # reads or refuses every way save_state could write a key.
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_retained_speech_pipeline_voice_draft_is_compared",
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_save_state_key_pin_reads_or_refuses_every_way_a_key_is_written",
    # TASK-33008 (Phase 8 review): the phase's non-UI tests ran in no PR lane.
    # The return route's navigation and handoff stores (whole files, ~2 s
    # each), the status row's cost chip (whole file, ~40 s under load), and
    # the wizard state module's trust-chain nodes. Each 3 of 3 serial. The
    # wizard file's own nodes are bootstrap_profile (its module pytestmark),
    # so they run in ADMISSION_TARGETS (review round 2).
    "Tests/State/test_conversation_settings_navigation.py",
    "Tests/State/test_pending_handoff_store.py",
    "Tests/Chat/test_console_status_chips_cost.py",
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_a_cleared_key_is_a_keyless_check_that_lifts_the_key_mark",
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_the_provider_notice_and_line_both_offer_to_continue",
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_a_subscription_table_spelled_otherwise_reads_as_readiness_reads_it",
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_provider_tells_a_listing_that_cannot_list_as_model_does",
    # Review round 5: a 403 or a 404 to Test reads as the listing reads it.
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_a_test_that_could_not_list_reads_as_the_listing_reads_it",
    # Owner decision D2 (2026-10-17): Model's keyless-403 hint, 3 of 3 serial.
    "Tests/Wizards/test_first_run_setup_state.py::TestProviderTrustChain::test_the_model_step_hints_at_a_key_only_after_a_keyless_403",
    # TASK-33001.8 (Phase 9): chat_defaults.model belongs only to its own
    # provider -- the resolver (whole file, pure, under a second) and the real
    # Ctrl+T session-default path fed by both surviving mirror producers.
    "Tests/Provider/test_provider_model_resolution.py",
    "Tests/Chat/test_console_session_settings.py::test_ctrl_t_on_a_control_provider_without_a_model_never_borrows_another",
    # TASK-33001.8 AC#4: the new-chat pair for the ordinary cases (no control
    # selection; a control provider with its model) is unchanged (pure, under
    # a second).
    "Tests/Chat/test_console_session_settings.py::test_new_chats_resolve_the_chat_defaults_pair",
    # TASK-33005.11: the one readiness vocabulary, a key check verifying only
    # the models it listed included (whole file, pure, about a second).
    "Tests/Chat/test_readiness_words.py",
    # TASK-33005.7: the empty transcript's ready line leads with the readiness
    # word. TASK-42139 (2026-11-21) gates the whole file (pure, under a
    # second): its step-one label nodes had been red since #2365 in no lane.
    "Tests/Chat/test_console_onboarding_state.py",
    # Phase 9 Task 12: TASK-33005.10's begin-order lock, endpoint-parsing memo
    # and one model facet, and TASK-33005.9's wizard store keyed by the sent
    # key (two new pure files, about a second each, 3 of 3 serial).
    "Tests/Chat/test_provider_evidence_hardening.py",
    "Tests/Chat/test_first_run_connection_evidence.py",
    # Phase 9 Task 14 (2026-10-17): model-config tests no PR lane ran, each 3
    # of 3 serial in the lane's install set. TASK-33001.11: the production-app
    # provider-selection tests, each in its own private-profile child (three
    # app mounts, ~30 s).
    "Tests/ProductionApp/test_provider_selection_ownership.py",
    # Phase 9 Task 17 (TASK-33001.14, TASK-33641.11, TASK-33641.10): a summary
    # sends the key readiness resolves; the legacy [API] bridge honours a
    # recorded credential_source; analyze() hands each provider every argument
    # by name. Real loader on scratch configs, ~20 s together, 3 of 3 serial.
    "Tests/LLM_Calls/test_summarization_credential_source.py",
    "Tests/Chat/test_legacy_api_key_credential_source.py",
    "Tests/LLM_Calls/test_dispatch_local_argument_routing.py",
    # TASK-42132: the inference-cloud presets' allowances pinned to the
    # registry's doc-sourced contract; no lane ran the file, so four stale
    # nodes went unnoticed. Registry reads only, ~1 s serial.
    "Tests/LLM_Calls/test_inference_cloud_presets.py",
    # Current-dev startup/shutdown riders remain exact members after backlog integration.
    "Tests/Chat/test_console_shutdown_after_done_finalization.py",
    "Tests/Utils/test_startup_errors.py",
    "Tests/test_cli_startup_private_path.py",
    # Phase 9's whole-PR review, round 1 (2026-10-18): sandboxed model-config
    # tests that are the only evidence for ticked criteria and ran in no PR
    # lane, each 3 of 3 serial in this job's install set (about 50 s together).
    # TASK-33666: Stop ends a silent stream through the stall watchdog's stop
    # poll (node ids: the file's older test_non_finite_config_falls_back_to_default
    # reads guarded config and refuses with RecoveryRequired in this step).
    "Tests/Chat/test_stream_stall_watchdog.py::test_stop_ends_a_silent_stream_without_reporting_a_stall",
    "Tests/Chat/test_stream_stall_watchdog.py::test_stop_predicate_never_drops_or_reorders_items",
    "Tests/Chat/test_stream_stall_watchdog.py::test_stall_still_trips_between_stop_polls",
    "Tests/Chat/test_stream_stall_watchdog.py::test_cancel_with_a_stop_predicate_still_propagates_and_closes",
    "Tests/Chat/test_stream_stall_watchdog.py::test_stop_landing_as_the_window_expires_is_a_stop_and_raises_nothing_in_the_loop",
    "Tests/Chat/test_stream_stall_watchdog.py::test_stop_ends_a_stream_that_went_silent_after_content",
    "Tests/Chat/test_stream_stall_watchdog.py::test_the_stop_poll_leaves_nothing_for_the_cyclic_collector",
    # TASK-33641.6: a guarded config read on the UI loop sees only its own
    # task's raw scope (whole file, pure asyncio).
    "Tests/Backup_Recovery/test_raw_operation_task_discovery.py",
    "Tests/Backup_Recovery/test_admission_initialization_wait.py",
    # TASK-33003.16: the theme loader drops 'auto NN%' on a background name and
    # a value of the wrong kind, and the loaded theme applies (whole file).
    "Tests/Utils/test_user_theme_loader.py",
    # TASK-33001.15: the loader names the tables it filled from legacy [API],
    # and a kept stored key is written only into such a table.
    "Tests/Chat/test_provider_readiness.py::test_loader_names_the_tables_it_filled_from_the_legacy_api_section",
    "Tests/Chat/test_provider_setup_persistence.py::test_keep_stored_writes_only_a_key_the_loader_copied_from_legacy_api",
    # TASK-33666 (Phase 9 fix): a fleet wake and the shared drain keep the
    # automatic slot until the conversation's physical work exits.
    "Tests/Chat/test_console_fleet_wake.py::test_claim_drain_waits_for_the_conversations_physical_work",
    "Tests/Chat/test_console_fleet_wake.py::test_wake_keeps_its_claim_until_the_conversations_worker_exits",
    # Its review: a draining wake leaves delivery, so a close still unfences.
    "Tests/Chat/test_console_fleet_wake.py::test_a_draining_wake_lets_its_conversations_close_fence_release",
    # Its review in turn: the draining wake's claim keeps a second wake turn out
    # of its session.
    "Tests/Chat/test_console_fleet_wake.py::test_a_draining_wakes_claim_keeps_a_second_wake_turn_out_of_its_session",
    # TASK-33620.15.1.3: the Environment panel's root is the session's
    # consent-admitted roots, read without building a turn snapshot (pure).
    "Tests/Chat/test_console_session_workspace_roots.py",
    # TASK-33620.15.15: TASK-33620.15.5's two non-UI run-start pins ran in no
    # PR lane. A warm prompt-history append resolves its path from a memo, not
    # a config operation, and the MCP server module's manifest source is
    # parsed once while unchanged (sandboxed, about 3 s together, lane
    # install set). Their three UI siblings are in the UI census.
    "Tests/Backup_Recovery/test_prompt_history_path_memo.py",
    "Tests/MCP/test_server_manifest_parse_reuse.py",
    # TASK-34100.5.3 (plain chat's light tool surface): the Full agent tools
    # gate in the gate enumerator and its off-count, and the Summary's Tools
    # row naming what is on. Not bootstrap_profile; ~10 s, 3 of 3 serial.
    "Tests/Agents/test_builtin_tool_gate.py::test_all_tool_gates_enumerates_every_gate_with_sections_and_groups",
    "Tests/Agents/test_builtin_tool_gate.py::test_tool_gate_breadcrumb_names_the_off_count",
    "Tests/Agents/test_builtin_tool_gate.py::test_count_off_tool_gates_constructs_no_tools",
    "Tests/Wizards/test_first_run_setup_state.py::TestSummaryThreeState::test_tools_row_off_detail_names_where_to_enable",
    # TASK-34564 / ADR-357: real protected RAG paths without optional runtime.
    "Tests/RAG/test_state_paths.py",
    # TASK-34569 AC9: Speech preimport avoids optional meter runtime.
    "Tests/Audio/test_dictation_meter_import_contract.py",
    "Tests/RAG/test_metadata_import_boundary.py",
    "Tests/MCP/test_control_plane_permissions.py::test_remember_exact_inputs_renews_same_args_for_changed_definition",
    "Tests/MCP/test_control_plane_permissions.py::test_remember_exact_inputs_valid_rule_is_truthful_noop",
    "Tests/MCP/test_control_plane_permissions.py::test_remember_exact_inputs_requires_requested_profile_exact_confirmation",
    "Tests/MCP/test_control_plane_permissions.py::test_remember_exact_inputs_writer_failure_preserves_error_and_stale_rule",
    "Tests/MCP/test_unified_control_plane_service.py::test_remember_exact_inputs_persistence_failure_keeps_current_call",
    "Tests/Canvas/test_canvas_kill_switch.py",
    # TASK-41650 (2026-11-19): the stored-call usage normalizer and the trace
    # projection's child-call rows (92 pure tests, 8 s serially).
    "Tests/Chat/test_provider_usage.py",
    "Tests/Chat/test_trajectory_projection.py",
    # TASK-42137 (2026-11-21): the revert and commit engines' run-active
    # refusal copy, on no lane before (real git; 11 tests in 31.3 s and 20 in
    # 9.6 s serially with this step's flags at load 46-49).
    "Tests/Workspaces/test_change_revert.py",
    "Tests/Workspaces/test_git_workspace_commit.py",
    # TASK-42281 (owner, 2026-11-22): TASK-42172's regression. A fresh profile
    # with no config folder starts instead of opening on "Recovery required"
    # (Linux reports the folder as missing_parent). Not bootstrap_profile;
    # three cases, under 1 s.
    "Tests/Backup_Recovery/test_startup_unlock.py::test_fresh_profile_without_a_config_folder_starts_normally",
)

# PR2921: source-bound additions leave the original fast/admission argv intact.
DREAMS_BOUNDARY_TARGETS = (
    # TASK-38759: the history participant lifetimes file, red on dev in no PR
    # lane. First, because its pauses drain every live lease in the process
    # and five Guardian nodes here left storage leases open (closed by
    # TASK-38986, whose --storage-lease-guard now fails any new leak). Sandboxed.
    "Tests/Backup_Recovery/test_async_file_participant_lifetimes.py",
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
    # TASK-36532: the local-server probe and discovery suite ran in no PR lane.
    # Pure httpx.MockTransport tests, sandboxed; ~13 s serial. Here, not in
    # pr-fast-lane: that job ran median 31.4 / max 34.7 min of its 35 over 37
    # PR runs (2026-11-03), this one median 6.2 / max 7.2 of its 20.
    "Tests/Chat/test_local_server_discovery.py",
    # TASK-38717: its two sibling suites from TASK-34100.6, sandboxed too;
    # ~9 s and ~44 s serial (3 of 3 each, load 43-59 on 18 CPUs). TASK-38965:
    # the TLS file's 30 s handler sleep is gone, 10.2-10.6 s (load 23-25).
    "Tests/Chat/test_local_server_discovery_engines.py",
    "Tests/Chat/test_provider_tls_failures.py",
    # TASK-38747: every modal that guards its own close has a Ctrl+Q decision
    # (pure AST scan of the modal family, a few seconds serial). It was red on
    # dev in no PR lane. TASK-38722: the launch-time Console rail-preference
    # prune (TASK-36518's key filter and dispatch; pure, a few seconds). Here,
    # not in pr-fast-lane, which is at its 35-min cap (as TASK-36532).
    "Tests/Architecture/test_guarded_modal_quit_census.py",
    "Tests/Chat/test_console_rail_state_prune.py",
    # TASK-38758: the guarded raw-evidence reuse oracle was red on dev in no
    # PR lane. Sandboxed, ~30 s serial; this job had the headroom (median 6.2
    # / max 7.2 min of its 20 over 25 PR runs to 2026-11-05).
    "Tests/Backup_Recovery/test_guarded_raw_evidence_reuse.py",
    # TASK-38759: the vLLM repair-path file, red locally in no PR lane.
    "Tests/LLM_Management/test_vllm_profiles.py",
    # TASK-38966: the QwenCloud provider contract file, red on dev in no PR
    # lane. Pure, 7 tests; 2.7 s at -n 4 on dev, 1.8-2.1 s serial (load 36-38).
    "Tests/Chat/test_qwencloud_provider_contract.py",
    # TASK-34100.5.3.2 (review round 1, F1-0): here, not in pr-fast-lane, for
    # the same reason as TASK-36532 above, and before the bootstrap-profile
    # suites below (TASK-32873). Every production
    # ConsoleAgentBridge( passes a light-surface reader (carried #3295 review
    # fix; pure AST); the one-time Full agent tools upgrade's decision over
    # real tmp WorkspaceDB/AgentRunsDB files and a real config.toml; and the
    # app's boot worker running it on three seeded private profiles. All
    # sandboxed. Re-timed 2026-11-23 with this step's flags, serial at load
    # 40-44 on 18 CPUs: 7 tests in 3.9 s, 86 in 132.2 s and 3 in 59.5 s.
    "Tests/Architecture/test_console_agent_bridge_light_surface_wiring.py",
    "Tests/Agents/test_full_agent_tools_upgrade.py",
    "Tests/App/test_full_agent_tools_upgrade_boot.py",
    # TASK-34100.13 (port, round 24): the setup wizard's Full-track step
    # files. The two sandboxed ones close the sandboxed block; the five with
    # bootstrap_profile tests open the bootstrap block (TASK-32873). Timed
    # 2026-11-24 with this step's flags, serial at load 10-14 on 18 CPUs:
    # 4.7, 4.6, 4.2, 13.6, 4.8, 47.7 and 33.2 s.
    "Tests/Wizards/test_first_run_tools_posture.py",
    "Tests/Wizards/test_first_run_appearance_comfort.py",
    "Tests/Utils/test_startup_splash_policy.py",
    "Tests/Wizards/test_first_run_full_track_shape.py",
    "Tests/Wizards/test_first_run_search_step.py",
    "Tests/Wizards/test_first_run_speech_engine_choice.py",
    "Tests/Wizards/test_first_run_welcome_copy.py",
    # TASK-38985: the Library modal dismissal contracts and launch inventory,
    # red on dev in no PR lane. ~2 min serial (140.2, 114.6 and 101.6 s with
    # this step's command, load 20-34 on 18 CPUs), whole file: the UI census
    # keeps an entry near 30 s. This job ran
    # 6.2-7.1 min of its 20 in three PR runs to 2026-11-05.
    "Tests/UI/test_library_modal_dismissal.py",
    # TASK-39052: the Library route-cycle closeout, red on dev in no PR lane
    # (owner decision 2026-11-06: this step). One mounted node, about 30-40 s
    # serial; the UI census keeps an entry near 30 s.
    "Tests/UI/test_library_adaptive_reader_closeout.py::test_closeout_single_app_route_cycle",
    # TASK-39049: the mobile service suite (TASK-38972's mobile shutdown),
    # green once TASK-38992 fixed its gateway stand-in. Bootstrap profile
    # (module pytestmark) and guard-clean; 76 s serial at load 17-30, the
    # step's largest addition, so move or split it first if margin is needed.
    # TASK-34100.5.3.2.2 review r2 (2026-11-28) moved the mobile provider and
    # workspace pins into it (30 tests, ~73 s serial): 81 passed in 201 s
    # with this step's flags at load 32-37, the job then ~18 of its 35 min.
    # Its code review (2026-11-28) added 22 more: 103 passed in 103 s with
    # this step's flags at load 5-8 (not comparable with the load-32 figure).
    # Its relay tests wait 5 s for events and time out above load ~50, on
    # base too. After every sandboxed target, per TASK-32873's note: the
    # Library modal inventory, this and sync-log are bootstrap-profile. The
    # TASK-39052 route-cycle node between them is a private-profile test that
    # runs in its own child process, so the in-process enrollment cannot reach it.
    "Tests/Web_Server/test_mobile_service.py",
    # TASK-39049: the quit-time store retirement (TASK-38955, TASK-39047,
    # TASK-39048) and the retention pass's worker handles, in no PR lane.
    # Bootstrap profile (Tests/DB, keep_bootstrap_profile), guard-clean,
    # ~10-20 s serial. Last, after every sandboxed target: TASK-32873's note
    # (derived-artifacts.yml) keeps bootstrap-profile suites out of sandboxed
    # invocations, because their enrollment can break the sandboxed suites
    # that follow. The sandboxed Console sync maintenance file below follows
    # it safely: each of its tests runs its body in a subprocess with its own
    # HOME and config (test_home_citation_retirement._run), which the
    # in-process enrollment cannot reach. It pauses no storage, so need not lead.
    "Tests/DB/test_sync_log_retention.py",
    # TASK-39043 (owner decision 2026-11-06: only its two small files here,
    # its two ~86 s files in recovered-suites): TASK-38973's repaired Console
    # sync maintenance suite (sandboxed, ~17 s serial) and TASK-38971's
    # automatic wake recovery suite (bootstrap_profile, ~13 s serial).
    "Tests/Backup_Recovery/test_console_sync_maintenance.py",
    "Tests/Chat/test_automatic_wake_recovery.py",
)
#: TASK-34929: the Dreams tracking tests, gated whole in their own job.
DREAMS_TRACKING_TARGET = "Tests/Dreams/test_track_service.py"
#: Round 21 ports: riders on no PR lane before (the Workspaces files
#: TASK-42382, Tool_Packs TASK-42191). Tool_Packs after every sandboxed
#: rider: its bootstrap_profile nodes enroll the process, and every later
#: sandboxed test then fails any in-process
#: config read with RecoveryRequired: raw_source_selection_changed -- in this
#: serial lane only, since -n 4 locally runs them on other workers
#: (TASK-32873). So no Tool_Packs file may read config in-process, and nothing
#: sandboxed may follow the directory. A config read cannot be found
#: statically, so TOOL_PACKS_BOOTSTRAP_NODES pins the enrolling nodes instead:
#: a new one widens the window and must be looked at.
DREAMS_TRACKING_RIDERS = (
    # TASK-34100.16.1 (round-24 port): Backup_Recovery files it extends that
    # ran on no lane (its registered-root file runs in console-p0-gate's
    # sandboxed profile). Sandboxed and reading config in-process, so before
    # Tool_Packs; and before the Workspaces riders, because the create-handler
    # and reconcile files each leave a storage lease a backup's local pause
    # cannot drain, which fails the finite-retirement file's drain checks when
    # it runs after them in this serial process.
    "Tests/Backup_Recovery/test_group_issues.py",
    "Tests/Backup_Recovery/test_tokenizer_write_admission.py",
    "Tests/Backup_Recovery/test_finite_db_retirement.py",
    # TASK-42516 (round 25): the native-76 compatibility file, whole (its one
    # node left console-p0-gate). Sandboxed, before the Workspaces riders.
    "Tests/Backup_Recovery/test_chachanotes_native76_compatibility.py",
    "Tests/Workspaces/test_console_workspace_create_handler.py",
    "Tests/Workspaces/test_console_workspace_reconcile.py",
    "Tests/Workspaces/test_workspace_create_modal.py",
    # TASK-42412: sandboxed, so before Tool_Packs.
    "Tests/Notes/test_agent_lessons_seed.py",
    # TASK-34000.84: sandboxed, so before Tool_Packs.
    "Tests/Notes/test_chachanotes_read_then_write_contention.py",
    # TASK-34100.2 (PR #3517's round-24 port): its sandboxed and
    # private-profile first-chat files, on no lane before; before Tool_Packs.
    "Tests/Chat/test_console_send_gate.py",
    "Tests/Chat/test_env_key_first_launch.py",
    "Tests/Chat/test_first_chat_capacity.py",
    "Tests/Chat/test_first_chat_readiness.py",
    "Tests/Chat/test_template_sample_upgrade.py",
    "Tests/LLM_Provider_Catalog/test_key_checks_and_native_listing.py",
    "Tests/LLM_Provider_Catalog/test_shipped_google_catalog.py",
    "Tests/LLM_Provider_Catalog/test_shipped_openai_anthropic_catalog.py",
    "Tests/LLM_Provider_Catalog/test_smoke_shipped_model_ids.py",
    "Tests/Library/test_analysis_follows_chat.py",
    "Tests/Packaging/test_first_chat_boot_closure.py",
    "Tests/Wizards/test_env_key_launch_notice_sequencing.py",
    "Tests/Wizards/test_first_run_discovery_base_url.py",
    # TASK-42514 (round 25): every test is @private_profile_test, so
    # sandboxed; before Tool_Packs.
    "Tests/Agents/test_durable_fleet_messages.py",
    # TASK-42513 (round 26): two Console trace files red on dev unseen. They
    # read no config in-process (RecoveryRequired recorder), so before
    # Tool_Packs; the GC file's one console-p0-gate node folded in here.
    "Tests/Chat/test_console_trace_graph_gc.py",
    "Tests/Chat/test_console_trace_project_turn_service.py",
    # TASK-42534 review (round 26): the file's project-fallback witness
    # function runs through the whole-file entry above, not on its own line.
    # TASK-42517 review: the locator inventory node (sandboxed, no config
    # read); its file's P0 node runs in console-p0-gate.
    "Tests/Chat/test_console_voice_pair_persistence.py::test_voice_promotion_locator_inventory_covers_owned_message_revision_tables",
    "Tests/Tool_Packs",
    # Round 24: bootstrap_profile (its gateway reads [model_catalog]), so after
    # Tool_Packs.
    "Tests/Chat/test_console_trace_retry_recovery_proof.py",
    # TASK-42515 (round 25): bootstrap_profile (Tests/conftest.py keeps the
    # whole file on it), so after Tool_Packs.
    "Tests/Chat/test_console_provider_failure_copy.py",
    # TASK-42513 (round 26): bootstrap_profile (their sends read [hooks]
    # in-process), so after Tool_Packs.
    "Tests/Chat/test_console_trace_sidecar_replay.py",
    "Tests/Chat/test_console_trace_sidecar_redaction.py",
    "Tests/Chat/test_console_trace_proprietary_settlement.py",
    # TASK-42516 (round 25): Tests/conftest.py keeps Tests/DB on the bootstrap
    # profile, so after Tool_Packs.
    "Tests/DB/test_chachanotes_v77_agent_chat_starts_migration.py",
    "Tests/DB/test_chachanotes_v75_hook_continuation_receipts_migration.py",
    # TASK-42516's sweep: same drift, same profile, after Tool_Packs.
    "Tests/DB/test_chachanotes_v78_fleet_progress_migration.py",
    "Tests/DB/test_chachanotes_v79_sargable_migration.py",
    "Tests/DB/test_chachanotes_v54_before_first_cursor.py",
    # TASK-42517 (round 26): bootstrap profile by directory, after Tool_Packs.
    "Tests/DB/test_chachanotes_v47_messages_fts_backfill.py",
    "Tests/DB/test_chachanotes_v56_console_trace_query_plans.py",
    "Tests/DB/test_chachanotes_v72_voice_trace_provenance_migration.py",
    # TASK-42468: bootstrap_profile, so after Tool_Packs (nothing sandboxed
    # may follow it).
    "Tests/Backup_Recovery/test_character_presentation_cadence.py",
    # TASK-33621.245 / TASK-45304 (round 33): four bootstrap_profile files that
    # ran on no PR lane (the Console trace skip file, the hook handoff and
    # change-review ownership files, and the worktree activity file with one
    # marked node), so after Tool_Packs.
    "Tests/Chat/test_console_trace_compacted_and_deleted_skips.py",
    "Tests/Chat/test_native_legacy_hook_handoff.py",
    "Tests/Workspaces/test_native_change_review_ownership.py",
    "Tests/Workspaces/test_worktree_activity.py",
)
#: TASK-42191's C7 nodes, the only bootstrap_profile tests in Tests/Tool_Packs.
TOOL_PACKS_BOOTSTRAP_NODES = (
    "Tests/Tool_Packs/test_catalog_snapshot.py::test_concrete_v1_provider_inventory_is_complete_unbound_and_path_private",
    "Tests/Tool_Packs/test_export.py::test_v1_zero_tool_namespace_receives_a_portable_fallback",
)
#: TASK-38989: Architecture guards red on dev in no PR lane, in their own job.
#: The profile inventory runs by node, without its CLI test: preflight runs the
#: same CLI (without `--print-occurrences`, so that one check is unlaned).
ARCHITECTURE_GUARD_TARGETS = (
    "Tests/Architecture/test_actor_pack_boundary.py",
    "Tests/Architecture/test_app_extracted_patch_targets.py",
    "Tests/Architecture/test_bare_chat_screen_shells_wire_their_controllers.py",
    "Tests/Architecture/test_console_fleet_ownership.py",
    "Tests/Architecture/test_framework_armed_clock_inventory.py",
    "Tests/Architecture/test_library_cluster_membership_census.py",
    "Tests/Architecture/test_library_export_wiring.py",
    "Tests/Architecture/test_persona_buddy_boundary.py",
    "Tests/Architecture/test_persona_visual_runtime_boundary.py",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_inventory_scanner_class_names_follow_public_style_contract",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_scanner_reports_embedded_and_multiline_physical_lines",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_scanner_detects_direct_indirect_and_join_function_roots",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_scanner_detects_join_components_that_contain_a_complete_root",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_scanner_distinguishes_matching_join_shapes_by_owner_context",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_scanner_ignores_comments_and_actual_docstrings",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_reconcile_rejects_duplicates_new_counts_and_stale_rules",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_reconcile_describes_duplicate_and_empty_exception_rules",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_reconcile_rejects_a_scanner_detected_duplicate_literal",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_production_profile_owned_path_inventory_is_exact",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_exception_rules_are_sorted_by_inventory_identity",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_shared_asset_exceptions_are_explicit",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_base_data_dir_census_detects_qualified_and_aliased_consumers",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_compatibility_and_runtime_policy_constants_have_no_new_runtime_owners",
    "Tests/Architecture/test_profile_owned_path_inventory.py::test_python_outside_the_package_and_tests_parses",
    "Tests/Architecture/test_progress_widget_clock_guard.py",
    "Tests/Architecture/test_recovery_entrypoints.py",
    "Tests/Architecture/test_task2062_3_legacy_downloader_retirement.py",
    "Tests/Architecture/test_worker_exclusive_group_inventory.py",
    # TASK-38989 review r10a-rev4: the forwarder's exception_type pins.
    "Tests/Persona_Buddy/test_controller_failure_logging.py",
    # TASK-39053: the backup owner inventory, red since it landed, now matches.
    "Tests/Architecture/test_backup_owner_inventory.py",
    # TASK-39116 review r13b-rev2: the detached layout's persona.actor_packs
    # validation (both cases, ~25 s serial); the rest of that file is unlaned.
    "Tests/Backup_Recovery/test_detached_layout.py::test_actor_pack_persona_images_are_validated_in_a_detached_source",
    # TASK-40310 review r14bk-rev1: the restore journal's record-count and
    # warm-cache refusal pins (~1 s); the rest of their file runs on dev pushes.
    "Tests/Backup_Recovery/test_publication_crashes.py::test_append_and_flush_handle_each_record_once",
    "Tests/Backup_Recovery/test_publication_crashes.py::test_cached_journal_history_still_refuses_changed_records",
    # TASK-39060: whole, now that its persona/workspace boundary is green.
    "Tests/test_persistent_diagnostic_boundary.py",
    # TASK-39061: the shared log sanitizer.
    "Tests/Utils/test_log_sanitizer.py",
    # TASK-39054: the undefined-private-helper guard, now one node.
    "Tests/Architecture/test_no_undefined_module_globals.py",
    # TASK-39055: the ChatScreen files; their frozen-revision and origin/dev
    # nodes were retired (owner decision, 2026-11-06), so none needs git history.
    "Tests/Architecture/test_console_realtime_controller_boundary.py",
    "Tests/Architecture/test_console_review_selection_controller_boundary.py",
    "Tests/Architecture/test_console_wave6_inventory.py",
    # TASK-40132 review r13g-rev3: replace restore keeps a directory the target
    # and archive both exclude whole and refuses one the archive lacks (the
    # plugins owner's never-listed fetch members). Hypothesis-free module.
    "Tests/Backup_Recovery/test_restore_plan_excluded_directories.py",
    # TASK-42009: the SQLite validation file (sandboxed, ~55 s serially), on
    # no lane before, so its RAG nodes went red on dev unseen.
    "Tests/Backup_Recovery/test_sqlite_validation.py",
    # Round 26 (TASK-42517 review): sandboxed files that back schema v88,
    # on no lane before.
    "Tests/Backup_Recovery/test_locator_indexes_sandbox.py",
    "Tests/Backup_Recovery/test_child_segments_sandbox.py",
    "Tests/Backup_Recovery/test_lineage_trigger_sandbox.py",
    "Tests/Backup_Recovery/test_prompt_mixin_restore.py",
    # TASK-42025: the loguru/stdlib logging-style scans and the network guard
    # (DNS refusal included), on no PR lane before (~6 s and ~1 s serially).
    "Tests/test_stdlib_logging_format_style.py",
    "Tests/test_network_guard.py",
    # TASK-42480: the keyring-isolation guard (null backend pinned by the
    # conftest), on no PR lane before; sandboxed, app case in a private profile.
    "Tests/test_keyring_isolation.py",
    # TASK-42479: the profilers' child-environment keyring pins, by node.
    "Tests/Performance/test_console_three_turn_profile.py::test_build_child_environment_is_strictly_allowlisted",
    "Tests/Performance/test_console_three_turn_profile.py::test_assert_child_environment_requires_sample_owned_paths",
    "Tests/Performance/test_console_three_turn_profile.py::test_parent_spawns_each_child_with_the_null_keyring_backend",
    "Tests/Performance/test_workspace_tool_executor_profile.py::test_windows_isolated_environment_uses_only_temporary_home",
    # TASK-42147: the timer-path `.update(` census, red on dev in no PR lane
    # (pure AST, sandboxed, so before the ChaChaNotesDB and Tests/DB files below).
    "Tests/Architecture/test_timer_path_static_update_inventory.py",
    "Tests/Architecture/test_console_store_sync_producer_unwired.py",  # TASK-33628.4 AC#3, pure AST
    "Tests/Architecture/test_migration_step_versions.py",
    # TASK-42654: the real-profile guard file, before the bootstrap block (its
    # one bootstrap_profile node is its second-last test); needs pytest-xdist.
    "Tests/test_real_profile_guard.py",
    # TASK-42653: the termination-handler file (fork children), same place.
    "Tests/App/test_app_shutdown.py",
    # TASK-41653 / TASK-41655 (2026-11-19): the ChaChaNotes historical bootstrap
    # sweep (versions 4..86) and the trigger census, on no lane before (102
    # tests, 99 s serially). Tests/conftest.py keeps the bootstrap profile for
    # the ChaChaNotesDB directory by name, so they follow the sandboxed block.
    "Tests/ChaChaNotesDB/test_historical_bootstrap.py",
    "Tests/ChaChaNotesDB/test_trigger_census.py",
    # Round 26 (TASK-42517 review): the index census and the portrait
    # migrations, ChaChaNotesDB bootstrap profile by directory, red unseen.
    "Tests/ChaChaNotesDB/test_index_census.py",
    "Tests/ChaChaNotesDB/test_portrait_performance_migration.py",
    "Tests/ChaChaNotesDB/test_portrait_regions_migration.py",
    # TASK-42026: the Media DB diagnostics privacy file (Tests/DB keeps the
    # bootstrap profile, so after the sandboxed block; ~1 s serially).
    "Tests/DB/test_client_media_debug_logging.py",
    "Tests/DB/test_console_trace_replacement_lineage_refusals.py",
    "Tests/DB/test_chachanotes_v91_replacement_lineage_trigger.py",
    # TASK-39153: last, after every sandboxed suite (one bootstrap_profile node).
    "Tests/Architecture/test_persistent_terminal_privacy_boundary.py",
)

# The 2026-10-25 architecture-review program's tests, in their own job
# (appended to pr-fast-lane they took it past its 35-min cap, PR #3399).
ARCH_REVIEW_TARGETS = (
    "Tests/DB/test_store_error_bases.py",
    "Tests/Chat/test_approval_constants.py",
    "Tests/Chat/test_console_environment_state.py",
    "Tests/Utils/test_character_display_text_shim.py",
    "Tests/Architecture/test_participants_public_names.py",
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_exact_type_names_point_at_their_defining_modules",
    "Tests/Chat/test_scope_picker_listers.py::test_scope_picker_contract_has_no_widgets_or_textual_import",
    "Tests/Architecture/test_chat_code_identity_ratchet.py",
    "Tests/Architecture/test_code_identity_ratchet.py",
    "Tests/test_config_hot_reload.py",
    "Tests/Local_Ingestion/test_ingest_import_weight.py",
    "Tests/Tools/test_note_tool_user_id.py::test_note_tools_use_the_real_service_on_the_supplied_database",
    "Tests/Tools/test_note_tool_user_id.py::test_note_tools_succeed_in_a_process_where_nothing_created_the_db",
    "Tests/Utils/test_optional_deps.py::test_apply_config_eager_flags_propagates_recovery_required",
    "Tests/Architecture/test_agents_chat_boundary.py",
    # TASK-37173 moved these four AST censuses after PR #3494 hit the fast-lane cap.
    "Tests/Architecture/test_app_string_lookup_census.py",
    "Tests/Architecture/test_layer_direction.py",
    # TASK-38702 added these whole-file Console guards to required PR CI.
    "Tests/Chat/test_console_fork_transition_census.py",
    "Tests/Chat/test_console_semantic_mutation_inventory.py",
    # Keep these guards required without spending the serial fast lane's margin.
    "Tests/Architecture/test_agent_runtime_import_footprint.py",
    "Tests/test_config_load_settings_table_guard.py",
    "Tests/Performance/test_boot_css_byte_budget.py",
    "Tests/Performance/test_textual_css_fastpath.py::test_ancestor_scoped_bare_type_rule_count_is_a_ratchet",
    # Phase 3 of the program, sandboxed: before the TASK-39114 files.
    # TASK-36953.1
    "Tests/Architecture/test_server_service_client_protocols.py",
    # TASK-36947.6
    "Tests/Utils/test_doctor.py::test_run_doctor_uses_the_supplied_integrity_check",
    "Tests/Utils/test_doctor.py::test_integrity_check_over_no_database_reports_it_unavailable",
    "Tests/Utils/test_doctor.py::test_doctor_command_checks_the_services_bundle_database",
    "Tests/MCP/test_local_runtime_delegate.py",
    "Tests/Tools/test_document_expansion_tool.py::test_without_host_storage_every_source_reports_its_database_unavailable",
    "Tests/Tools/test_note_tool_user_id.py::test_registrar_storage_is_resolved_at_call_time",
    "Tests/Tools/test_note_tool_user_id.py::test_note_tools_without_a_host_database_report_it_unavailable",
    "Tests/App/test_chachanotes_fts_backfill_worker.py",
    # TASK-36948.3
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_console_unknown_draft_shape_refuses_instead_of_clean",
    "Tests/Backup_Recovery/test_unsaved_editors.py::test_console_transition_and_send_stashes_are_not_reconciled",
    # TASK-36952.3 (the media body-move series), sandboxed: the wiring pins.
    "Tests/Architecture/test_library_media_wiring.py",
    # TASK-33620.1.18.1.5: Console widget ids and selectors built from a
    # message id go through message_dom_token (pure ast scan, sandboxed). The
    # full-tier copy; light-tier PRs get it from tier_policy SUBSYSTEM_TESTS.
    "Tests/Architecture/test_console_message_dom_id_derivations.py",
    # TASK-39114: the private-SQLite registry and inventory files, red on no
    # required lane before; after every sandboxed target, because Tests/DB
    # keeps the bootstrap profile.
    "Tests/DB/test_private_sqlite.py",
    "Tests/DB/test_private_sqlite_inventory.py",
    # Phase 3 of the program, bootstrap profile (module marker or Tests/DB):
    # after every sandboxed target (TASK-32873).
    # TASK-36947.2
    "Tests/Architecture/test_application_services_bundle.py",
    # TASK-36947.5
    "Tests/Chat/test_console_initial_hook_review.py::test_console_runtime_reads_no_private_screen_attribute",
    "Tests/Chat/test_console_initial_hook_review.py::test_private_screen_read_detector_catches_each_shape",
    "Tests/Chat/test_console_initial_hook_review.py::test_every_view_seam_console_runtime_looks_up_exists_on_chat_screen",
    # TASK-36949.3, TASK-36949.4
    "Tests/DB/test_semantic_coordination_port.py",
    "Tests/DB/test_chat_record_hashing_port.py",
    # TASK-36949.6
    "Tests/DB/test_chachanotes_v53_safe_capture_trim.py::test_v53_without_the_trimming_port_fails_closed_and_stays_v52",
    "Tests/DB/test_chachanotes_v53_safe_capture_trim.py::test_fresh_database_opens_without_the_trimming_port",
    "Tests/DB/test_chachanotes_bare_open_self_migration.py::test_a_bare_open_of_a_v52_safe_capture_fails_closed_and_stays_v52",
    # TASK-41136 (bootstrap_profile); whole file, no deselects (TASK-40413).
    "Tests/Chat/test_console_provider_gateway.py",
)
#: Owner decision (2026-11-28, TASK-38716): the two MCP workbench files, moved
#: out of pr-fast-lane (where they were 31% of its test time) into their own
#: job. Both keep the collection-time profile (Tests/conftest.py's bootstrap
#: list), and nothing follows them in the job.
MCP_WORKBENCH_TARGETS = (
    "Tests/UI/test_mcp_workbench.py",
    "Tests/UI/test_mcp_tools_mode.py",
)
#: Owner decision (2026-11-06): suites runnable again after being red in no PR
#: lane, in their own job, serial under --storage-lease-guard. Sandboxed suites
#: first, then the bootstrap_profile ones (TASK-32873), except a sandboxed suite
#: whose path reads no config in-process, which may follow them (the pixel
#: buddy file below).
RECOVERED_SUITES_TARGETS = (
    # TASK-39043: TASK-38973's repaired stub-screen suites, ~86 s serial each.
    "Tests/Backup_Recovery/test_console_config_sync_lifetime.py",
    "Tests/Backup_Recovery/test_home_citation_retirement.py",
    # TASK-38976: the prompt scope-service and batch suites (TASK-38756's pins).
    "Tests/Prompt_Management/test_prompt_scope_service.py",
    "Tests/Prompt_Management/test_prompt_batch_models.py",
    "Tests/Prompts_DB/test_prompts_db_batch_mutations.py",
    # TASK-38974: Tests/Docs, red on dev in no PR lane (the User Guide and
    # README contracts). Pure file reads plus one tmp_path database; sandboxed.
    "Tests/Docs/test_console_library_controls_docs.py",
    "Tests/Docs/test_user_guide_contract.py",
    "Tests/Docs/test_user_guide_conflict_markers.py",
    "Tests/Docs/test_personas_qa_capture_script.py",
    # TASK-39149: the Trace export's bare sk_/rk_ key masking (red on dev) and
    # its pin that the credential classes masked before still are (green on
    # dev), in no PR lane before. Pure, no config read, so among the sandboxed
    # targets, before the bootstrap_profile ones.
    "Tests/Chat/test_trace_v2_collaboration.py::test_bare_underscore_keys_are_masked_wherever_sk_dash_keys_are",
    "Tests/Chat/test_trace_v2_collaboration.py::test_the_credential_classes_masked_before_are_still_masked",
    # TASK-40301: a shared bundle masks with the log sanitizer's own patterns,
    # and an older bundle holding a newly masked shape imports masked
    # (TASK-41133, owner decision 2026-11-17).
    # TASK-40303: a credentials-v1 legacy ledger keeps migrating. Pure or an
    # in-memory DB, so among the sandboxed targets too.
    "Tests/Chat/test_trace_v2_collaboration.py::test_every_shape_the_log_sanitizer_masks_is_masked_in_a_shared_bundle",
    "Tests/Chat/test_trace_v2_collaboration.py::test_the_bundle_masks_with_the_log_sanitizers_own_patterns",
    "Tests/Chat/test_trace_v2_collaboration.py::test_code_and_docs_that_only_look_like_credentials_survive_a_shared_bundle",
    "Tests/Chat/test_trace_v2_collaboration.py::test_an_older_bundle_holding_a_newly_masked_shape_imports_masked",
    # TASK-41133: compound credential labels come from the log sanitizer's
    # list, the must-mask and must-keep tables hold, a value keeps its closing
    # bracket, a masked run stops before the next field, code is masked with
    # the literals next to it, no value lingers in a cache, a must-mask bundle
    # imports holding only masked text, adversarial text and
    # long chains scan in bounded time, and the legacy ledger node covers a v1
    # and a v2 ledger under v3.
    "Tests/Chat/test_trace_v2_collaboration.py::test_the_bundle_masks_compound_labels_with_the_log_sanitizers_own_labels",
    "Tests/Chat/test_trace_v2_collaboration.py::test_every_secret_in_the_must_mask_table_is_masked",
    "Tests/Chat/test_trace_v2_collaboration.py::test_every_look_alike_in_the_must_keep_table_is_kept_and_imports",
    "Tests/Chat/test_trace_v2_collaboration.py::test_a_masked_label_value_keeps_its_closing_bracket_and_full_stop",
    "Tests/Chat/test_trace_v2_collaboration.py::test_a_masked_run_stops_before_the_next_field",
    "Tests/Chat/test_trace_v2_collaboration.py::test_code_next_to_a_secret_is_masked_whole",
    "Tests/Chat/test_trace_v2_collaboration.py::test_masking_never_caches_value_text",
    "Tests/Chat/test_trace_v2_collaboration.py::test_an_import_of_a_must_mask_bundle_stores_only_masked_text",
    "Tests/Chat/test_trace_v2_collaboration.py::test_adversarial_bundle_text_is_masked_in_bounded_time",
    "Tests/Chat/test_trace_v2_collaboration.py::test_escape_quoted_values_scan_in_linear_time",
    "Tests/Chat/test_trace_v2_collaboration.py::test_runs_after_a_value_scan_in_linear_time",
    # Round 16: import errors quote file values masked (TASK-41604), a deeply
    # nested file fails Import with a named error (TASK-41701), and the v1
    # export masks its whole payload (TASK-41603; a temp DB, closed).
    "Tests/Chat/test_trace_v2_collaboration.py::test_an_import_error_never_shows_a_credential_from_the_file",
    "Tests/Chat/test_trace_v2_collaboration.py::test_a_deeply_nested_file_fails_import_with_a_named_error",
    "Tests/Chat/test_trajectory_export.py::test_export_masks_credentials_in_message_content_and_the_title",
    "Tests/Chat/test_console_trace_legacy_migration.py::test_an_older_legacy_ledger_keeps_migrating_new_exchanges_under_the_current_version",
    # TASK-41134: the legacy trace maintenance loop's parking and projection
    # files, red on dev in no PR lane (their stand-in module lacked the loop's
    # helpers). Sandboxed, no config read.
    "Tests/Chat/test_console_trace_maintenance_parking.py",
    "Tests/Chat/test_console_trace_projection.py",
    # TASK-39172: config participant lifetimes, sandboxed and reading config
    # in-process, so before the bootstrap_profile suites.
    "Tests/Backup_Recovery/test_config_participant_lifetimes.py",
    # TASK-42115: the deleted-root guards, sandboxed, in no lane before: the
    # journal-first same-session retirement cases, the effective admission
    # roots and the companion record evidence (bootstrap digest pin).
    "Tests/Backup_Recovery/test_same_session_retirement_capture.py",
    "Tests/Backup_Recovery/test_effective_admission_roots.py",
    "Tests/Backup_Recovery/test_config_companion_missing_record_evidence.py",
    # TASK-42545: the installed-restore validation file, red on dev in no lane
    # before (a rollback helper's directory owner drifted). Sandboxed, reads
    # no config in-process.
    "Tests/Backup_Recovery/test_installed_restore_validation.py",
    # TASK-38948: the subscription background-readiness file (sandboxed,
    # ~6 s serial), which ran on no PR lane.
    "Tests/Chat/test_subscription_background_readiness.py",
    # TASK-40323: the first-run wizard's subscription-readiness file
    # (sandboxed), which ran on no lane.
    "Tests/Wizards/test_first_run_subscription_readiness.py",
    # TASK-41112: the Actor Pack export goldens, red on dev in no lane before.
    # Sandboxed, ~83 s serial; with the sandboxed suites.
    "Tests/Actor_Packs/test_actor_pack_export.py",
    # TASK-41521: the persona coordinator file (sandboxed, 10-15 s serial).
    "Tests/Actor_Packs/test_persona_actor_pack_coordinator.py",
    # TASK-33641.7 (ledger R11): the mounted Library Skills recovery controls,
    # each case in a subprocess host that resolves the theme guards. Sandboxed,
    # 14 tests; TASK-41516 moved them here from pr-fast-lane (TASK-41123's
    # node alone is 21 s in CI, the file 78 s).
    "Tests/Backup_Recovery/test_skills_recovery_controls.py",
    # TASK-33620.15.61: the Console's MCP catalog reuse key and its refusals,
    # the store fingerprints, the run-start anchor and the off-loop fingerprint
    # check (TASK-33620.15.1, TASK-33620.15.38), on no PR lane before.
    # Sandboxed, 30 tests, about 18 s in this step (serial, load 8-37; the step
    # 1565 s), 22 s in CI; pr-fast-lane, their siblings' home, has no minutes
    # left. The two mounted files are bootstrap_profile and run in
    # ADMISSION_3_TARGETS.
    "Tests/Chat/test_console_run_start_reuse_key.py",
    "Tests/MCP/test_catalog_fingerprint.py",
    "Tests/Chat/test_console_run_start_anchor.py",
    "Tests/MCP/test_run_catalog_fingerprint_off_loop.py",
    # TASK-42552: the request-provenance route census, red in no PR lane
    # before. Sandboxed and reads no config (a RecoveryRequired recorder
    # counted none), so it ends the sandboxed block.
    "Tests/Chat/test_console_request_provenance_routes.py",
    # TASK-39142: bootstrap_profile since TASK-38111. TASK-39049's keyword-leg
    # pool retirement file runs beside its four siblings.
    "Tests/Prompt_Management/test_prompt_improvement_service.py",
    "Tests/RAG_Search/test_keyword_leg_chacha.py",
    "Tests/RAG_Search/test_keyword_leg_db_resolution.py",
    "Tests/RAG_Search/test_keyword_leg_prompts.py",
    "Tests/RAG_Search/test_keyword_leg_pushdown.py",
    "Tests/RAG_Search/test_keyword_leg_tiered_merge.py",
    # TASK-39049: the Library ingest runner, guard-clean since its tests close
    # the stores they open (130 live leases before).
    "Tests/Library/test_library_ingest_runner.py",
    # TASK-39124: the built-in pixel buddy file, no Persona_Visual file ran on
    # a PR lane before. Sandboxed, yet last: nothing on its path reads config
    # in-process, so the bootstrap enrollment cannot reach it.
    # BuddyLibrary.ensure_builtin and ChaChaNotes take no config, its readiness
    # cases patch get_user_data_dir, and with no app_config the Buddy-preference
    # migration returns before its writer (library.migrate_legacy_selection).
    "Tests/Persona_Visual/test_builtin_pixel_migu_buddy.py",
    # TASK-19054.1: the server golden archive through Chatbook review and activation.
    "Tests/Persona_Visual/test_server_video_fallback.py::test_server_video_fallback_activates_every_raster_state",
    # TASK-39119: the wake reply pins, by node (the three fleet-wake nodes run
    # their bodies in private-profile children). Four other fleet-wake nodes
    # ride pr-fast-lane; none of these does. Guard-clean, ~55 s serial.
    "Tests/Chat/test_console_fleet_wake.py::test_a_wake_takes_no_mixin_anchor_from_an_earlier_unsaved_user_row",
    "Tests/Chat/test_console_fleet_wake.py::test_a_failed_wake_reply_is_saved_as_failed",
    "Tests/Chat/test_console_fleet_wake.py::test_a_wake_reply_is_the_durable_active_leaf",
    # TASK-45343: TASK-44744's wake dispose, mount seed and settlement pins
    # (private-profile children, like the three above), on no lane before.
    "Tests/Chat/test_console_fleet_wake.py::test_dispose_retires_agent_runs_after_a_cancelled_deliverys_read_ends",
    "Tests/Chat/test_console_fleet_wake.py::test_a_cancelled_mount_seed_ends_only_after_its_agent_runs_read",
    "Tests/Chat/test_console_fleet_wake.py::test_a_cancel_while_joining_the_deadline_watcher_still_settles_the_wake",
    "Tests/Chat/test_console_fleet_wake.py::test_a_refusal_ready_when_the_turn_completes_does_not_stop_the_session",
    # TASK-45343: TASK-45341's progress-intake dispose pin and the
    # TASK-45340/45341 past-the-grace pins (private-profile children too).
    "Tests/Chat/test_console_fleet_wake.py::test_dispose_retires_agent_runs_after_a_cancelled_progress_intakes_read_ends",
    "Tests/Chat/test_console_fleet_wake.py::test_a_delivery_read_past_the_grace_is_named_in_the_retirement_refusal",
    "Tests/Chat/test_console_fleet_wake.py::test_a_settlement_past_the_grace_starts_no_agent_runs_call_after_retirement",
    "Tests/Chat/test_console_fleet_wake.py::test_a_queued_intake_read_past_the_grace_keeps_agent_runs_unretired",
    # TASK-45343: TASK-45340's review-fix pins (private-profile children too).
    "Tests/Chat/test_console_fleet_wake.py::test_a_returned_wakes_fenced_settlement_goes_to_review_and_is_not_woken_again",
    "Tests/Chat/test_console_fleet_wake.py::test_the_deadline_watcher_returns_quietly_at_the_agent_runs_fence",
    "Tests/Chat/test_console_fleet_wake.py::test_a_mount_seed_past_the_grace_is_named_in_the_retirement_refusal",
    # TASK-41138's refused-wake retry file (3 private-profile tests), on no
    # lane before TASK-41516.
    "Tests/Chat/test_fleet_wake_retry.py",
    # TASK-39168: the goal-dispatch file whole (bootstrap_profile), in place of
    # TASK-39119's three goal-iteration reply-pin nodes.
    "Tests/Chat/test_console_goal_dispatch.py",
    # TASK-39119: the goal recovery file (bootstrap_profile, 4 tests, ~19 s
    # serial), which caught a regression this round and ran on no lane.
    "Tests/Chat/test_console_goal_recovery.py",
    "Tests/DB/test_goal_attempts.py",
    # TASK-42544: the index plan-pin checker's own tests (its new `dropped`
    # status), on no lane before. Tests/DB keeps the bootstrap profile; no
    # config read.
    "Tests/DB/test_check_index_plan_pins.py",
    # Round 13, all bootstrap_profile, red on no lane before: TASK-39154's
    # rewind/summarize and per-session run-state files, TASK-39164's
    # edit-and-resend and regenerate-branching files, and TASK-40097's
    # controller node (the rest of the controller file runs on no lane).
    "Tests/Chat/test_console_rewind_summarize.py",
    "Tests/Chat/test_console_run_state_per_session.py",
    "Tests/Chat/test_console_edit_resend.py",
    "Tests/Chat/test_console_regenerate_branching.py",
    "Tests/Chat/test_console_chat_controller.py::test_review_hook_gives_a_mutating_builtin_the_mutation_effect",
    # TASK-39163: the automatic Library preparation file (bootstrap_profile,
    # 90 tests), which ran on no lane. Guard-clean.
    "Tests/Chat/test_console_automatic_library_preparation.py",
    # TASK-39153: the Library ingest flow file (bootstrap_profile since
    # TASK-39141, 13 tests), which ran on no lane.
    "Tests/integration/test_library_ingest_flow.py",
    # TASK-40316: the regenerate variant-stream file (bootstrap_profile, 19
    # tests), which pins that a failed regenerate keeps the prior answer and
    # ran on no lane.
    "Tests/Chat/test_console_variant_stream.py",
    # TASK-42552: the continuation-merge, named-agent and redirect-cut files
    # (bootstrap_profile), red in no PR lane before.
    "Tests/Chat/test_console_continuation_group_merge.py",
    "Tests/Chat/test_console_named_agent_model.py",
    "Tests/Chat/test_console_redirect_stream_cut.py",
    # TASK-42552 review: the route census's capture column checked against
    # each action through the real controller (bootstrap_profile).
    "Tests/Chat/test_console_route_census_capture.py",
    # TASK-42569: the local citation boundary file (bootstrap profile by
    # name in Tests/conftest.py), red in no PR lane before.
    "Tests/Chat/test_console_local_citation_boundary.py",
    # TASK-40323: the green held-pointer case and stock skill-trust cases
    # (bootstrap_profile, private subprocesses), which ran on no lane.
    "Tests/Performance/test_app_wiring_held_pointer_currentness.py::test_actual_stock_held_pointer_refuses_before_foreign_access[collections]",
    # TASK-41140: the [skill] case and the managed received file, green once
    # re-pinned (bootstrap_profile, private subprocesses).
    "Tests/Performance/test_app_wiring_held_pointer_currentness.py::test_actual_stock_held_pointer_refuses_before_foreign_access[skill]",
    "Tests/Performance/test_app_wiring_held_pointer_currentness.py::test_actual_stock_held_pointer_refuses_before_foreign_access[skill-factory]",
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
    "Tests/Performance/test_console_managed_received_acceptance.py",
    # Round 27 (2026-11-26): TASK-42550's slot-drop file (bootstrap_profile).
    "Tests/Chat/test_console_trace_slot_drop.py",
    # Round 27: TASK-42556's child preset fallback file (bootstrap_profile),
    # on no lane before.
    "Tests/Chat/test_console_child_preset_fallback_trace.py",
    # TASK-41061 review: the hook engine's two regression nodes, on no lane.
    "Tests/Agents/test_hooks_v2_execution.py::test_cancelled_close_leaves_no_thread_waiting_for_native_custody",
    "Tests/Agents/test_hooks_v2_execution.py::test_mcp_hook_permission_stays_current_to_other_jobs_while_it_refreshes",
)
#: Deselected 2026-11-12: red on dev e0186fa10a (console_send_diagnostic
#: ContextVar token reset across contexts), owned by TASK-33621.36 AC#3; remove when fixed.
RECOVERED_SUITES_DESELECTED = (
    "Tests/Chat/test_console_automatic_library_preparation.py::test_closed_loop_pending_submit_is_emergency_detachment",
)
#: TASK-40307: the Backup_Recovery owner suites, whole, on pushes to dev only.
BACKUP_OWNER_SUITE_TARGETS = (
    "Tests/Backup_Recovery/test_builtin_later_snapshot.py",
    "Tests/Backup_Recovery/test_created_persona_subtree_rollback.py",
    "Tests/Backup_Recovery/test_created_owner_rollback.py",  # TASK-41521
    "Tests/Backup_Recovery/test_profile_pet_roundtrip.py",  # TASK-42000
    "Tests/Backup_Recovery/test_complete_roundtrip.py",
    "Tests/Backup_Recovery/test_later_rollback_credential_ui.py",
    "Tests/Backup_Recovery/test_restore_plan.py",
    "Tests/Backup_Recovery/test_detached_layout.py",
    "Tests/Backup_Recovery/test_inventory.py",
    "Tests/Backup_Recovery/test_inventory_unused_owners.py",
    "Tests/Backup_Recovery/test_visual_identity_restore.py",
    "Tests/Backup_Recovery/test_capture_service.py",
    "Tests/Backup_Recovery/test_config_sibling_capture.py",
    "Tests/Backup_Recovery/test_core_owners.py",
    "Tests/Backup_Recovery/test_operational_owners.py",
    "Tests/Backup_Recovery/test_publication_crashes.py",
    # TASK-41125: the restored-startup gating and manual extraction files,
    # red on dev in no lane before.
    "Tests/Backup_Recovery/test_activation_startup.py",
    "Tests/Backup_Recovery/test_inert_extraction.py",
    # TASK-41118: round 14's Personal Context backup, restore, re-encryption
    # and relink tests, and the activation network sync file, on no PR lane.
    "Tests/Backup_Recovery/test_activation_network_sync.py",
    "Tests/Backup_Recovery/test_portable_relocation.py",
    "Tests/Backup_Recovery/test_restore_data_groups.py",
    "Tests/Backup_Recovery/test_credentials.py",
    "Tests/Backup_Recovery/test_data_groups.py",
    # TASK-41718: the RAG indexing owner file, red on dev in no lane before.
    "Tests/Backup_Recovery/test_rag_indexing_recovery.py",
    "Tests/Personal_Context/test_repository.py",
    "Tests/Personal_Context/test_runtime_policy.py",
    "Tests/Personal_Context/test_service.py",
    "Tests/App/test_personal_context_wiring.py",
)
#: TASK-42154 AC#5 (coordinator decision 2026-11-21): recovery, first-binding
#: and legacy roundtrip files that ran on no lane (six finish nodes went red
#: on dev unseen), in their own push-to-dev job so the owner-suite step keeps
#: inside its cap.
BACKUP_BINDING_SUITE_TARGETS = (
    "Tests/Backup_Recovery/test_replacement_recovery.py",
    "Tests/Backup_Recovery/test_default_service_container.py",
    "Tests/Backup_Recovery/test_first_binding_absent_sqlite.py",
    "Tests/Backup_Recovery/test_first_binding_unused_scaffolds.py",
    "Tests/Backup_Recovery/test_first_replacement_binding.py",
    "Tests/Backup_Recovery/test_first_user_data_binding.py",
    "Tests/Backup_Recovery/test_legacy_chat_context_roundtrip.py",
    # TASK-45318 (round 33): child-process backup files, on no lane before.
    "Tests/Backup_Recovery/test_first_note_backup.py",
    "Tests/ProductionApp/test_backup_restore_composition.py",
)
#: Deselected from the owner-suite step. TASK-41116 re-admitted every node
#: once red there; these two (green, about 2.5 and 5 min each) run in
#: backup-recovery-binding-dev instead, because the owner step ran up to 81.3
#: of its 85 min on the 2026-11-26..30 nightlies (round 30 review).
BACKUP_OWNER_SUITES_DESELECTED = (
    "Tests/Backup_Recovery/test_complete_roundtrip.py::test_two_captured_profiles_restore_and_open_with_native_content",
    "Tests/Backup_Recovery/test_later_rollback_credential_ui.py::test_f9_later_rollback_requires_explicit_credential_review",
)
#: TASK-33621.173 (round 30 review): the slow 1000-send test, run alone.
DURABLE_SLOW_NODE = (
    "Tests/Chat/test_console_durable_turn_fix_round1.py::"
    "test_success_cleanup_drops_content_and_bounds_minimal_tombstones"
)
DREAMS_ADMISSION_TARGETS = (
    # TASK-33621.173: the sandboxed Console mix-in files first.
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
)

#: The admission-sensitive invocation, exactly, in order (review of #3106,
#: W1). Only the sandboxed step had an exact pin, so dropping a file here or
#: shortening its ``--timeout=300`` passed every contract. These are
#: ``bootstrap_profile`` suites (TASK-32873); they run in their own job,
#: ``pr-fast-lane-admission`` (TASK-34916).
ADMISSION_TARGETS = (
    "Tests/Chat/test_console_run_log_connection_ownership.py",
    "Tests/Chat/test_console_chat_create_connection_ownership.py",
    "Tests/DB/test_chachanotes_connection_quiescence.py",
    "Tests/DB/test_operation_owned_connection_retirement.py",
    "Tests/UI/test_console_runtime_ownership.py",
    "Tests/UI/test_console_partial_resize.py",
    "Tests/Chat/test_console_viewless_hooks.py",
    "Tests/Agents/test_install_skill_runtime_tool.py",
    "Tests/Chat/test_console_chat_create_integration.py",
    "Tests/Chat/test_continuation_create_flush_race.py",  # TASK-34100.3
    "Tests/Chat/test_continuation_unwritten_store_failures.py",  # TASK-34100.3
    "Tests/Notes/test_notes_sync_tail_edit.py",
    "Tests/Notes/test_notes_sync_delete_restore_signal.py",
    "Tests/Notes/test_notes_sync_crlf_single_line.py",
    "Tests/Notes/test_notes_sync_source_moved_settle.py",
    "Tests/Notes/test_notes_sync_watcher_after_heal.py",
    "Tests/Notes/test_notes_sync_version_only_move.py",
    "Tests/Notes/test_notes_sync_resave_window.py",
    "Tests/Notes/test_notes_sync_attention_fence.py",
    # TASK-34000.16 (P1-C final fix round, I-D ruling): the refused-file
    # data-integrity pins (identity-first rename, no deletion review for a
    # corrupted bound file, activation refused before any mutation).
    "Tests/Notes/test_notes_sync_refused_files_integrity.py",
    "Tests/Agents/test_first_request_window_honest_plan.py",
    "Tests/Chat/test_console_capacity_refusal_copy.py",
    # Roleplay frame B1 (TASK-33910.2): the mounted Roleplay frame suites.
    "Tests/UI/test_roleplay_frame_harness.py",
    "Tests/UI/test_roleplay_header.py",
    "Tests/UI/test_roleplay_hostile_names.py",
    "Tests/UI/test_roleplay_journeys.py",
    "Tests/UI/test_app_factory_cleanup.py",
    # TASK-33008 (Phase 8 review): the footer drops a key the screen lists as
    # unavailable. The footer reads guarded config while it composes, so the
    # node keeps the bootstrap profile and runs here.
    "Tests/UI/test_app_footer_shortcut_context.py::test_a_global_key_the_screen_lists_as_unavailable_is_left_out",
    # TASK-33008 review round 2: the wizard's Phase 8 nodes (moved here from
    # the sandboxed step: the wizard file's pytestmark is bootstrap_profile,
    # TASK-32873), the refused-key line, and the card-fit and toast nodes,
    # which read guarded config through the app import or _build_test_app.
    "Tests/Wizards/test_first_run_setup_wizard.py::test_model_status_is_plain_text_that_space_and_enter_cannot_pick",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_model_render_in_flight_at_quit_mounts_nothing",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_401_to_a_request_that_sent_no_key_asks_for_a_key",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_401_to_a_test_that_sent_no_key_asks_for_a_key",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_401_to_a_test_reads_as_a_key_problem_after_next",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_claude_subscription_is_never_told_to_add_an_api_key",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_check_that_asks_for_a_key_brings_authentication_into_view",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_listing_that_sent_no_key_and_got_through_makes_the_key_optional",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_the_pinned_notice_keeps_clear_of_the_frame",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_refused_key_is_told_as_checked_and_the_section_not_optional",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_listing_that_refused_a_sent_key_makes_the_key_required",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_403_to_a_listing_of_a_sent_key_does_not_reject_it",
    # Owner decision D2 (2026-10-17): a keyless 403 hints at a key on both
    # steps, by the listing and by Test (bootstrap_profile file), 3 of 3 serial.
    "Tests/Wizards/test_first_run_setup_wizard.py::test_a_keyless_403_reads_as_unavailable_with_a_key_hint_on_both_steps",
    "Tests/UI/test_console_setup_card_fit.py::test_a_long_provider_name_never_wraps_the_readiness_word",
    "Tests/UI/test_console_setup_card_fit.py::test_the_name_budget_constant_matches_the_card_rule",
    "Tests/UI/test_console_toast_placement.py::test_a_dialog_over_the_console_draws_each_notice_once",
    "Tests/Backup_Recovery/test_canvas_policy_worker.py::test_stock_canvas_poll_leaves_the_retired_read_callback_handoff",
    "Tests/Backup_Recovery/test_canvas_policy_worker.py::test_identity_releases_unissued_read_and_accepts_unchanged_install",
    "Tests/Backup_Recovery/test_canvas_policy_worker.py::test_stock_canvas_policy_poll_declines_busy_config_lock",
    # TASK-42137 (2026-11-21): native confirmed Undo, including its
    # post-confirmation run-active recheck copy, on no lane before
    # (bootstrap_profile module; 34 tests in 195.8 s serially with this
    # step's flags at load 48, and review rev1's real Console card test
    # 18.4 s more at load 52).
    "Tests/Workspaces/test_native_confirmed_undo.py",
    # TASK-42344: exercise the legacy and native lifecycle paths on Linux.
    "Tests/Chat/test_hooks_v2_lifecycle.py",
    # TASK-45343: TASK-44744's review-admission pin (a cancelled admission
    # ends only after its AgentRuns read), beside the owned-connection
    # retirement suites above. Last: it leaves a WorkspaceDB lease, which the
    # lease-guarded jobs refuse.
    "Tests/Agents/test_code_review_boundary_ledger.py::test_cancelled_review_admission_ends_only_after_its_agent_runs_read",
    # TASK-45343: TASK-45340's registered-and-fenced review read (same
    # fixture, same WorkspaceDB lease), so it stays last beside it.
    "Tests/Agents/test_code_review_boundary_ledger.py::test_review_admission_agent_runs_read_is_registered_and_fenced",
)

#: The second admission-sensitive job's invocation, exactly, in order
#: (TASK-35575, the owner's decision of 2026-10-19): Phase 9's
#: model-config targets, split out of ``pr-fast-lane-admission`` when the
#: 93 targets in one job took 29.8 and 27.4 min of its 35-min cap on
#: PR #3169's two runs. Same order as they had there.
ADMISSION_2_TARGETS = (
    # Phase 9's whole-PR review, round 2 (TASK-33641.1, TASK-33003.15): the
    # step's three many-case pure rule tests lead it, ahead of every mounted
    # target. Tests/conftest.py collects garbage after every Tests/UI test, and
    # that pass slows as mounted targets grow the heap: the 623-case chrome rule
    # test took 710 s of a 956 s run behind them and 74-80 s here (42 s alone;
    # the step's collection is the rest). Their own pytest step would save
    # about 45 s, which is not worth a second step in this job.
    "Tests/UI/test_theme_contrast.py::test_app_chrome_lines_clear_non_text_contrast",
    "Tests/UI/test_theme_contrast.py::test_library_pane_frames_clear_non_text_contrast",
    "Tests/UI/test_theme_contrast.py::test_workflow_pane_edges_clear_non_text_contrast",
    # TASK-37270: local provider identities and native SSE/Stop contracts.
    "Tests/Chat/test_strata_providers.py",
    "Tests/LLM_Calls/test_local_chat_streaming.py",
    "Tests/Chat/test_local_reasoning_gateway.py",
    "Tests/Chat/test_streaming_stop_closes_transport.py",
    # TASK-41508: test_console_agent_call_thinking.py's two nodes left for the
    # whole file in the Console P0 gate's admission-sensitive step.
    # TASK-33005.7 (whole-PR review, round 2): the one pin of the composer's
    # setup-blocker reason strings (the capture phase's F2 copy and round 1's
    # endpoint reason). A pure function test, but its file's module pytestmark
    # is bootstrap_profile, so it runs here (ledger R11), not in the census.
    "Tests/UI/test_console_workbench_contract.py::test_console_disabled_reason_copy_maps_setup_blockers",
    # Phase 9 Task 14 (ledger R11): TASK-33641.3's backend-row tests are
    # bootstrap_profile, so they run here (12 cases, ~20 s, 3 of 3 serial).
    "Tests/UI/test_settings_image_gen_panel.py::test_backend_rows_paint_each_name_whole_before_one_status_column",
    "Tests/UI/test_settings_image_gen_panel.py::test_a_long_probe_result_shortens_the_name_and_keeps_test_in_the_row",
    # Phase 9 capture fix wave, review round 1 (ledger R11): the bootstrap_profile
    # node ids this phase had put in the UI census run here instead: the Image
    # and Video Gen backend editors (TASK-33641.3, 4 cases), the endpoint discovery nodes
    # (TASK-33006.19, TASK-33006.25, TASK-33005.12, TASK-35190; 16 cases) and
    # the weekly queue row (TASK-33641.4, 2 cases). 22 cases, ~80 s serial.
    "Tests/UI/test_settings_image_gen_panel.py::test_the_backend_editor_is_whole_and_save_reachable",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_listing_is_offered_in_pick_mode_only_for_the_endpoint_that_listed_it",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_listing_is_not_offered_once_its_pick_restores_another_endpoint",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_listing_is_offered_only_while_its_pick_keeps_the_listed_endpoint",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_created_entry_listed_under_the_close_guard_says_how_to_pick_it",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_listing_at_this_chats_endpoint_replaces_the_configured_servers",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_listing_at_this_chats_endpoint_replaces_a_loaded_catalog",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_pick_on_the_chats_own_provider_keeps_its_session_endpoint",
    "Tests/UI/test_console_endpoint_discovery.py::test_an_unseen_pick_keeps_the_chats_url_except_on_a_registry_entry",
    "Tests/UI/test_console_endpoint_discovery.py::test_a_pick_keeps_the_endpoint_its_provider_had_last",
    "Tests/UI/test_schedules_disabled_state.py::test_a_dispatched_weekly_row_paints_its_relative_next_run",
    # Phase 9's whole-PR review, round 1 (2026-10-18): the model-config tests
    # that are the only evidence for ticked criteria and ran in no PR lane.
    # Each is bootstrap_profile (its own mark, its module's, or Tests/conftest.py's
    # file list), each 3 of 3 serial in this job's install set. TASK-33003.11 and
    # TASK-33006.23: the view tabs paint whole labels and their '●' mark.
    "Tests/UI/test_console_settings_geometry.py::test_view_tabs_paint_their_whole_labels_after_each_view_switch",
    "Tests/UI/test_console_settings_geometry.py::test_a_selected_view_tab_paints_its_mark_while_it_holds_focus",
    # The file's four UI census nodes, which TASK-33006.24's module mark made
    # bootstrap_profile (ledger R11 puts them here, not in the census).
    "Tests/UI/test_console_settings_geometry.py::test_context_view_leaves_the_nav_bar_visible",
    "Tests/UI/test_console_settings_geometry.py::test_every_field_help_line_is_whole_at_full_screen",
    "Tests/UI/test_console_settings_geometry.py::test_footer_hint_and_buttons_are_set_apart",
    "Tests/UI/test_console_settings_geometry.py::test_chat_settings_size_is_its_width_token_by_22_capped_to_the_viewport",
    # TASK-33006.21: on_mount and a subscription change each build default
    # readiness once; TASK-33006.22: the Context view names the unsaved endpoint.
    "Tests/UI/test_console_session_settings.py::test_console_settings_mount_builds_default_readiness_once",
    "Tests/UI/test_console_session_settings.py::test_console_settings_subscription_change_builds_default_readiness_once",
    "Tests/UI/test_console_session_settings.py::test_console_settings_context_view_says_where_to_save_an_unsaved_endpoint",
    "Tests/UI/test_console_session_settings.py::test_console_settings_default_recovery_adds_no_unsaved_endpoint_reason",
    # TASK-33666: Stop on a silent provider releases the run thread (whole file).
    # TASK-34100.3.2 added the late-refusal pins (real controller, only the
    # HTTP call replaced): 6 tests in 31 s serially at load 55, 2026-12-10.
    "Tests/Chat/test_console_stop_silent_provider.py",
    # TASK-33667's relaunch nodes run whole in plugins-recovery-ui (TASK-33621.236).
    "Tests/Chat/test_console_durable_turn_acceptance.py::test_missing_policy_repair_rolls_back_with_a_late_turn_failure",
    "Tests/Chat/test_automatic_launch_recovery.py::test_chat_opened_while_the_wake_loads_its_tree_is_not_opened_twice",
    # TASK-33641.4: an enabled recurring reminder shows its next run, and the
    # two queue pins the row-order fix rewrote (now marked, as the new nodes).
    "Tests/UI/test_schedules_disabled_state.py::test_enabled_recurring_reminder_shows_its_next_run_whatever_its_last_status",
    "Tests/UI/test_schedules_disabled_state.py::test_rearmed_one_time_reminder_shows_its_new_run",
    "Tests/UI/test_schedules_disabled_state.py::test_reminder_that_will_not_run_keeps_its_dash_form",
    "Tests/UI/test_schedules_disabled_state.py::test_enabled_recurring_reminder_with_no_next_run_reads_the_plain_dash",
    "Tests/UI/test_schedules_disabled_state.py::test_real_recurring_dispatch_keeps_the_next_run_visible",
    "Tests/UI/test_schedules_disabled_state.py::test_disabled_row_and_badge_read_disabled_and_survive_refresh",
    "Tests/UI/test_schedules_next_run_relative.py::test_completed_recurring_reminder_shows_its_next_run_in_queue_and_detail",
    "Tests/UI/test_schedules_next_run_relative.py::test_queue_cell_and_detail_pane_agree_on_the_relative_form",
    # TASK-33641.4 (whole-PR review, round 2): the third rewritten pin, a
    # definition row's subtitle. Pure, but Tests/UI/conftest.py imports the app
    # under the per-test redirect at setup, so unmarked it errors with
    # RecoveryRequired in a process that has not imported the app; marked
    # bootstrap_profile, it left the UI census for this step (ledger R11).
    "Tests/UI/test_schedules_workbench.py::test_definition_row_subtitle_carries_a_timezone_label",
    # TASK-33003.15: the Workflows panes paint readable edges and text (their
    # two rule tests lead this tuple); TASK-33003.16: a surface set to auto
    # stays measurable; TASK-33641.1: the app chrome lines paint at 3:1 as
    # painted (their rule test leads this tuple too).
    "Tests/UI/test_theme_contrast.py::test_workflow_panes_paint_readable_edges_and_text",
    "Tests/UI/test_theme_contrast.py::test_user_theme_with_auto_on_a_surface_stays_measurable",
    "Tests/UI/test_theme_contrast.py::test_app_chrome_lines_paint_at_non_text_contrast",
    # TASK-33003.19 and TASK-33006.17: the Console modal inventory, launch
    # declarations and contract tables (they drift with every new Console modal
    # on dev), the redirected click, and the mounted rows those riders changed.
    # Node ids, about 70 s serial: the whole file is 120 cases and ~2.7 min.
    "Tests/UI/test_console_modal_dismissal.py::test_console_modal_launch_declarations_match_runtime_construction",
    "Tests/UI/test_console_modal_dismissal.py::test_console_modal_inventory_matches_runtime_ast_and_transitive_launches",
    "Tests/UI/test_console_modal_dismissal.py::test_task2_modal_contract_table_is_complete_and_adopted",
    "Tests/UI/test_console_modal_dismissal.py::test_task3_modal_contract_table_is_complete_and_adopted",
    "Tests/UI/test_console_modal_dismissal.py::test_task4_transitive_modal_contract_table_is_complete_and_adopted",
    "Tests/UI/test_console_modal_dismissal.py::test_settings_redirected_select_click_uses_real_mro_dispatch",
    "Tests/UI/test_console_modal_dismissal.py::test_task4_shared_modal_cancel_sources_return_exact_result",
    "Tests/UI/test_console_modal_dismissal.py::test_task2_contract_selector_exists_and_escape_returns_cancel_result",
    "Tests/UI/test_console_modal_dismissal.py::test_held_tool_slots_cancel_preserves_capacity",
    "Tests/UI/test_console_modal_dismissal.py::test_task3_contract_selector_exists_and_escape_returns_cancel_result",
    # TASK-33666 (Phase 9 fix): a Stop keeps the chat start's automatic slot
    # until the provider worker, and the bridge worker, exit (bootstrap_profile).
    "Tests/Chat/test_console_chat_start.py::test_stop_keeps_native_claim_until_generic_provider_adapter_exits",
    "Tests/Chat/test_console_chat_start.py::test_stop_keeps_native_claim_until_actual_bridge_worker_exits",
    # TASK-32755.3: selected STT readiness and its publication/cancellation pins.
    "Tests/Library/test_transcription_readiness.py",
    "Tests/Library/test_ingest_stt_warnings.py",
    "Tests/UI/test_library_ingest_readiness.py",
    "Tests/UI/test_library_ingest_canvas.py::test_external_preparation_status_and_cancel_are_stable_and_path_free",
    "Tests/UI/test_library_ingest_canvas.py::test_physical_external_cancel_releases_scope_and_preserves_form",
    # TASK-33620.15.1.3: opening the Inspect rail, a run completion and a poll
    # tick build no turn configuration for the Environment panel (the mounted
    # Console; bootstrap_profile, ~8 s).
    "Tests/UI/test_console_environment_refresh_off_loop.py",
    # TASK-36384: pins that ran only on main pushes and nightly. TASK-35835's
    # quit persistence (whole file; bootstrap_profile by Tests/conftest.py's
    # test_config_ rule) and its real-app quit, whose app runs in a subprocess
    # with its own profile. Tests/ProductionApp/conftest.py patches
    # tldw_chatbook.app by name at setup, which imports the app there; under
    # the per-test redirect that is RecoveryRequired when nothing collected has
    # imported it, so the node is marked bootstrap_profile (as the definition
    # row's subtitle above) and passes without any neighbour importing the app.
    # Then TASK-35578's listed-pick note on the Model step (bootstrap_profile,
    # 5 cases) and its real setup save (a private-profile child).
    "Tests/test_config_persistence_owner.py",
    "Tests/ProductionApp/test_config_profile_isolation.py::test_real_app_quit_persists_only_the_effective_config",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_model_step_says_a_listed_pick_is_not_added_to_the_saved_model_list",
    "Tests/Wizards/test_first_run_setup_integration.py::test_a_listed_model_setup_saves_leaves_the_saved_model_list_alone",
    # TASK-33620.15.4: a send's ordinary durable commit opens the store's
    # commit window while it runs on its thread, and closes it after success,
    # failure and a cancelled caller (bootstrap_profile, three cases, ~7 s).
    "Tests/Chat/test_console_durable_commit_window.py",
    # TASK-33620.15.1.6: the Environment panel's automatic refreshes and its
    # landings read Change Review consent off the UI loop, and the stale-scope
    # guard still drops an old root's landing (the mounted Console;
    # bootstrap_profile, three tests).
    "Tests/UI/test_console_environment_root_reads.py",
    # TASK-33620.15.1.5: the snapshot builder, hook authority and the
    # Environment / Change Review accessor answer from one helper, as str
    # (the mounted Console; bootstrap_profile, two tests).
    "Tests/UI/test_console_session_admitted_roots.py",
    # TASK-33620.15.1.4: a rail's edge focus cue restyles only the rail and its
    # own control, never the rail's subtree (the mounted Console;
    # bootstrap_profile, two tests, ~18 s).
    "Tests/UI/test_console_edge_focus_restyle_scope.py",
    # TASK-34100.5.3 (plain chat's light tool surface): its suites and the
    # wizard/owner-binding nodes it changed. All bootstrap_profile (they read
    # and write the gates through the profile's config). Here, not in
    # pr-fast-lane-admission, which keeps dev's targets under its cap
    # (TASK-35575); this job had about 25 min of its 35 spare.
    "Tests/Wizards/test_first_run_setup_wizard.py::test_summary_quick_track_shows_defaults_note",
    "Tests/Wizards/test_first_run_setup_wizard.py::test_tools_step_copy_comes_from_the_shared_gate_table",
    "Tests/Chat/test_console_owner_live_bindings.py::test_compaction_reads_replaced_services_globals_and_accounting",
    "Tests/Chat/test_console_light_tool_surface.py",
    "Tests/Chat/test_console_light_surface_context_meter.py",
    "Tests/Chat/test_console_tool_surface_preparation.py",
    "Tests/Chat/test_console_light_surface_voice.py",
    "Tests/Chat/test_console_light_surface_goal_runs.py",
    "Tests/UI/test_mcp_full_agent_tools_gate.py",
    "Tests/Wizards/test_first_run_tool_surface_summary.py",
    # TASK-33620.10: every provider streams by default -- the shipped template
    # and config loads (bootstrap_profile by Tests/conftest.py's test_config_
    # rule, 68 cases, ~4 s) and a mounted Console send that shows partial
    # reply text from a drip provider (bootstrap_profile, ~22 s).
    "Tests/test_config_streaming_default.py",
    "Tests/UI/test_console_streaming_default_screen.py",
    # TASK-37421: a self-hosted server that refuses streaming is retried once
    # without streaming -- real adapters against a loopback server
    # (bootstrap_profile, ten cases, ~12 s) and a mounted Console send that
    # persists one reply with the retry's usage (bootstrap_profile, ~8 s).
    "Tests/Chat/test_console_refused_stream_retry.py",
    "Tests/Chat/test_self_hosted_retry_accounting.py",
    "Tests/UI/test_console_refused_stream_retry_screen.py",
    # TASK-37762: a named custom endpoint's traced request records the saved
    # user revision, and its refused or empty stream's retry is traced with
    # capture on -- the real trace boundary factory against a loopback
    # server (bootstrap_profile, six cases, ~13 s).
    "Tests/Chat/test_custom_endpoint_trace_surface.py",
    # TASK-37600: character launch selection and modal resume (bootstrap_profile).
    "Tests/UI/test_console_session_controller.py::test_character_launch_uses_worked_chat_pair_over_stale_controls",
    "Tests/UI/test_console_session_controller.py::test_character_launch_aligns_workspace_before_modal_resume",
    # TASK-33620.8.3: the one-time citation-records answer -- its precedence,
    # eligibility and answer file (bootstrap_profile, ~10 s), the Automatic
    # path's question closed by a real Escape (~10 s) and Don't keep never
    # asked again after a restart (~20 s serial; mounted Console).
    "Tests/Chat/test_citation_records_choice.py",
    "Tests/UI/test_console_citation_records_question.py::test_automatic_library_reply_asks_and_escape_leaves_it_unanswered",
    "Tests/UI/test_console_citation_records_question.py::test_dont_keep_is_never_asked_again_and_the_palette_changes_it",
)

#: The third admission-sensitive job's invocation, exactly, in order (Roleplay
#: frame B2b, TASK-33910.4, the owner's decision of 2026-10-31): B2b's mounted
#: Roleplay suites, split out of ``pr-fast-lane-admission-2`` when lane 2 with
#: them hit its 35-min cap at 99% on PR #3334's run 41169081459.
ADMISSION_3_TARGETS = (
    # TASK-42073: the Library Skills import file (module bootstrap_profile,
    # 49 tests), on no lane before. Put first while the theme node left ~10.6M
    # cached parsed-CSS objects for every later per-test gc.collect() to walk.
    # TASK-42144 bounded that cache, so the order no longer matters for
    # teardown cost; it stays as measured.
    "Tests/Skills/test_skills_import.py",
    # TASK-33620.15.61: the mounted Console MCP catalog reuse and anchor files
    # (TASK-33620.15.1, TASK-33620.15.38; bootstrap_profile, 11 tests each),
    # on no PR lane before. Ahead of the Roleplay files: before TASK-42144
    # bounded the theme node's parse cache, at the tail their teardown grew
    # 2.4 s -> 51 s a file. Re-timed 2026-11-22 (serial, load 8-37): 93 s of
    # the step's 1122 s here, 114 s of 1131 s at the tail.
    "Tests/UI/test_console_mcp_catalog_reuse.py",
    "Tests/UI/test_console_mcp_catalog_anchor.py",
    # Roleplay frame B2b (TASK-33910.4, owner decision D7, 2026-10-26): the
    # one Import picker, mounted on real stores (bootstrap_profile; 44 cases,
    # about 95 s serial).
    "Tests/UI/test_roleplay_import_app.py",
    # Roleplay frame B2b (TASK-33910.4, owner decision 2026-10-30): moved from
    # admission lane 1, whose worst case with B2b's cases was 32.3-32.7 of 35 min.
    # Roleplay frame B3's tests of the same list run in ADMISSION_5_TARGETS
    # (owner decision O5, 2026-11-29).
    "Tests/UI/test_roleplay_item_list_app.py",
    # Frame slice B2b T8 (same decision): the items search's placeholder and
    # typed text painted at AA on every measurable theme (bootstrap_profile;
    # 89 themes in one app, about 45 s).
    "Tests/UI/test_theme_contrast.py::test_roleplay_items_search_placeholder_and_typed_text_clear_aa_on_every_theme",
    # TASK-33621.153: the Ask-hold wall-clock pins, on no PR lane before. The
    # ledger's fake-clock file (bootstrap profile by its Tests/DB directory,
    # 3.9 s serial) and the real-controller compaction-hold file (module
    # bootstrap_profile, 77 s serial), both at load 22-27.
    "Tests/DB/test_automatic_work_deadlines.py",
    "Tests/Chat/test_console_automatic_turn_compaction_hold.py",
    "Tests/Chat/test_console_context_presentation_reads.py",
    "Tests/Chat/test_response_rules_transport.py",
    # TASK-34100.2 (PR #3517's round-24 port): its first-chat files with
    # bootstrap_profile nodes (rate limits, OpenRouter replies, the wizard's
    # key check and local streaming), on no lane before.
    "Tests/Chat/test_rate_limit_reads_as_rate_limit.py",
    # TASK-42529: OpenAI's streamed 400 leaves the stream as a typed error
    # (one bootstrap_profile node; the rest of its file is sandboxed).
    "Tests/Chat/test_openai_streaming_usage.py::test_400_not_naming_stream_options_is_passed_through_unretried",
    "Tests/LLM_Calls/test_openrouter_response_extras.py",
    "Tests/Wizards/test_first_run_key_check.py",
    "Tests/Wizards/test_first_run_local_streaming.py",
)

#: Follow-ups burn-down lanes (owner decision 2026-11-18, "New job"): the
#: bootstrap_profile files TASK-41307, TASK-41310 and TASK-41313..41316
#: repaired or added, which ran on no PR lane (about 16.7 min serially).
ADMISSION_4_TARGETS = (
    # TASK-41313: run-log prompt, stats slice and survivor lifetimes, and the
    # fleet budget boundary probes (97 s serially for the four at load 15).
    "Tests/Agents/test_run_log_prompt_integration.py",
    "Tests/Agents/test_run_log_stats_slice_runtime_tools.py",
    "Tests/Agents/test_run_log_survivor_lifetime.py",
    "Tests/Chat/test_fleet_budget_boundary_probes.py",
    # TASK-41314: native workflow planning custody (27 tests, 8.6 min serially).
    "Tests/Chat/test_workflow_planning_native.py",
    # TASK-41315 / TASK-41316: a Console agent turn's original storage and MCP
    # sources, and the first-send survivor (6.0 min serially for the two).
    "Tests/Chat/test_console_agent_storage_sources.py",
    "Tests/Chat/test_console_first_send_survivor_native.py",
    # TASK-41310 / TASK-41307: trace capture after a native spawn_subagent, and
    # pre-run cleanup on Stop (30 s serially for the two).
    "Tests/Chat/test_console_spawn_subagent_trace_capture.py",
    "Tests/Chat/test_console_pre_run_cleanup_stop.py",
    # TASK-41630..41655 burn-down (2026-11-19): reference custody (TASK-41655,
    # owner decision: a busy worktree refuses the Send), change-turn tracking
    # (TASK-41633), configuration preparation (TASK-41644/41649/41655) and the
    # runtime lifetime file with the no-running-app round guard (TASK-41637);
    # 218 tests, 7.2 min serially at load 33-43.
    "Tests/Chat/test_console_reference_custody.py",
    "Tests/Chat/test_change_turn_tracking.py",
    "Tests/Chat/test_console_configuration_preparation.py",
    "Tests/Chat/test_console_runtime_lifetime.py",
    # TASK-41633: the Console right rail (37 tests, 213 s) and rail
    # reconciliation (54, 348 s), green with their bootstrap_profile markers;
    # here rather than the UI census, whose newest entries had no CI timings yet.
    "Tests/UI/test_console_right_rail.py",
    "Tests/UI/test_console_rail_reconciliation.py",
    # TASK-41645/41646/41647 and TASK-41320: workflow controls under an
    # unproven return, the driver closing never-launched preparations, and
    # "applied" reporting (14 tests, 6.6 min serially at load 31-44).
    "Tests/Chat/test_workflow_failed_phase_release.py",
    # TASK-42157: the headless-wake invariants, the off-view wake mark and the
    # wake-notice staleness files, red locally on the profile trap and on no
    # lane before (19 tests, 53 s serially at load 32-36).
    "Tests/Chat/test_console_headless_wake_invariants.py",
    "Tests/Chat/test_console_fleet_wake_view_mark.py",
    "Tests/Chat/test_console_fleet_wake_staleness.py",
    # TASK-42281 (owner, 2026-11-22): TASK-42173's regression. UserPromptSubmit
    # hooks run (and can block) while a Console submit holds its agent
    # admission. bootstrap_profile with native POSIX group custody; two cases,
    # about 1.7 s.
    "Tests/Agents/test_native_legacy_hooks.py::test_prompt_hook_runs_while_the_submit_task_holds_its_agent_admission",
    # TASK-41943: a prepared legacy notification and a waiting PreToolUse refuse
    # a hook source changed after capture. bootstrap_profile; 5 tests, 6.5 s.
    "Tests/Agents/test_legacy_prepared_notification_source.py",
)

#: The fifth admission-sensitive job's invocation, exactly, in order (Roleplay
#: frame B3, TASK-33910.5, the owner's decision O5 of 2026-11-29, "New
#: admission lane 5"): B3's mounted item-list keyboard tests, moved verbatim
#: out of ``Tests/UI/test_roleplay_item_list_app.py``, with which
#: ``pr-fast-lane-admission-3`` would have run past its 35-min cap.
ADMISSION_5_TARGETS = (
    # Roleplay frame B3 (TASK-33910.5, owner decision O5, 2026-11-29): the
    # keyboard foundations on the mounted items list (bootstrap_profile).
    "Tests/UI/test_roleplay_item_list_keys_app.py",
)

#: The lasting-sync real-stack files (a real database, a real ``.md``, the
#: production runtime). They are ``bootstrap_profile``, so they run in the
#: admission-sensitive invocation, never in the sandboxed one above. Pinned as
#: a subset: that step also holds other teams' files.
NOTES_SYNC_REAL_STACK_TARGETS = (
    "Tests/Notes/test_notes_sync_tail_edit.py",
    "Tests/Notes/test_notes_sync_delete_restore_signal.py",
    "Tests/Notes/test_notes_sync_crlf_single_line.py",
    "Tests/Notes/test_notes_sync_source_moved_settle.py",
    "Tests/Notes/test_notes_sync_watcher_after_heal.py",
    "Tests/Notes/test_notes_sync_version_only_move.py",
    "Tests/Notes/test_notes_sync_resave_window.py",
    "Tests/Notes/test_notes_sync_attention_fence.py",
    "Tests/Notes/test_notes_sync_refused_files_integrity.py",
)
HEAVY_JOB_KEYS = {
    "core-tests",
    "artifact-lease-spike",
    "artifact-lease-shape",
    "artifact-lease-gate",
    "ui-tests",
    "textual-minimum",
    "all-tests",
    "test-summary",
    "backup-platform-windows",
}
STANDALONE_WORKFLOWS = (
    "derived-artifacts.yml",
    "perf-guard.yml",
)


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOW_ROOT / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))


def _named_step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


def _pytest_targets(run: str) -> tuple[str, ...]:
    tokens = shlex.split(run.replace("\\\n", " "), comments=True)
    return tuple(
        token
        for token in tokens[1:]
        if token == "Tests"
        or token.startswith(("Tests/", "packages/tldw_profile_core/tests/"))
    )


def _assert_ui_capacity(workflow: dict) -> None:
    strategy = workflow["jobs"]["ui-fast-lane"]["strategy"]
    # TASK-43400 (owner decision 2026-11-30): shards dealt by recorded
    # duration, all at once (42 at 21 before); 17 since the review's headroom
    # finding (16 left 4 points above the pin).
    assert strategy["matrix"] == {"shard": list(range(1, 18))}
    assert strategy.get("max-parallel") == 17


def test_ui_capacity_preserves_peak_runner_budget() -> None:
    _assert_ui_capacity(_workflow("derived-artifacts.yml"))


@pytest.mark.parametrize(
    "mutation",
    [
        "missing-parallel",
        "raised-parallel",
        "missing-shard",
        "duplicate-shard",
    ],
)
def test_ui_capacity_rejects_unbounded_or_incomplete_matrix(mutation: str) -> None:
    workflow = _workflow("derived-artifacts.yml")
    _assert_ui_capacity(workflow)
    strategy = workflow["jobs"]["ui-fast-lane"]["strategy"]
    if mutation == "missing-parallel":
        del strategy["max-parallel"]
    elif mutation == "raised-parallel":
        strategy["max-parallel"] += 1
    elif mutation == "missing-shard":
        strategy["matrix"]["shard"].pop()
    else:
        strategy["matrix"]["shard"].append(28)
    with pytest.raises(AssertionError):
        _assert_ui_capacity(workflow)


def _assert_required_aggregation(workflow: dict) -> None:
    fast = workflow["jobs"]["pr-fast-lane"]
    required = workflow["jobs"]["derived-artifacts"]
    assert not fast.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in fast["steps"])
    assert required["name"] == "Derived artifacts reproduce from their sources"
    # TASK-32908: ui-fast-lane joined the aggregation. Both lanes are ordinary
    # jobs; `derived-artifacts` remains the only branch-protection context, so
    # each lane needs its own verdict step below or a red lane would leave the
    # required check green.
    # TASK-33621.27: the Console P0 regression gate is the third lane.
    # TASK-34916: the PR Fast Lane's admission-sensitive half is its own job.
    # TASK-34929: the Dreams tracking tests are the fifth lane.
    # TASK-34986: PR2921's Dreams/Guardian steps left console-p0-gate.
    # TASK-35575: the admission-sensitive suites run in two jobs.
    assert required.get("needs") == [
        "preflight",
        "dev-light",
        "release-qualification",
        "pr-fast-lane",
        "pr-fast-lane-admission",
        "pr-fast-lane-admission-2",
        "pr-fast-lane-admission-3",
        "pr-fast-lane-admission-4",
        "pr-fast-lane-admission-5",
        "ui-fast-lane",
        "ui-fast-lane-hybrid",  # TASK-43400: ui-fast-lane's hybrid mode
        "plugins-recovery-ui",
        "console-p0-gate",
        "dreams-boundary",
        "dreams-tracking",
        "architecture-guards",
        "pr-fast-lane-arch",
        "recovered-suites",
        "pr-fast-lane-mcp-workbench",
        "project-index-contract",
    ]
    draft_guard = (
        "github.event_name == 'workflow_dispatch' || github.event_name != 'pull_request' "
        "|| !github.event.pull_request.draft "
        "|| contains(github.event.pull_request.labels.*.name, 'ci:full')"
    )
    assert required["if"] == f"${{{{ always() && ({draft_guard}) }}}}"
    assert not required.get("continue-on-error", False)
    reports = [step for step in required["steps"] if step.get("name") == "Report qualification cost"]
    assert len(reports) == 1 and reports[0]["continue-on-error"] is True
    assert all(
        not step.get("continue-on-error", False)
        for step in required["steps"] if step is not reports[0]
    )
    preflight = workflow["jobs"]["preflight"]
    assert not preflight.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in preflight["steps"])
    assert preflight.get("if") == draft_guard and "needs" not in preflight
    preflight_verdict = _named_step(required, "Require successful preflight")
    assert preflight_verdict["if"] == "${{ !cancelled() && needs.preflight.result != 'success' }}"
    assert "exit 1" in preflight_verdict["run"]
    for lane in required["needs"]:
        if lane not in {"preflight", "release-qualification"}:
            assert workflow["jobs"][lane]["needs"] == ["preflight"]

    # TASK-33621.27 review round 4: `!cancelled() &&` drops the implicit
    # `success()`, so a red lane does not skip the next lane's verdict and
    # every red lane is reported in one pass (run 38072845848 showed the UI
    # and P0 verdicts skipped behind the PR lane's).
    for lane, step_name in (
        ("pr-fast-lane", "Require successful PR fast lane"),
        ("pr-fast-lane-admission", "Require successful PR fast lane (admission-sensitive)"),
        ("pr-fast-lane-admission-2", "Require successful PR fast lane (admission-sensitive 2)"),
        ("pr-fast-lane-admission-3", "Require successful PR fast lane (admission-sensitive 3)"),
        ("pr-fast-lane-admission-4", "Require successful PR fast lane (admission-sensitive 4)"),
        ("pr-fast-lane-admission-5", "Require successful PR fast lane (admission-sensitive 5)"),
        ("plugins-recovery-ui", "Require successful managed plugin recovery UI"),
        ("dreams-boundary", "Require successful Dreams and Guardian boundary contracts"),
        ("dreams-tracking", "Require successful Dreams tracking tests and unlaned riders"),
        ("architecture-guards", "Require successful Architecture guard contracts"),
        ("pr-fast-lane-arch", "Require successful PR fast lane (architecture-review tests)"),
        ("recovered-suites", "Require successful PR lane (recovered suites)"),
        ("pr-fast-lane-mcp-workbench", "Require successful PR fast lane (MCP workbench)"),
        ("project-index-contract", "Require successful project index contracts"),
    ):
        verdict = _named_step(required, step_name)
        assert not verdict.get("continue-on-error", False)
        assert verdict["if"] == (
            f"${{{{ !cancelled() && ({LANES}) && needs.{lane}.result != 'success' }}}}"
        )
        assert f"needs.{lane}.result" in verdict["run"]
        assert "exit 1" in verdict["run"]
    for job_name in (
        "pr-fast-lane-admission",
        "pr-fast-lane-admission-2",
        "pr-fast-lane-admission-3",
        "pr-fast-lane-admission-4",
        "pr-fast-lane-admission-5",
        "plugins-recovery-ui",
        "dreams-boundary",
        "dreams-tracking",
        "architecture-guards",
        "pr-fast-lane-arch",
        "recovered-suites",
        "pr-fast-lane-mcp-workbench",
    ):
        job = workflow["jobs"][job_name]
        assert not job.get("continue-on-error", False)
        assert all(not step.get("continue-on-error", False) for step in job["steps"])

    # TASK-43400: UI_LANE_MODE=hybrid (and the nightly) runs the hybrid job in
    # the serial lane's place; each has its own verdict, under its job's `if`.
    hybrid = "(vars.UI_LANE_MODE == 'hybrid' || (github.event_name == 'workflow_dispatch' && inputs.nightly))"
    for name, job, condition in (
        ("Require successful UI fast lane", "ui-fast-lane", f"{UI_LANE} && !{hybrid}"),
        ("Require successful UI fast lane (hybrid)", "ui-fast-lane-hybrid", f"{UI_LANE} && {hybrid}"),
    ):
        ui_verdict = _named_step(required, name)
        assert not ui_verdict.get("continue-on-error", False)
        assert ui_verdict["if"] == (
            f"${{{{ !cancelled() && ({condition}) && needs.{job}.result != 'success' }}}}"
        )
        assert workflow["jobs"][job]["if"] == condition
        assert f"needs.{job}.result" in ui_verdict["run"]
        assert "exit 1" in ui_verdict["run"]

    # The UI lane is bounded the same way the fast lane is: serial jobs,
    # minimal install, its own timeout. TASK-32908 put it in its own job
    # precisely so it cannot eat pr-fast-lane's 30-minute budget; TASK-34353
    # split it into contiguous shards so the census fits that timeout. A
    # matrix job's `needs.<job>.result` is success only when every shard is.
    p0_verdict = _named_step(required, "Require successful Console P0 regression gate")
    assert not p0_verdict.get("continue-on-error", False)
    assert p0_verdict["if"] == (
        f"${{{{ !cancelled() && ({LANES}) && needs.console-p0-gate.result != 'success' }}}}"
    )
    assert "needs.console-p0-gate.result" in p0_verdict["run"]
    assert "exit 1" in p0_verdict["run"]
    p0 = workflow["jobs"]["console-p0-gate"]
    assert not p0.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in p0["steps"])

    _assert_ui_capacity(workflow)
    ui = workflow["jobs"]["ui-fast-lane"]
    assert ui["runs-on"] == PR_TEST_RUNNER
    assert list(ui["strategy"]["matrix"]) == ["shard"]
    # TASK-43400: 16 longer shards in one wave; each fits its cap at its
    # recorded worst (Tests/CI/test_ui_lane_durations.py pins the sum).
    # TASK-48340 (owner decision 2026-12-22): that cap is 55 min, not 45.
    assert ui["timeout-minutes"] <= 55
    assert not ui.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in ui["steps"])
    ui_commands = "\n".join(str(step.get("run", "")) for step in ui["steps"])
    assert ui_commands.count("pip install") == 1


#: Each exact-pinned PR Fast Lane step: (job, step, targets, test limit).
EXACT_STEPS = {
    "sandboxed": ("pr-fast-lane", "Run fast PR contract", FAST_LANE_TARGETS, 180),
    "admission-sensitive": (
        "pr-fast-lane-admission",
        "Run admission-sensitive suites",
        ADMISSION_TARGETS,
        300,
    ),
    "admission-sensitive 2": (
        "pr-fast-lane-admission-2",
        "Run admission-sensitive suites 2",
        ADMISSION_2_TARGETS,
        300,
    ),
    "admission-sensitive 3": (
        "pr-fast-lane-admission-3",
        "Run admission-sensitive suites 3",
        ADMISSION_3_TARGETS,
        300,
    ),
    "admission-sensitive 4": (
        "pr-fast-lane-admission-4",
        "Run admission-sensitive suites 4",
        ADMISSION_4_TARGETS,
        300,
    ),
    "admission-sensitive 5": (
        "pr-fast-lane-admission-5",
        "Run admission-sensitive suites 5",
        ADMISSION_5_TARGETS,
        300,
    ),
}

PROJECT_INDEX_TARGETS = (
    "Tests/DB/test_project_semantic_schema.py",
    "Tests/Workspaces/test_project_semantic_settings.py",
    "Tests/Workspaces/test_project_index_allocation.py::test_group_semantic_peer_qualifies_keyword_target_before_native_open",
    "Tests/Workspaces/test_project_index_allocation.py::test_retained_generation_after_revoke_qualifies_peer_and_closes_probes",
    "Tests/Workspaces/test_project_index_allocation.py::test_pure_keyword_group_uses_keyword_allowance",
    "Tests/Workspaces/test_project_semantic_generations.py::test_unknown_registry_retirement_roots_model_and_native_owners",
    "Tests/Workspaces/test_project_semantic_generations.py::test_model_free_local_batch128_tail_and_native32_commits[normal]",
    "Tests/RAG/test_project_projection_scope.py::test_project_missing_local_package_is_setup_required",
    "Tests/RAG/test_project_projection_scope.py::test_selected_keyless_compatible_endpoint_and_default_key_requirement",
    "Tests/Workspaces/test_project_semantic_search.py::test_incompatible_ready_artifact_skips_query_model",
    "Tests/Agents/test_project_index_tool.py::test_scan_to_public_search_casefolded_prefix",
    "Tests/Workspaces/test_project_semantic_search.py::test_service_search_fuses_synonym_hit_then_live_validates[disable]",
    "Tests/Workspaces/test_project_semantic_search.py::test_service_search_fuses_synonym_hit_then_live_validates[reconfigure]",
    "Tests/RAG/test_project_projection_scope.py::test_peer_pending_close_does_not_poison_admitted_carrier_retirement",
    "Tests/RAG/test_embeddings_lib_logging.py::test_openai_redirect_respects_project_destination_without_changing_library",
    "Tests/RAG/test_project_projection_scope.py::test_nested_pending_close_keeps_actual_shared_operation_and_keyword",
    "Tests/UI/test_project_semantic_consent.py::test_stage_without_disclosure_preserves_keyword_and_cancel_makes_no_provider_call",
)


def test_project_index_required_lane_has_real_pinned_sqlite_and_bounded_targets() -> None:
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["project-index-contract"]
    assert job["needs"] == ["preflight"]
    assert job["name"] == "Project index contracts"
    assert job["runs-on"] == "windows-latest"
    assert job["steps"][0]["run"] == "git config --global core.longpaths true"
    assert job["steps"][1]["uses"] == "actions/checkout@v4"
    assert job["timeout-minutes"] == 20
    assert job["if"] == LANES
    setup = next(step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5")
    assert setup["with"]["python-version"] == "3.12.10"
    install = _named_step(job, "Install project index contract dependencies")["run"]
    assert shlex.split(install) == [
        "python", "-m", "pip", "install", "-e", ".",
        "pytest", "pytest-asyncio", "pytest-timeout", "packaging",
    ]
    runtime = _named_step(job, "Qualify actual SQLite runtime")["run"]
    assert "sqlite_source_id()" in runtime and "PRAGMA compile_options" in runtime
    assert "from tldw_chatbook.DB.project_index_allocation import _SOURCE_ID" in runtime
    assert "3.49.1" in runtime
    run = _named_step(job, "Run project index contracts")["run"]
    assert shlex.split(run) == (
        ["pytest", *PROJECT_INDEX_TARGETS, "--timeout=180", "--tb=short"]
    )
    census = (PROJECT_ROOT / "scripts/ui_pr_gate_census.txt").read_text(encoding="utf-8")
    assert PROJECT_INDEX_TARGETS[-1] not in census.splitlines()
    assert not job.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in job["steps"])



def _assert_exact_step(workflow: dict, which: str) -> None:
    job, name, targets, limit = EXACT_STEPS[which]
    run = _named_step(workflow["jobs"][job], name)["run"]
    assert tuple(shlex.split(run.replace("\\\n", " "), comments=True)) == (
        "pytest",
        *targets,
        f"--timeout={limit}",
        "--tb=short",
    )


def _assert_fast_lane_invocation(workflow: dict) -> None:
    _assert_exact_step(workflow, "sandboxed")


def _assert_admission_invocation(workflow: dict) -> None:
    _assert_exact_step(workflow, "admission-sensitive")


def _assert_plugin_recovery_ui(workflow: dict) -> None:
    job = workflow["jobs"].get("plugins-recovery-ui")
    assert job is not None, "native plugin recovery UI has no qualified PR lane"
    assert job["runs-on"] == "macos-latest"
    assert job["if"] == LANES
    assert job["needs"] == ["preflight"]
    # Owner decision 2026-11-26: 25 min for the native hook and MCP event step.
    assert job["timeout-minutes"] == 25
    assert not job.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in job["steps"])
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    assert _named_step(job, "Install fast-lane dependencies")["run"] == _named_step(
        workflow["jobs"]["ui-fast-lane"], "Install fast-lane dependencies"
    )["run"]
    execution = _named_step(job, "Run managed plugin recovery UI journeys")
    assert "if" not in execution
    run = execution["run"]
    assert tuple(shlex.split(run.replace("\\\n", " "), comments=True)) == (
        "pytest",
        *PLUGIN_RECOVERY_UI_TARGETS,
        "--timeout=300",
        "--tb=short",
        "--junitxml=plugin-recovery-ui.xml",
    )
    report = _named_step(job, "Require both managed plugin recovery journeys to execute")
    assert report["shell"] == "python"
    assert "if" not in report
    assert "plugin-recovery-ui.xml" in report["run"]
    native = _named_step(job, "Run managed native hook and MCP event suites")
    assert "if" not in native
    assert tuple(shlex.split(native["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *NATIVE_HOOK_EVENT_TARGETS,
        "--timeout=300",
        "--tb=short",
        "--junitxml=native-hook-events.xml",
    )
    native_report = _named_step(
        job, "Require the managed native hook and MCP event suites to execute"
    )
    assert native_report["shell"] == "python"
    assert "if" not in native_report
    assert "native-hook-events.xml" in native_report["run"]
    dispatch = _named_step(job, "Run the Console dispatch recovery suites")
    assert "if" not in dispatch
    assert tuple(shlex.split(dispatch["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *DISPATCH_RECOVERY_TARGETS,
        "--timeout=300",
        "--tb=short",
        "--junitxml=dispatch-recovery.xml",
    )
    dispatch_report = _named_step(
        job, "Require the Console dispatch recovery suites to execute"
    )
    assert dispatch_report["shell"] == "python"
    assert "if" not in dispatch_report
    assert "dispatch-recovery.xml" in dispatch_report["run"]
    for target in NATIVE_HOOK_EVENT_TARGETS:
        # Their native_console fixture calls require_managed_runtime(): Darwin only.
        source = (PROJECT_ROOT / target).read_text(encoding="utf-8")
        assert "native_console" in source, target
    required = workflow["jobs"]["derived-artifacts"]
    assert "plugins-recovery-ui" in required["needs"]
    verdict = _named_step(required, "Require successful managed plugin recovery UI")
    assert verdict["if"] == (
        f"${{{{ !cancelled() && ({LANES}) && needs.plugins-recovery-ui.result != 'success' }}}}"
    )
    assert "exit 1" in verdict["run"]
    tree = ast.parse(
        (PROJECT_ROOT / "Tests/UI/test_plugins_browse.py").read_text(encoding="utf-8")
    )
    for target in PLUGIN_RECOVERY_UI_TARGETS:
        name = target.split("::", 1)[1]
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == name
        )
        assert "platform_support.managed_runtime" in {
            ast.unparse(decorator) for decorator in function.decorator_list
        }


def test_managed_plugin_recovery_ui_runs_on_qualified_required_macos_lane() -> None:
    _assert_plugin_recovery_ui(_workflow("derived-artifacts.yml"))


@pytest.mark.parametrize(
    ("results", "accepted"),
    [
        (("", ""), True),
        ((), False),
        (("",), False),
        (("", "", ""), False),
        (("", "<skipped/>"), False),
        (("", "<failure/>"), False),
        (("", "<error/>"), False),
    ],
)
def test_managed_plugin_recovery_ui_report_requires_two_executed_passes(
    tmp_path, monkeypatch, results, accepted
) -> None:
    job = _workflow("derived-artifacts.yml")["jobs"]["plugins-recovery-ui"]
    source = _named_step(job, "Require both managed plugin recovery journeys to execute")[
        "run"
    ]
    cases = "".join(
        f'<testcase name="case-{index}">{result}</testcase>'
        for index, result in enumerate(results)
    )
    (tmp_path / "plugin-recovery-ui.xml").write_text(
        f"<testsuite>{cases}</testsuite>", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    if accepted:
        exec(compile(source, "plugin-recovery-ui-report", "exec"), {})
    else:
        with pytest.raises(AssertionError):
            exec(compile(source, "plugin-recovery-ui-report", "exec"), {})


@pytest.mark.parametrize(
    ("results", "accepted"),
    [
        ((("hook", ""), ("mcp", "")), True),
        ((), False),
        ((("hook", ""),), False),
        ((("hook", ""), ("mcp", "<skipped/>")), False),
        ((("hook", "<failure/>"), ("mcp", "")), False),
        ((("hook", ""), ("mcp", "<error/>")), False),
    ],
)
def test_managed_native_hook_events_report_requires_both_suites_executed(
    tmp_path, monkeypatch, results, accepted
) -> None:
    job = _workflow("derived-artifacts.yml")["jobs"]["plugins-recovery-ui"]
    source = _named_step(
        job, "Require the managed native hook and MCP event suites to execute"
    )["run"]
    modules = {
        "hook": "test_native_plugin_hook_preparation",
        "mcp": "test_native_v2_mcp_events",
    }
    cases = "".join(
        f'<testcase classname="Tests.Chat.{modules[suite]}" name="case-{index}">'
        f"{result}</testcase>"
        for index, (suite, result) in enumerate(results)
    )
    (tmp_path / "native-hook-events.xml").write_text(
        f"<testsuite>{cases}</testsuite>", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    if accepted:
        exec(compile(source, "native-hook-events-report", "exec"), {})
    else:
        with pytest.raises(AssertionError):
            exec(compile(source, "native-hook-events-report", "exec"), {})


@pytest.mark.parametrize(
    ("results", "accepted"),
    [
        ((("a", ""), ("b", ""), ("c", ""), ("d", ""), ("e", ""), ("f", "")), True),
        ((), False),
        ((("a", ""), ("b", "")), False),
        ((("a", ""), ("b", ""), ("c", ""), ("d", ""), ("e", "")), False),
        ((("a", ""), ("b", ""), ("c", "<skipped/>"), ("d", ""), ("e", ""), ("f", "")), False),
        ((("a", "<failure/>"), ("b", ""), ("c", ""), ("d", ""), ("e", ""), ("f", "")), False),
        ((("a", ""), ("b", "<error/>"), ("c", ""), ("d", ""), ("e", ""), ("f", "")), False),
    ],
)
def test_dispatch_recovery_report_requires_all_six_files_executed(
    tmp_path, monkeypatch, results, accepted
) -> None:
    """TASK-33621.236: a file that did not run, or a skipped case, fails the job."""
    job = _workflow("derived-artifacts.yml")["jobs"]["plugins-recovery-ui"]
    source = _named_step(
        job, "Require the Console dispatch recovery suites to execute"
    )["run"]
    modules = {
        "a": "test_console_dispatch_recovery",
        "b": "test_console_dispatch_recovery_relaunch",
        "c": "test_console_dispatch_recovery_fix_round1",
        "d": "test_console_dispatch_recovery_fix_round2",
        "e": "test_console_dispatch_recovery_fix_round3",
        "f": "test_console_dispatch_recovery_fix_round4",
    }
    cases = "".join(
        f'<testcase classname="Tests.Chat.{modules[suite]}" name="case-{index}">'
        f"{result}</testcase>"
        for index, (suite, result) in enumerate(results)
    )
    (tmp_path / "dispatch-recovery.xml").write_text(
        f"<testsuite>{cases}</testsuite>", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    if accepted:
        exec(compile(source, "dispatch-recovery-report", "exec"), {})
    else:
        with pytest.raises(AssertionError):
            exec(compile(source, "dispatch-recovery-report", "exec"), {})


@pytest.mark.parametrize(
    "mutation", ["linux", "missing-target", "dropped-prerequisite", "partial-verdict"]
)
def test_managed_plugin_recovery_ui_rejects_lost_platform_or_required_evidence(
    mutation: str,
) -> None:
    workflow = _workflow("derived-artifacts.yml")
    _assert_plugin_recovery_ui(workflow)
    job = workflow["jobs"]["plugins-recovery-ui"]
    if mutation == "linux":
        job["runs-on"] = PR_TEST_RUNNER
    elif mutation == "missing-target":
        step = _named_step(job, "Run managed plugin recovery UI journeys")
        step["run"] = step["run"].replace(PLUGIN_RECOVERY_UI_TARGETS[1], "", 1)
    elif mutation == "dropped-prerequisite":
        workflow["jobs"]["derived-artifacts"]["needs"].remove("plugins-recovery-ui")
    else:
        verdict = _named_step(
            workflow["jobs"]["derived-artifacts"],
            "Require successful managed plugin recovery UI",
        )
        verdict["if"] = verdict["if"].replace("!= 'success'", "== 'failure'")
    with pytest.raises(AssertionError):
        _assert_plugin_recovery_ui(workflow)


def test_heavy_tests_run_only_on_main_push_or_manual_dispatch() -> None:
    """Keep comprehensive test fan-out off pull-request and schedule events."""
    workflow = _workflow("test.yml")
    triggers = _triggers(workflow)

    assert set(triggers) == {"workflow_call", "workflow_dispatch"}
    assert set(workflow["jobs"]) == HEAVY_JOB_KEYS
    assert workflow["jobs"]["backup-platform-windows"]["if"] == (
        "github.event_name == 'workflow_dispatch' && inputs.backup_platform_only == true"
    )
    assert workflow["permissions"] == {"contents": "read"}
    assert "createComment" not in (WORKFLOW_ROOT / "test.yml").read_text()


def test_dedicated_nightly_owns_exact_schedule_and_full_tree_matrix() -> None:
    """Pin dedicated nightly ownership, cadence, matrix, and tested commit."""
    workflow = _workflow("nightly-deep.yml")
    triggers = _triggers(workflow)

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "30 8 * * *"}]
    assert set(workflow["jobs"]) == {"resolve-dev-sha", "nightly-deep"}

    resolver = workflow["jobs"]["resolve-dev-sha"]
    assert resolver["outputs"] == {"sha": "${{ steps.resolve.outputs.sha }}"}
    resolver_checkout = next(
        step for step in resolver["steps"] if step.get("uses") == "actions/checkout@v4"
    )
    assert resolver_checkout["with"] == {"ref": "dev"}
    resolve = _named_step(resolver, "Resolve one dev commit for every matrix leg")
    assert resolve["id"] == "resolve"
    assert "git rev-parse HEAD" in resolve["run"]
    assert "GITHUB_OUTPUT" in resolve["run"]

    nightly = workflow["jobs"]["nightly-deep"]
    assert nightly["needs"] == ["resolve-dev-sha"]
    assert nightly["strategy"]["matrix"]["include"] == [
        {"os": "ubuntu-latest", "python-version": "3.12", "io-encoding": "utf-8"},
        {"os": "ubuntu-latest", "python-version": "3.13", "io-encoding": "utf-8"},
        {"os": "macos-latest", "python-version": "3.12", "io-encoding": "utf-8"},
        {"os": "windows-latest", "python-version": "3.12", "io-encoding": "cp1252"},
    ]
    checkout = next(
        step for step in nightly["steps"] if step.get("uses") == "actions/checkout@v4"
    )
    assert checkout["with"] == {
        "ref": "${{ needs.resolve-dev-sha.outputs.sha }}",
        "fetch-depth": 0,
    }
    record = _named_step(nightly, "Record tested dev commit")
    assert "needs.resolve-dev-sha.outputs.sha" in record["run"]
    assert "GITHUB_STEP_SUMMARY" in record["run"]
    run = _named_step(
        nightly, "Run deep suite (serial, thorough, slow tiers, cache-off)"
    )
    assert "pytest ./Tests/" in run["run"]
    assert "--run-slow" in run["run"]
    assert "-n auto" not in run["run"]


@pytest.mark.parametrize(
    ("job_name", "display_name", "test_step"),
    [
        ("pr-fast-lane", "PR Fast Lane", "Run fast PR contract"),
        (
            "pr-fast-lane-admission",
            "PR Fast Lane (admission-sensitive)",
            "Run admission-sensitive suites",
        ),
        # TASK-35575: the second admission-sensitive job, shaped the same.
        (
            "pr-fast-lane-admission-2",
            "PR Fast Lane (admission-sensitive 2)",
            "Run admission-sensitive suites 2",
        ),
        # Roleplay frame B2b (owner decision 2026-10-31): the third, shaped the same.
        (
            "pr-fast-lane-admission-3",
            "PR Fast Lane (admission-sensitive 3)",
            "Run admission-sensitive suites 3",
        ),
        # Follow-ups burn-down lanes (owner decision 2026-11-18): the fourth.
        (
            "pr-fast-lane-admission-4",
            "PR Fast Lane (admission-sensitive 4)",
            "Run admission-sensitive suites 4",
        ),
        # Roleplay frame B3 (owner decision O5, 2026-11-29): the fifth.
        (
            "pr-fast-lane-admission-5",
            "PR Fast Lane (admission-sensitive 5)",
            "Run admission-sensitive suites 5",
        ),
    ],
)
def test_fast_lane_is_one_serial_minimal_python_312_job(
    job_name: str, display_name: str, test_step: str
) -> None:
    """Keep each half of the fast lane serial, bounded, and minimally provisioned.

    Args:
        job_name: The workflow job key.
        display_name: Its check name.
        test_step: Its one pytest step.
    """
    fast = _workflow("derived-artifacts.yml")["jobs"][job_name]

    assert fast["name"] == display_name
    assert fast["if"] == LANES
    assert fast["runs-on"] == PR_TEST_RUNNER
    # Roleplay frame B1 (TASK-33910.2): owner decision 2026-10-09, "Raise
    # timeout to 35 (Rec.)" -- 30 -> 35 to fit B1's mounted Roleplay suites in
    # the admission-sensitive step (worst case measured 28m20s). TASK-34916
    # split the two pytest invocations into two jobs instead of raising it
    # again: over 90 PR runs the halves replay at max 20.8 and 20.1 min.
    # TASK-35575 (owner decision, 2026-10-19) split the admission-sensitive
    # half in two the same way when Phase 9 took it to 29.8 min.
    assert fast["timeout-minutes"] == 35
    assert "strategy" not in fast
    # checkout, setup-python, install, one pytest step. TASK-32873 keeps the
    # admission-sensitive suites in their own pytest invocation (their
    # keep_bootstrap_profile enrollment poisons sandboxed suites sharing a
    # process); TASK-34916 moved that invocation to its own job.
    # TASK-37270 adds bounded UAT, report validation, negative control, and artifacts to
    # the existing second job; the original serial invocation stays in place.
    # The sandboxed lane also provisions Node for its executable CI contracts.
    expected_steps = {"pr-fast-lane-admission-2": 8, "pr-fast-lane": 5}
    assert len(fast["steps"]) == expected_steps.get(job_name, 4)
    assert fast["steps"][-1]["name"] == test_step
    assert "if" not in fast["steps"][-1]

    setup = next(
        step for step in fast["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"

    install = _named_step(fast, "Install fast-lane dependencies")["run"]
    assert shlex.split(install) == [
        "python",
        "-m",
        "pip",
        "install",
        "-e",
        ".",
        "pytest",
        "pytest-asyncio",
        "pytest-timeout",
        "packaging",
        "aiohttp-jinja2",
    ]
    assert "requirements-test.txt" not in install
    assert ".[" not in install
    all_commands = "\n".join(str(step.get("run", "")) for step in fast["steps"])
    assert all_commands.count("pip install") == 1


def test_console_p0_gate_runs_five_serial_minimal_python_312_profiles() -> None:
    """TASK-40724: each unchanged invocation has its own bounded runner.

    TASK-42533: the admission-sensitive invocation ran 27-34 of its 35 min,
    so its tail is a fourth profile with the same flags. TASK-43740: the
    traced profile is the fifth.
    """
    p0 = _workflow("derived-artifacts.yml")["jobs"]["console-p0-gate"]

    assert p0["name"] == "Console P0 regression gate (${{ matrix.profile }})"
    assert p0["if"] == LANES
    assert p0["runs-on"] == PR_TEST_RUNNER
    assert p0["timeout-minutes"] == 35
    # checkout, setup-python, install, sandboxed, restore, traced,
    # admission-sensitive, admission-sensitive 2.
    # TASK-34986 moved PR2921's two Dreams/Guardian steps to dreams-boundary
    # (with them this job measured max 18.7 min of 20 over 76 PR runs).
    # TASK-43740: the traced profile's step follows the restore one.
    assert len(p0["steps"]) == 8
    assert [step.get("name") for step in p0["steps"][-5:]] == [
        "Run the sandboxed Console P0 regression tests",
        "Run the restore Console P0 regression tests",
        "Run the traced Console P0 regression tests",
        "Run the admission-sensitive Console P0 regression tests",
        "Run the admission-sensitive 2 Console P0 regression tests",
    ]
    assert p0["strategy"] == {
        "fail-fast": False,
        "matrix": {
            "profile": [
                "sandboxed",
                "restore",
                "traced",
                "admission-sensitive",
                "admission-sensitive 2",
            ]
        },
    }
    setup = next(
        step for step in p0["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    install = _named_step(p0, "Install fast-lane dependencies")["run"]
    # TASK-42028: the agent-call thinking file imports a hypothesis test module.
    assert shlex.split(install) == [
        "python",
        "-m",
        "pip",
        "install",
        "-e",
        ".",
        "pytest",
        "pytest-asyncio",
        "pytest-timeout",
        "packaging",
        "aiohttp-jinja2",
        "hypothesis",
    ]
    commands = "\n".join(str(step.get("run", "")) for step in p0["steps"])
    assert commands.count("pip install") == 1
    assert "-n auto" not in commands and "--dist" not in commands
    sandboxed = _named_step(p0, "Run the sandboxed Console P0 regression tests")
    admission = _named_step(
        p0, "Run the admission-sensitive Console P0 regression tests"
    )
    admission_2 = _named_step(
        p0, "Run the admission-sensitive 2 Console P0 regression tests"
    )
    # One red step must not hide the other; a cancelled run stops (round 4).
    assert sandboxed["if"] == "${{ !cancelled() && matrix.profile == 'sandboxed' }}"
    assert admission["if"] == "${{ !cancelled() && matrix.profile == 'admission-sensitive' }}"
    assert admission_2["if"] == (
        "${{ !cancelled() && matrix.profile == 'admission-sensitive 2' }}"
    )
    for step, timeout in (
        (sandboxed, "--timeout=180"),
        (admission, "--timeout=300"),
        (admission_2, "--timeout=300"),
    ):
        tokens = shlex.split(step["run"].replace("\\\n", " "), comments=True)
        assert tokens[0] == "pytest"
        assert tokens[-2:] == [timeout, "--tb=short"]
        assert _pytest_targets(step["run"]), step["name"]
    # P0 targets live here, not in pr-fast-lane (whose budget they broke).
    fast_targets = {
        target
        for job, name, _, _ in (
            EXACT_STEPS["admission-sensitive"],
            EXACT_STEPS["admission-sensitive 2"],
            EXACT_STEPS["admission-sensitive 3"],
            EXACT_STEPS["admission-sensitive 4"],
            EXACT_STEPS["admission-sensitive 5"],
        )
        for target in _pytest_targets(
            _named_step(_workflow("derived-artifacts.yml")["jobs"][job], name)["run"]
        )
    }
    assert not fast_targets & set(_pytest_targets(admission["run"]))
    assert not fast_targets & set(_pytest_targets(admission_2["run"]))
    assert not set(_pytest_targets(admission["run"])) & set(
        _pytest_targets(admission_2["run"])
    )


def test_architecture_review_lane_is_one_serial_minimal_python_312_job() -> None:
    """The architecture-review tests run in their own bounded job, once."""
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["pr-fast-lane-arch"]

    assert job["name"] == "PR Fast Lane (architecture-review tests)"
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    assert job["timeout-minutes"] == 20
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    assert shlex.split(install) == shlex.split(
        _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
    )
    step = _named_step(job, "Run the architecture-review tests")
    assert "if" not in step
    assert _pytest_targets(step["run"]) == ARCH_REVIEW_TARGETS
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *ARCH_REVIEW_TARGETS,
        "--timeout=180",
        "--tb=short",
    )
    assert not set(ARCH_REVIEW_TARGETS) & set(FAST_LANE_TARGETS)


def test_mcp_workbench_lane_is_one_serial_minimal_python_312_job() -> None:
    """Owner decision (2026-11-28, TASK-38716): the MCP workbench files' own job.

    They were 31% of pr-fast-lane's test time, and that job was being
    cancelled at its 35-minute cap (11 of 86 jobs from 2026-11-26). Same
    targets, order and flags they had there, one invocation, the PR Fast
    Lane's install line, and in no other lane.
    """
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["pr-fast-lane-mcp-workbench"]

    assert job["name"] == "PR Fast Lane (MCP workbench)"
    assert job["needs"] == ["preflight"]
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    # About 13 of 20 min at the slowest of 81 measured runner speeds (setup and
    # collection 1.5 min, 605 s of tests times 1.12).
    assert job["timeout-minutes"] == 20
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    assert shlex.split(install) == shlex.split(
        _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
    )
    step = _named_step(job, "Run the MCP workbench tests")
    assert "if" not in step
    assert _pytest_targets(step["run"]) == MCP_WORKBENCH_TARGETS
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *MCP_WORKBENCH_TARGETS,
        "--timeout=180",
        "--tb=short",
    )
    # Moved, not copied: pr-fast-lane no longer runs them.
    assert not set(MCP_WORKBENCH_TARGETS) & set(FAST_LANE_TARGETS)
    fast_run = _named_step(workflow["jobs"]["pr-fast-lane"], "Run fast PR contract")["run"]
    assert not set(MCP_WORKBENCH_TARGETS) & set(_pytest_targets(fast_run))


def test_recovered_suites_lane_is_one_serial_guarded_minimal_python_312_job() -> None:
    """Owner decision (2026-11-06): the recovered suites' own bounded job.

    One invocation under --storage-lease-guard, sandboxed suites before the
    bootstrap_profile ones (bar a sandboxed suite that reads no config
    in-process), and each file in no other PR-lane step.
    """
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["recovered-suites"]

    assert job["name"] == "PR lane (recovered suites)"
    assert job["needs"] == ["preflight"]
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    # Owner decision (2026-11-19): raised from 20 (runs took 16.5-19 min of pytest).
    # Owner decision (2026-11-28, TASK-42413): raised from 30. Round 27's twelve
    # targets took the list from 2,024 to 2,274 tests; on that list the slowest
    # of 89 measured runner speeds needs 33.7 min. 40 stays under the 45-minute
    # busy-job deadline of the self-hosted runner controller (ADR-359).
    assert job["timeout-minutes"] == 40
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    # TASK-42545 (2026-11-26): the installed-restore validation file imports
    # test_restore_plan's module-level hypothesis (through test_publication_crashes).
    assert shlex.split(install) == [
        *shlex.split(
            _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
        ),
        "hypothesis",
    ]
    step = _named_step(job, "Run the recovered suites")
    assert "if" not in step
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *RECOVERED_SUITES_TARGETS,
        *(f"--deselect={node}" for node in RECOVERED_SUITES_DESELECTED),
        "--storage-lease-guard",
        "--timeout=180",
        "--tb=short",
    )
    assert len(set(RECOVERED_SUITES_TARGETS)) == len(RECOVERED_SUITES_TARGETS)
    for target in RECOVERED_SUITES_TARGETS:
        assert (PROJECT_ROOT / target.split("::", 1)[0]).is_file()
    # A whole file here runs in no other step; a node id here is not listed
    # by another step, nor is its file listed there whole. Node ids compare
    # without a parametrize suffix, so one case listed elsewhere is caught.
    def test_id(target: str) -> str:
        return target.split("[", 1)[0]

    files = {target for target in RECOVERED_SUITES_TARGETS if "::" not in target}
    nodes = {test_id(target) for target in RECOVERED_SUITES_TARGETS if "::" in target}
    node_files = {node.split("::", 1)[0] for node in nodes}
    others = [
        f"{key}: {candidate['name']}"
        for key, other in workflow["jobs"].items()
        if key != "recovered-suites"
        for candidate in other.get("steps", ())
        for targets in [set(_pytest_targets(str(candidate.get("run", ""))))]
        if files & {target.split("::", 1)[0] for target in targets}
        or nodes & {test_id(target) for target in targets}
        or node_files & targets
    ]
    assert others == []


def test_backup_owner_suites_run_on_dev_pushes_only_and_are_never_required() -> None:
    """TASK-40307 (owner decision 2026-11-12, "Push-to-dev job only").

    The Backup_Recovery owner suites run whole on each push to dev and on no
    pull request, like library-shell-dev; a red run never reaches the
    required aggregate. The fast-lane install plus hypothesis and
    pytest-xdist, four workers, a step budget inside the job's cap, and no
    file listed whole by another step.
    """
    workflow = _workflow("derived-artifacts.yml")
    jobs = workflow["jobs"]
    job = jobs["backup-owner-suites-dev"]

    assert job["name"] == "Backup_Recovery owner suites (push to dev)"
    assert job["needs"] == ["preflight"]
    assert job["if"] == DEV_PUSH == jobs["library-shell-dev"]["if"]
    required = jobs["derived-artifacts"]
    assert "backup-owner-suites-dev" not in required["needs"]
    assert not any(
        "backup-owner-suites-dev" in str(step.get("if", "")) + str(step.get("run", ""))
        for step in required["steps"]
    )
    assert not job.get("continue-on-error", False)
    assert job["runs-on"] == "ubuntu-latest"
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    fast = _named_step(jobs["pr-fast-lane"], "Install fast-lane dependencies")
    assert shlex.split(install) == [*shlex.split(fast["run"]), "hypothesis", "pytest-xdist"]
    step = _named_step(job, "Run the Backup_Recovery owner suites")
    assert "if" not in step
    assert 0 < step["timeout-minutes"] < job["timeout-minutes"]
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *BACKUP_OWNER_SUITE_TARGETS,
        *(f"--deselect={node}" for node in BACKUP_OWNER_SUITES_DESELECTED),
        "-n",
        "4",
        "--timeout=300",
        "--tb=short",
    )
    assert len(set(BACKUP_OWNER_SUITE_TARGETS)) == len(BACKUP_OWNER_SUITE_TARGETS)
    for target in BACKUP_OWNER_SUITE_TARGETS:
        assert "::" not in target and (PROJECT_ROOT / target).is_file()
    binding = _named_step(
        jobs["backup-recovery-binding-dev"],
        "Run the Backup_Recovery recovery and first-binding suites",
    )
    for node in BACKUP_OWNER_SUITES_DESELECTED:
        assert node.split("::", 1)[0] in BACKUP_OWNER_SUITE_TARGETS
        # Deselected here only because the binding job runs it.
        assert node in _pytest_targets(binding["run"])
    # No other step lists one of these files whole; single nodes may run on
    # PRs elsewhere.
    others = [
        f"{key}: {candidate['name']}"
        for key, other in jobs.items()
        if key != "backup-owner-suites-dev"
        for candidate in other.get("steps", ())
        if set(BACKUP_OWNER_SUITE_TARGETS)
        & set(_pytest_targets(str(candidate.get("run", ""))))
    ]
    assert others == []
    # Single nodes of these files guard PRs from architecture-guards: the
    # detached layout's actor-pack check and the restore journal's pins.
    for node in (
        "Tests/Backup_Recovery/test_detached_layout.py::"
        "test_actor_pack_persona_images_are_validated_in_a_detached_source",
        "Tests/Backup_Recovery/test_publication_crashes.py::"
        "test_append_and_flush_handle_each_record_once",
        "Tests/Backup_Recovery/test_publication_crashes.py::"
        "test_cached_journal_history_still_refuses_changed_records",
    ):
        assert node in ARCHITECTURE_GUARD_TARGETS


def test_backup_binding_suites_run_on_dev_pushes_only_and_are_never_required() -> None:
    """TASK-42154 AC#5 (coordinator decision 2026-11-21).

    The recovery, first-binding and legacy roundtrip files run whole in their
    own push-to-dev job, set up like backup-owner-suites-dev: the same trigger
    and flags, never on a pull request and never in the aggregate. No other
    step lists one of these files whole. Its install is the owner-suite line
    plus what two of its files need: setuptools and build for the first-binding
    fixture's wheel, chromadb for the native projection test (the job's first
    dev run, 2026-11-22, failed without them).
    """
    workflow = _workflow("derived-artifacts.yml")
    jobs = workflow["jobs"]
    job = jobs["backup-recovery-binding-dev"]
    owner = jobs["backup-owner-suites-dev"]

    assert job["name"] == (
        "Backup_Recovery recovery and first-binding suites (push to dev)"
    )
    assert job["needs"] == ["preflight"]
    assert job["if"] == DEV_PUSH == owner["if"]
    required = jobs["derived-artifacts"]
    assert "backup-recovery-binding-dev" not in required["needs"]
    assert not any(
        "backup-recovery-binding-dev"
        in str(step.get("if", "")) + str(step.get("run", ""))
        for step in required["steps"]
    )
    assert not job.get("continue-on-error", False)
    assert job["runs-on"] == owner["runs-on"] == "ubuntu-latest"
    assert all(not step.get("continue-on-error", False) for step in job["steps"])
    assert "strategy" not in job
    assert len(job["steps"]) == 6
    assert job["steps"][:2] == owner["steps"][:2]
    assert shlex.split(_named_step(job, "Install fast-lane dependencies")["run"]) == [
        *shlex.split(_named_step(owner, "Install fast-lane dependencies")["run"]),
        "setuptools>=77",
        "build",
        "chromadb==1.5.8",
    ]
    step = _named_step(
        job, "Run the Backup_Recovery recovery and first-binding suites"
    )
    assert "if" not in step
    assert 0 < step["timeout-minutes"] < job["timeout-minutes"]
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *BACKUP_BINDING_SUITE_TARGETS,
        *BACKUP_OWNER_SUITES_DESELECTED,
        "-n",
        "4",
        "--timeout=300",
        "--tb=short",
    )
    # TASK-46110: the helper's installed-wheel audit, serial (one wheel build).
    audit = _named_step(job, "Run the private SQLite helper distribution audit")
    assert audit["if"] == "${{ !cancelled() }}"
    assert 0 < audit["timeout-minutes"] < job["timeout-minutes"]
    assert shlex.split(audit["run"].replace("\\\n", " "), comments=True) == [
        "pytest",
        "Tests/Packaging/test_private_sqlite_helper_distribution.py",
        "--timeout=300",
        "--tb=short",
    ]
    # TASK-33621.173: the slow 1000-send test, alone, last.
    slow = _named_step(job, "Run the slow Console durable-turn cleanup test")
    assert job["steps"][-1] is slow
    # A red first step must not skip it (round 30 review round 2).
    assert slow["if"] == "${{ !cancelled() }}"
    assert 0 < slow["timeout-minutes"] < job["timeout-minutes"]
    assert tuple(shlex.split(slow["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        DURABLE_SLOW_NODE,
        "--run-slow",
        "--tb=short",
    )
    assert len(set(BACKUP_BINDING_SUITE_TARGETS)) == len(BACKUP_BINDING_SUITE_TARGETS)
    for target in BACKUP_BINDING_SUITE_TARGETS:
        assert "::" not in target and (PROJECT_ROOT / target).is_file()
    others = [
        f"{key}: {candidate['name']}"
        for key, other in jobs.items()
        if key != "backup-recovery-binding-dev"
        for candidate in other.get("steps", ())
        if set(BACKUP_BINDING_SUITE_TARGETS)
        & set(_pytest_targets(str(candidate.get("run", ""))))
    ]
    assert others == []


def test_dreams_tracking_lane_is_one_serial_minimal_python_312_job() -> None:
    """TASK-34929: the Dreams tracking tests run, whole, on every pull request.

    Its own job, so no existing lane moves toward its cap (6m50s on its first
    run, 38588725796); not path-filtered, so a change outside Dreams (egress,
    Scheduling, Notifications) that breaks the file is caught too.
    """
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["dreams-tracking"]

    assert job["name"] == "Dreams tracking tests and unlaned riders"
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    # TASK-42719 (owner decision 2026-11-28): raised from 20; the slowest hosted
    # runner needed about 21 min of the same tests.
    assert job["timeout-minutes"] == 30
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    # TASK-34100.2 (2026-11-24): a rider imports hypothesis at module level.
    assert shlex.split(install) == [
        *shlex.split(
            _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
        ),
        "hypothesis",
    ]
    step = _named_step(job, "Run the Dreams tracking tests and unlaned riders")
    assert "if" not in step
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        DREAMS_TRACKING_TARGET,
        *DREAMS_TRACKING_RIDERS,
        "--timeout=180",
        "--tb=short",
    )
    # Each runs once: no other PR-lane step lists one of them, a test in one,
    # or a directory holding one.
    owned = (DREAMS_TRACKING_TARGET, *DREAMS_TRACKING_RIDERS)
    others = [
        f"{key}: {candidate['name']}"
        for key, other in workflow["jobs"].items()
        if key != "dreams-tracking"
        for candidate in other.get("steps", ())
        if any(
            _runs_any_of(target, path)
            for target in _pytest_targets(str(candidate.get("run", "")))
            for path in owned
        )
    ]
    assert others == []


def _runs_any_of(target: str, path: str) -> bool:
    """Whether a pytest `target` runs some test under file or directory `path`."""
    listed = target.split("::", 1)[0].rstrip("/")
    return listed == path or listed.startswith(path + "/") or path.startswith(listed + "/")


def test_one_owner_check_sees_files_tests_and_parent_directories() -> None:
    """Review r21: a parent directory listed in another step also runs a rider."""
    rider = "Tests/Workspaces/test_workspace_create_modal.py"
    assert _runs_any_of(rider, rider)
    assert _runs_any_of(rider + "::test_x[1]", rider)
    assert _runs_any_of("Tests/Workspaces", rider)
    assert _runs_any_of("Tests/", rider)
    assert _runs_any_of("Tests/Tool_Packs/test_export.py", "Tests/Tool_Packs")
    assert not _runs_any_of("Tests/Workspaces/test_workspace_create_modal_extra.py", rider)
    assert not _runs_any_of("Tests/Tool_Packs_extra", "Tests/Tool_Packs")


def _load_p0_gate_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p0_gate_bootstrap_rule", PROJECT_ROOT / "Tests" / "CI" / "test_console_p0_regression_gate.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tool_packs_bootstrap_nodes_are_the_pinned_two() -> None:
    """Tool_Packs runs last in dreams-tracking, a sandboxed invocation, and
    its bootstrap_profile nodes poison config access for every test after
    them there (TASK-32873). Read with the conftest's own rule (the P0 gate's
    helper), so a new marked node, class or module mark fails here first."""
    uses_bootstrap = _load_p0_gate_module()._uses_bootstrap_profile
    found = []
    for path in sorted((PROJECT_ROOT / "Tests" / "Tool_Packs").rglob("test_*.py")):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for item in tree.body:
            name = getattr(item, "name", "")
            if not name.startswith(("test_", "Test")):
                continue
            nodes = [f"{relative}::{name}"]
            if isinstance(item, ast.ClassDef):
                # A mark on one method inside a class enrolls that node too.
                nodes += [
                    f"{relative}::{name}::{method.name}"
                    for method in item.body
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and method.name.startswith("test_")
                ]
            found += [node for node in nodes if uses_bootstrap(node)]
    assert tuple(found) == TOOL_PACKS_BOOTSTRAP_NODES


def test_architecture_guards_lane_is_one_serial_minimal_python_312_job() -> None:
    """TASK-38989: the Architecture guards run in their own job on every PR."""
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["architecture-guards"]

    assert job["name"] == "Architecture guard contracts"
    assert job["needs"] == ["preflight"]
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    assert job["timeout-minutes"] == 20
    assert "strategy" not in job
    assert len(job["steps"]) == 4
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    install = _named_step(job, "Install fast-lane dependencies")["run"]
    # TASK-42654: plus pytest-xdist, for the real-profile guard file's child
    # sessions; the step itself runs serially (no -n).
    assert shlex.split(install) == [
        *shlex.split(
            _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
        ),
        "pytest-xdist",
    ]
    step = _named_step(job, "Run Architecture guard contracts")
    assert "if" not in step
    assert tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True)) == (
        "pytest",
        *ARCHITECTURE_GUARD_TARGETS,
        "--timeout=180",
        "--tb=short",
    )
    assert len(set(ARCHITECTURE_GUARD_TARGETS)) == len(ARCHITECTURE_GUARD_TARGETS)
    for target in ARCHITECTURE_GUARD_TARGETS:
        assert (PROJECT_ROOT / target.split("::", 1)[0]).is_file()
    # The by-node listing is complete: a new test in the profile inventory
    # cannot silently run on no lane (review r10a-rev2).
    profile = "Tests/Architecture/test_profile_owned_path_inventory.py"
    tree = ast.parse((PROJECT_ROOT / profile).read_text(encoding="utf-8"))
    assert not any(
        isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        for node in tree.body
    ), "class-scoped tests need their own node ids here"
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test")
    }
    listed = {
        target.split("::", 1)[1]
        for target in ARCHITECTURE_GUARD_TARGETS
        if target.startswith(profile + "::")
    }
    # Bare names: a parametrized test runs every case from its function id.
    assert all("[" not in name for name in listed)
    assert listed == defined - {"test_cli_prints_the_real_source_census_and_enforces_it"}
    # Each target runs once: no other PR-lane step lists its file. A
    # push-to-dev job is no PR lane (TASK-40307: backup-owner-suites-dev runs
    # test_detached_layout whole on dev pushes, where this job never runs).
    files = {target.split("::", 1)[0] for target in ARCHITECTURE_GUARD_TARGETS}
    others = [
        f"{key}: {candidate['name']}"
        for key, other in workflow["jobs"].items()
        if key != "architecture-guards" and other.get("if") != DEV_PUSH
        for candidate in other.get("steps", ())
        if files & {
            target.split("::", 1)[0]
            for target in _pytest_targets(str(candidate.get("run", "")))
        }
    ]
    assert others == []


def test_fast_lane_target_set_is_exact_and_non_overlapping() -> None:
    """Require the approved exact pytest targets without nested selections."""
    workflow = _workflow("derived-artifacts.yml")
    fast = workflow["jobs"]["pr-fast-lane"]
    run = _named_step(fast, "Run fast PR contract")["run"]
    targets = _pytest_targets(run)

    _assert_fast_lane_invocation(workflow)
    assert targets == FAST_LANE_TARGETS
    for index, target in enumerate(targets):
        target_path = Path(target)
        for other in targets[index + 1 :]:
            other_path = Path(other)
            assert target_path not in other_path.parents
            assert other_path not in target_path.parents


def test_admission_target_set_is_exact() -> None:
    """Review of #3106, W1: the admission-sensitive step is pinned like the
    sandboxed one -- every target, their order, and the 300 s test limit."""
    _assert_admission_invocation(_workflow("derived-artifacts.yml"))
    assert len(set(ADMISSION_TARGETS)) == len(ADMISSION_TARGETS)
    assert set(NOTES_SYNC_REAL_STACK_TARGETS) <= set(ADMISSION_TARGETS)


def test_second_admission_target_set_is_exact() -> None:
    """TASK-35575: the second admission-sensitive job is pinned the same way,
    and the two jobs share no target (each would otherwise run twice)."""
    _assert_exact_step(_workflow("derived-artifacts.yml"), "admission-sensitive 2")
    # Phase 9's whole-PR review, round 2: the many-case pure rule tests lead
    # the step, ahead of every mounted target (see ADMISSION_2_TARGETS' note).
    assert ADMISSION_2_TARGETS[:3] == (
        "Tests/UI/test_theme_contrast.py::test_app_chrome_lines_clear_non_text_contrast",
        "Tests/UI/test_theme_contrast.py::test_library_pane_frames_clear_non_text_contrast",
        "Tests/UI/test_theme_contrast.py::test_workflow_pane_edges_clear_non_text_contrast",
    )
    assert len(set(ADMISSION_2_TARGETS)) == len(ADMISSION_2_TARGETS)
    for other in (ADMISSION_TARGETS, FAST_LANE_TARGETS):
        # FAST_LANE_TARGETS too: a bootstrap_profile enrollment poisons the
        # sandboxed suites sharing its process (TASK-32873), the guard
        # test_admission_sensitive_step_gates_the_notes_sync_real_stack_files
        # keeps for the first job.
        shared = [
            (first, second)
            for first in other
            for second in ADMISSION_2_TARGETS
            if first == second
            or first.startswith(second + "::")
            or second.startswith(first + "::")
        ]
        assert shared == []


def test_third_admission_target_set_is_exact() -> None:
    """Roleplay frame B2b (owner decision 2026-10-31): the third
    admission-sensitive job is pinned the same way, and the three jobs (and the
    sandboxed lane) share no target, each would otherwise run twice."""
    _assert_exact_step(_workflow("derived-artifacts.yml"), "admission-sensitive 3")
    assert ADMISSION_3_TARGETS
    assert len(set(ADMISSION_3_TARGETS)) == len(ADMISSION_3_TARGETS)
    for other in (ADMISSION_TARGETS, ADMISSION_2_TARGETS, FAST_LANE_TARGETS):
        shared = [
            (first, second)
            for first in other
            for second in ADMISSION_3_TARGETS
            if first == second
            or first.startswith(second + "::")
            or second.startswith(first + "::")
        ]
        assert shared == []


def test_fourth_admission_target_set_is_exact() -> None:
    """Follow-ups burn-down lanes (owner decision 2026-11-18): the fourth
    admission-sensitive job is pinned the same way and shares no target with
    the other three or the sandboxed lane."""
    _assert_exact_step(_workflow("derived-artifacts.yml"), "admission-sensitive 4")
    assert ADMISSION_4_TARGETS
    assert len(set(ADMISSION_4_TARGETS)) == len(ADMISSION_4_TARGETS)
    for other in (
        ADMISSION_TARGETS,
        ADMISSION_2_TARGETS,
        ADMISSION_3_TARGETS,
        FAST_LANE_TARGETS,
    ):
        shared = [
            (first, second)
            for first in other
            for second in ADMISSION_4_TARGETS
            if first == second
            or first.startswith(second + "::")
            or second.startswith(first + "::")
        ]
        assert shared == []


def test_fifth_admission_target_set_is_exact() -> None:
    """Roleplay frame B3 (owner decision O5, 2026-11-29): the fifth
    admission-sensitive job is pinned the same way and shares no target with
    the other four or the sandboxed lane. Its file is the half of the item
    list's mounted tests that left the third job, which keeps the rest."""
    _assert_exact_step(_workflow("derived-artifacts.yml"), "admission-sensitive 5")
    assert ADMISSION_5_TARGETS
    assert len(set(ADMISSION_5_TARGETS)) == len(ADMISSION_5_TARGETS)
    assert "Tests/UI/test_roleplay_item_list_app.py" in ADMISSION_3_TARGETS
    for other in (
        ADMISSION_TARGETS,
        ADMISSION_2_TARGETS,
        ADMISSION_3_TARGETS,
        ADMISSION_4_TARGETS,
        FAST_LANE_TARGETS,
    ):
        shared = [
            (first, second)
            for first in other
            for second in ADMISSION_5_TARGETS
            if first == second
            or first.startswith(second + "::")
            or second.startswith(first + "::")
        ]
        assert shared == []


def test_admission_sensitive_step_gates_the_notes_sync_real_stack_files() -> None:
    """Keep the "no silent winner" and no-hold pins on every pull request.

    TASK-34000 wave 1a final review (I2): on a pull request only these lists
    and the UI census run; the rest of ``Tests/Notes`` runs on pushes to
    ``main``. A later PR could otherwise break the released pass, the Recovery
    negative controls or the re-save wait and merge green.
    """
    workflow = _workflow("derived-artifacts.yml")
    admission = workflow["jobs"]["pr-fast-lane-admission"]
    targets = _pytest_targets(
        _named_step(admission, "Run admission-sensitive suites")["run"]
    )

    missing = [name for name in NOTES_SYNC_REAL_STACK_TARGETS if name not in targets]
    assert not missing, f"not gated on pull requests: {missing}"
    assert len(set(targets)) == len(targets)
    for target in targets:
        # TASK-33621.27: a target may be one test's node id (`file::test`).
        path = PROJECT_ROOT / target.split("::", 1)[0]
        assert path.exists(), f"gated target is gone: {target}"
    # Their enrollment poisons sandboxed suites sharing a process (TASK-32873).
    assert not set(targets) & set(FAST_LANE_TARGETS)


def test_required_context_fails_closed_and_checks_artifacts_before_the_lanes() -> None:
    """Keep every diagnostic before test fan-out and the aggregate verdict-only."""
    workflow = _workflow("derived-artifacts.yml")
    _assert_required_aggregation(workflow)

    required = workflow["jobs"]["derived-artifacts"]
    checker_steps = [
        step for step in workflow["jobs"]["preflight"]["steps"]
        if "run" in step
    ]
    assert checker_steps
    assert all(step.get("if") == "${{ !cancelled() }}" for step in checker_steps)
    assert "pip install" not in "\n".join(str(step) for step in required["steps"])


@pytest.mark.parametrize("mutation", ["bypass", "only-failure", "skip-on-push"])
def test_preflight_contract_rejects_bypass_or_partial_failure_handling(mutation):
    workflow = copy.deepcopy(_workflow("derived-artifacts.yml"))
    if mutation == "bypass":
        workflow["jobs"]["ui-fast-lane"].pop("needs")
    elif mutation == "only-failure":
        verdict = _named_step(workflow["jobs"]["derived-artifacts"], "Require successful preflight")
        verdict["if"] = verdict["if"].replace("!= 'success'", "== 'failure'")
    else:
        workflow["jobs"]["preflight"]["if"] = LANES
    with pytest.raises((AssertionError, KeyError)):
        _assert_required_aggregation(workflow)


def test_required_aggregation_contract_rejects_missing_prerequisite() -> None:
    """Reject a required gate that no longer depends on the fast lane."""
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    mutated["jobs"]["derived-artifacts"].pop("needs", None)

    with pytest.raises(AssertionError):
        _assert_required_aggregation(mutated)


def test_required_aggregation_contract_rejects_partial_failure_check() -> None:
    """Reject aggregation that handles failure but accepts other bad results."""
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    verdict = _named_step(
        mutated["jobs"]["derived-artifacts"], "Require successful PR fast lane"
    )
    verdict["if"] = verdict["if"].replace("!= 'success'", "== 'failure'")

    with pytest.raises(AssertionError):
        _assert_required_aggregation(mutated)


@pytest.mark.parametrize(
    "lane",
    [
        "pr-fast-lane-admission",
        "pr-fast-lane-admission-2",
        "pr-fast-lane-admission-3",
        "pr-fast-lane-admission-4",
        "pr-fast-lane-admission-5",
    ],
)
def test_required_aggregation_contract_rejects_a_dropped_admission_lane(lane: str) -> None:
    """TASK-35575: the required check waits on each admission-sensitive job;
    dropping one from its ``needs`` fails the contract.

    Args:
        lane: The admission-sensitive job dropped from the aggregate's needs.
    """
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    mutated["jobs"]["derived-artifacts"]["needs"].remove(lane)

    with pytest.raises(AssertionError):
        _assert_required_aggregation(mutated)


@pytest.mark.parametrize(
    ("job_name", "step_name"),
    [
        ("pr-fast-lane", None),
        ("pr-fast-lane-admission", None),
        ("pr-fast-lane-admission", "Run admission-sensitive suites"),
        ("derived-artifacts", "Require successful PR fast lane (admission-sensitive)"),
        ("pr-fast-lane-admission-2", None),
        ("pr-fast-lane-admission-2", "Run admission-sensitive suites 2"),
        ("derived-artifacts", "Require successful PR fast lane (admission-sensitive 2)"),
        ("pr-fast-lane-admission-3", None),
        ("pr-fast-lane-admission-3", "Run admission-sensitive suites 3"),
        ("derived-artifacts", "Require successful PR fast lane (admission-sensitive 3)"),
        ("pr-fast-lane-admission-4", None),
        ("pr-fast-lane-admission-4", "Run admission-sensitive suites 4"),
        ("derived-artifacts", "Require successful PR fast lane (admission-sensitive 4)"),
        ("pr-fast-lane-admission-5", None),
        ("pr-fast-lane-admission-5", "Run admission-sensitive suites 5"),
        ("derived-artifacts", "Require successful PR fast lane (admission-sensitive 5)"),
        ("plugins-recovery-ui", None),
        ("plugins-recovery-ui", "Run managed plugin recovery UI journeys"),
        ("plugins-recovery-ui", "Require both managed plugin recovery journeys to execute"),
        ("derived-artifacts", "Require successful managed plugin recovery UI"),
        ("pr-fast-lane-arch", None),
        ("pr-fast-lane-arch", "Run the architecture-review tests"),
        ("derived-artifacts", "Require successful PR fast lane (architecture-review tests)"),
        ("pr-fast-lane-mcp-workbench", None),
        ("pr-fast-lane-mcp-workbench", "Run the MCP workbench tests"),
        ("derived-artifacts", "Require successful PR fast lane (MCP workbench)"),
        ("dreams-tracking", None),
        ("dreams-tracking", "Run the Dreams tracking tests and unlaned riders"),
        ("derived-artifacts", "Require successful Dreams tracking tests and unlaned riders"),
        ("architecture-guards", None),
        ("architecture-guards", "Run Architecture guard contracts"),
        ("derived-artifacts", "Require successful Architecture guard contracts"),
        ("recovered-suites", None),
        ("recovered-suites", "Run the recovered suites"),
        ("derived-artifacts", "Require successful PR lane (recovered suites)"),
        ("console-p0-gate", None),
        ("console-p0-gate", "Run the admission-sensitive Console P0 regression tests"),
        ("console-p0-gate", "Run the admission-sensitive 2 Console P0 regression tests"),
        ("dreams-boundary", None),
        ("dreams-boundary", "Run Dreams admission-sensitive contracts"),
        ("derived-artifacts", "Require successful Dreams and Guardian boundary contracts"),
        ("derived-artifacts", None),
        ("derived-artifacts", "Require successful PR fast lane"),
        ("derived-artifacts", "Require successful Console P0 regression gate"),
        ("preflight", None),
        ("preflight", "Generated stylesheets reproduce from their sources"),
        ("preflight", "PR lane test targets resolve without overlaps"),
        ("derived-artifacts", "Require successful preflight"),
    ],
)
def test_required_aggregation_contract_rejects_continue_on_error(
    job_name: str, step_name: str | None
) -> None:
    """Reject error-tolerant jobs or steps in the required gate.

    Args:
        job_name: Workflow job to mutate.
        step_name: Optional named step within the job to mutate.
    """
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    job = mutated["jobs"][job_name]
    target = job if step_name is None else _named_step(job, step_name)
    target["continue-on-error"] = True

    with pytest.raises(AssertionError):
        _assert_required_aggregation(mutated)


@pytest.mark.parametrize(
    "flag",
    [
        "--collect-only",
        "-k smoke",
        "--ignore=Tests/CI",
        "--deselect=Tests/test_smoke.py",
    ],
)
@pytest.mark.parametrize("which", list(EXACT_STEPS))
def test_fast_lane_contract_rejects_selection_suppressing_flags(flag: str, which: str) -> None:
    """Reject pytest flags that can turn the exact lane into a subset.

    Args:
        flag: Selection-suppressing argument appended to the pytest command.
        which: The exact-pinned step to mutate.
    """
    job, name, _, _ = EXACT_STEPS[which]
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    run_step = _named_step(mutated["jobs"][job], name)
    run_step["run"] += f" {flag}"

    with pytest.raises(AssertionError):
        _assert_exact_step(mutated, which)


@pytest.mark.parametrize("which", list(EXACT_STEPS))
def test_fast_lane_contract_rejects_a_shorter_test_limit(which: str) -> None:
    """Review of #3106, W1: `--timeout=300` -> `--timeout=30` must fail too.

    Args:
        which: The exact-pinned step to mutate.
    """
    job, name, _, limit = EXACT_STEPS[which]
    mutated = copy.deepcopy(_workflow("derived-artifacts.yml"))
    run_step = _named_step(mutated["jobs"][job], name)
    run_step["run"] = run_step["run"].replace(f"--timeout={limit}", f"--timeout={limit // 10}")

    with pytest.raises(AssertionError):
        _assert_exact_step(mutated, which)


def test_focused_guards_keep_dev_pr_and_dev_main_push_coverage() -> None:
    """Retain focused guards on dev PRs and pushes to dev and main."""
    for workflow_name in STANDALONE_WORKFLOWS:
        triggers = _triggers(_workflow(workflow_name))

        assert triggers["pull_request"]["branches"] == (["dev", "main"] if workflow_name == "derived-artifacts.yml" else ["dev"])
        assert triggers["pull_request"]["types"] == PULL_REQUEST_TYPES
        assert triggers["push"]["branches"] == ["dev", "main"]


def _files_loaded_by_pytest_steps(workflow_name: str) -> set[str]:
    """Repo files a workflow's pytest steps load, as repo-relative paths.

    Each target, the ``conftest.py`` files and package ``__init__.py`` files
    pytest loads for it, and every repo module they import, followed
    transitively by AST (function-level imports included, and the imports of
    any string that parses as a script, such as a ``python -c`` body).
    Imports from ``tldw_chatbook/`` are listed but not followed: perf-guard's
    own glob covers that package wholesale, as
    ``_in_tree_package_modules`` checks for every in-tree package.
    """

    def package_inits(path: Path) -> list[Path]:
        inits = []
        for parent in path.parents:
            if not (parent / "__init__.py").is_file():
                break
            inits.append(parent / "__init__.py")
        return inits

    def module_files(dotted: str) -> list[Path]:
        base = PROJECT_ROOT.joinpath(*dotted.split("."))
        found = [p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()]
        return found + package_inits(found[0]) if found else []

    def imported_files(tree: ast.AST, package: list[str]) -> list[Path]:
        found: list[Path] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found += module_files(alias.name)
            elif isinstance(node, ast.ImportFrom):
                parts = package[: len(package) - node.level + 1] if node.level else []
                module = ".".join(parts + [node.module] if node.module else parts)
                found += module_files(module)
                for alias in node.names:
                    found += module_files(f"{module}.{alias.name}")
            elif isinstance(node, (ast.Constant, ast.JoinedStr)):
                # A subprocess script's imports load too. An f-string script
                # reads each replacement field as ``None`` so it parses whole.
                script = (
                    "".join(
                        v.value if isinstance(v, ast.Constant) else "None"
                        for v in node.values
                    )
                    if isinstance(node, ast.JoinedStr)
                    else node.value
                )
                if not isinstance(script, str) or "import" not in script:
                    continue
                try:
                    found += imported_files(ast.parse(script), package)
                except (SyntaxError, ValueError):
                    pass  # Prose, not a script.
        return found

    pending: list[Path] = []
    for job in _workflow(workflow_name)["jobs"].values():
        for step in job["steps"]:
            for target in _pytest_targets(step.get("run", "")):
                path = PROJECT_ROOT / target.split("::")[0]
                assert path.is_file(), f"{workflow_name} runs a non-file target {target}"
                pending += [path, *package_inits(path)]
                pending += [p / "conftest.py" for p in path.parents if p.is_relative_to(PROJECT_ROOT)]
    loaded: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in loaded or not path.is_file():
            continue
        loaded.add(path)
        relative = path.relative_to(PROJECT_ROOT)
        if relative.parts[0] == "tldw_chatbook":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        pending += imported_files(tree, list(relative.parent.parts))
    return {path.relative_to(PROJECT_ROOT).as_posix() for path in loaded}


def _in_tree_package_modules() -> set[str]:
    """One module per top-level package pyproject builds from this tree.

    Every directory under a ``[tool.setuptools.packages.find]`` ``where`` root
    that ``include`` names and ``exclude`` does not. ``namespaces`` defaults to
    true, so a package needs no ``__init__.py``; like setuptools, a name with
    a ``.`` (``tldw_chatbook.egg-info``) is not a package. The module is its
    ``__init__.py``, else its first ``.py``. A Perf Guard step that imports the
    app loads them all, so each needs a trigger glob of its own.
    """
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    find = pyproject["tool"]["setuptools"]["packages"]["find"]

    def named(name: str, key: str) -> bool:
        return any(fnmatch.fnmatchcase(name, p) for p in find.get(key, ()))

    modules: set[str] = set()
    for root in find["where"]:
        found = set()
        for package in (PROJECT_ROOT / root).iterdir():
            if not package.is_dir() or "." in package.name:
                continue
            if not named(package.name, "include") or named(package.name, "exclude"):
                continue
            init = package / "__init__.py"
            module = init if init.is_file() else min(package.rglob("*.py"), default=None)
            if module is not None:
                found.add(module.relative_to(PROJECT_ROOT).as_posix())
        assert found, f"pyproject's packages.find root {root!r} holds no included package"
        modules |= found
    return modules


#: Files Perf Guard's steps read as data rather than import, kept by hand:
#: test_app_import_weight.py copies this plugin fixture and checks its
#: plugin.json. TASK-38684: the job installs the app editable, so it reads its
#: package data (DB migrations, Config_Files, assets) from the checkout.
PERF_GUARD_DATA_DEPENDENCIES = ("Tests/Plugins/fixtures/native", "tldw_chatbook")


def _github_paths_match(pattern: str, path: str) -> bool:
    """GitHub's ``paths`` glob, for the ``*``/``**`` subset only.

    ``**`` crosses ``/`` and ``*`` does not. ``?``, ``+``, ``[]``, ``!`` and
    ``**/`` anywhere (GitHub lets ``docs/**/*.md`` match ``docs/hello.md``)
    would not match as GitHub does, so
    ``test_perf_guard_runs_when_a_file_its_steps_load_changes`` refuses them.
    """
    regex = "".join(
        {"**": ".*", "*": "[^/]*"}.get(token, re.escape(token))
        for token in re.split(r"(\*\*|\*)", pattern)
    )
    return re.fullmatch(regex, path) is not None


def test_perf_guard_runs_when_a_file_its_steps_load_changes() -> None:
    """TASK-36529: a PR that changed only a helper a Perf Guard step imports
    (``Tests/private_profile.py``, ``Tests/conftest.py``...) merged without a
    Perf Guard run. Every file the steps load must match both triggers' paths.
    """
    assert _github_paths_match("tldw_chatbook/**.py", "tldw_chatbook/UI/a.py")
    assert not _github_paths_match("Tests/*.py", "Tests/UI/app_factory.py")
    loaded = _files_loaded_by_pytest_steps("perf-guard.yml")
    assert {"Tests/conftest.py", "Tests/private_profile.py"} <= loaded, loaded
    packages = _in_tree_package_modules()
    assert {
        "tldw_chatbook/__init__.py",
        "packages/tldw_profile_core/src/tldw_profile_core/__init__.py",
    } <= packages, packages
    loaded |= packages
    for data in PERF_GUARD_DATA_DEPENDENCIES:
        files = [
            p
            for p in (PROJECT_ROOT / data).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
        assert files, f"data dependency {data} holds no files"
        loaded |= {p.relative_to(PROJECT_ROOT).as_posix() for p in files}
    assert "tldw_chatbook/Config_Files/default_config.toml" in loaded
    triggers = _triggers(_workflow("perf-guard.yml"))
    for event in ("pull_request", "push"):
        unmodelled = [
            p
            for p in triggers[event]["paths"]
            if set(p) & set("?+[]!") or "**/" in p
        ]
        assert not unmodelled, (
            f"perf-guard.yml {event} paths use glob syntax _github_paths_match "
            f"does not model: {unmodelled}"
        )
        missing = sorted(
            path
            for path in loaded
            if not any(_github_paths_match(p, path) for p in triggers[event]["paths"])
        )
        assert not missing, (
            f"perf-guard.yml's {event} paths miss files its steps load; add "
            f"each to both trigger lists: {missing}"
        )


#: TASK-36511.3 review: the compact-setup gates are a 100 ms wall-clock gate.
#: GitHub skips every step after a failed one, so a flake there must not hide
#: the census steps; they run in the job's last step and nowhere else.
PERF_GUARD_LAST_STEP_TARGETS = (
    "Tests/Performance/test_compact_setup_ownership.py",
    "Tests/Performance/test_compact_model_original_checked_read.py",
)


def test_perf_guard_runs_its_wall_clock_compact_gates_last() -> None:
    """Perf Guard runs the Console compact-setup gates only in its last pytest step."""
    (job,) = _workflow("perf-guard.yml")["jobs"].values()
    *earlier, last = [step for step in job["steps"] if "pytest" in step.get("run", "")]
    assert _pytest_targets(last["run"]) == PERF_GUARD_LAST_STEP_TARGETS, last["name"]
    for step in earlier:
        shared = set(_pytest_targets(step["run"])) & set(PERF_GUARD_LAST_STEP_TARGETS)
        assert not shared, f"{step['name']} runs {sorted(shared)}"


def test_pull_request_workflows_are_never_cancelled_in_progress() -> None:
    """Prevent base-branch churn from cancelling pull-request gate runs."""
    for workflow_name in STANDALONE_WORKFLOWS:
        concurrency = _workflow(workflow_name)["concurrency"]
        assert concurrency["cancel-in-progress"] == PUSH_ONLY_CANCELLATION

    heavy = _workflow("test.yml")
    assert "pull_request" not in _triggers(heavy)
    assert heavy["concurrency"]["cancel-in-progress"] == PUSH_ONLY_CANCELLATION


def test_bundle_and_backlog_checks_run_on_push_events() -> None:
    """The bundle and backlog-id checks still run on dev/main pushes.

    With css-bundle-guard/backlog-guard deleted, the required workflow is the
    only place these checks run -- so they must run on dev/main pushes too, not
    only inside the pull-request-only fast lanes.
    """
    workflow = _workflow("derived-artifacts.yml")
    assert {"dev", "main"} <= set(_triggers(workflow)["push"]["branches"])
    steps = workflow["jobs"]["preflight"]["steps"]
    for script in (
        "tldw_chatbook/css/check_bundle_sync.py",
        "scripts/check_backlog_task_ids.py",
    ):
        matching = [step for step in steps if script in str(step.get("run", ""))]
        assert matching, f"{script} is not run by the required job"
        for step in matching:
            assert "pull_request" not in str(step.get("if", "")), (
                f"{script} must not be pull-request-only"
            )
    assert not (PROJECT_ROOT / ".github/workflows/css-bundle-guard.yml").exists()
    assert not (PROJECT_ROOT / ".github/workflows/backlog-guard.yml").exists()


@pytest.mark.parametrize("which", list(EXACT_STEPS))
@pytest.mark.parametrize("comment_only", [False, True])
def test_exact_targets_and_invocation_reject_missing_executable_target(comment_only, which):
    job, name, targets, _ = EXACT_STEPS[which]
    workflow = copy.deepcopy(_workflow("derived-artifacts.yml"))
    step = _named_step(workflow["jobs"][job], name)
    # The last target and (review of #3106, W1) one from the middle, each once.
    for target in dict.fromkeys((targets[-1], targets[len(targets) // 2])):
        # A node id with brackets is single-quoted in the workflow.
        step["run"] = step["run"].replace(target + " \\\n", "").replace(
            "'" + target + "' \\\n", ""
        )
        assert target not in step["run"]
        if comment_only:
            step["run"] += "\n# " + target + "\n"
        assert target not in _pytest_targets(step["run"])
    with pytest.raises(AssertionError):
        _assert_exact_step(workflow, which)


def test_target_parser_preserves_quoted_hash_and_continuation():
    target = "Tests/example.py::test_value[hash#literal]"
    run = (
        "pytest \\\n  '"
        + target
        + "' \\\n  --timeout=180 --tb=short\n# Tests/comment_only.py\n"
    )
    assert _pytest_targets(run) == (target,)


def test_exact_invocation_accepts_comments_without_changing_executable_argv():
    workflow = copy.deepcopy(_workflow("derived-artifacts.yml"))
    step = _named_step(workflow["jobs"]["pr-fast-lane"], "Run fast PR contract")
    step["run"] = "# Required tests follow.\n" + step["run"] + "\n# End of command.\n"
    assert _pytest_targets(step["run"]) == FAST_LANE_TARGETS
    _assert_fast_lane_invocation(workflow)


def _assert_dreams_required_steps(workflow: dict) -> None:
    # TASK-34986: the two PR2921 steps run in their own job, moved verbatim
    # from console-p0-gate (with them it measured max 18.7 min of 20).
    job = workflow["jobs"]["dreams-boundary"]
    assert job["name"] == "Dreams and Guardian boundary contracts"
    assert job["if"] == LANES
    assert job["runs-on"] == PR_TEST_RUNNER
    assert job["timeout-minutes"] == 35
    assert "strategy" not in job
    names = (
        "Run Dreams and Guardian boundary contracts",
        "Run Dreams admission-sensitive contracts",
    )
    # checkout, setup-python, install, then the two steps in this order.
    assert len(job["steps"]) == 5
    assert tuple(step.get("name") for step in job["steps"][-2:]) == names
    setup = next(
        step for step in job["steps"] if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.12"
    assert shlex.split(_named_step(job, "Install fast-lane dependencies")["run"]) == shlex.split(
        _named_step(workflow["jobs"]["pr-fast-lane"], "Install fast-lane dependencies")["run"]
    )
    for name in names:
        owners = [key for key, candidate in workflow["jobs"].items()
                  for step in candidate.get("steps", ()) if step.get("name") == name]
        assert owners == ["dreams-boundary"]
    assert not job.get("continue-on-error", False)
    # TASK-38986: the boundary step fails a test that leaves a new live lease.
    for name, targets, flags, limit in (
        ("Run Dreams and Guardian boundary contracts", DREAMS_BOUNDARY_TARGETS,
         ("--storage-lease-guard",), 180),
        ("Run Dreams admission-sensitive contracts", DREAMS_ADMISSION_TARGETS, (), 300),
    ):
        step = _named_step(job, name)
        assert step["if"] == "${{ !cancelled() }}"
        assert not step.get("continue-on-error", False)
        tokens = tuple(shlex.split(step["run"].replace("\\\n", " "), comments=True))
        assert tokens == (
            "pytest", *targets, *flags, f"--timeout={limit}", "--tb=short"
        )
        assert len(set(targets)) == len(targets)
        for target in targets:
            assert (PROJECT_ROOT / target.split("::", 1)[0]).is_file()
    assert not set(DREAMS_BOUNDARY_TARGETS) & set(DREAMS_ADMISSION_TARGETS)


def test_storage_lease_guard_reports_a_startup_admission_left_held() -> None:
    """TASK-39059: the dreams step's ``--storage-lease-guard`` reports a
    startup admission a test added and still holds, as its own finding, and
    nothing once it is released. A held one makes a later in-process backup
    refuse to retire its startup (``runtime_startup_scope_unqualified``)."""
    import os
    import sys

    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    guard = sys.modules["Tests.conftest"]._StorageLeaseGuard
    before, startups = guard._live(), guard._startups()
    key = (os.getpid(), "/no-such-profile/recovery-bootstrap")
    with storage._lock:
        storage._startups[key] = object()  # never closed: popped below
    try:
        held = guard._findings(before, startups)
    finally:
        with storage._lock:
            storage._startups.pop(key)

    assert (held, guard._findings(before, startups)) == (
        [
            (
                "left 1 new startup admission(s) held, admission root(s): "
                "['/no-such-profile/recovery-bootstrap']"
            )
        ],
        [],
    )


def test_dreams_critical_boundaries_are_executable_required_lane_members() -> None:
    _assert_dreams_required_steps(_workflow("derived-artifacts.yml"))


@pytest.mark.parametrize("name,targets", [
    ("Run Dreams and Guardian boundary contracts", DREAMS_BOUNDARY_TARGETS),
    ("Run Dreams admission-sensitive contracts", DREAMS_ADMISSION_TARGETS),
])
def test_dreams_membership_cannot_be_satisfied_by_comments(name, targets) -> None:
    workflow = _workflow("derived-artifacts.yml")
    step = _named_step(workflow["jobs"]["dreams-boundary"], name)
    step["run"] = step["run"].replace(targets[0] + " \\\n", "")
    step["run"] += "\n# " + targets[0]
    with pytest.raises(AssertionError):
        _assert_dreams_required_steps(workflow)


@pytest.mark.parametrize("name", [
    "Run Dreams and Guardian boundary contracts",
    "Run Dreams admission-sensitive contracts",
])
@pytest.mark.parametrize("mutation", [
    "missing", "order", "duplicate", "wrong-job", "moved-back", "suppression",
    "conditional", "continue-on-error", "job-budget", "test-budget",
])
def test_dreams_required_placement_rejects_drift(name, mutation):
    workflow = _workflow("derived-artifacts.yml")
    job = workflow["jobs"]["dreams-boundary"]
    step = _named_step(job, name)
    if mutation == "missing":
        job["steps"].remove(step)
    elif mutation == "order":
        job["steps"][-2:] = reversed(job["steps"][-2:])
    elif mutation == "duplicate":
        workflow["jobs"]["pr-fast-lane"]["steps"].append(copy.deepcopy(step))
    elif mutation == "wrong-job":
        job["steps"].remove(step)
        workflow["jobs"]["pr-fast-lane"]["steps"].append(step)
    elif mutation == "moved-back":  # TASK-34986: back into console-p0-gate
        job["steps"].remove(step)
        workflow["jobs"]["console-p0-gate"]["steps"].append(step)
    elif mutation == "suppression":
        step["run"] += " --collect-only"
    elif mutation == "conditional":
        step["if"] = "success()"
    elif mutation == "continue-on-error":
        step["continue-on-error"] = True
    elif mutation == "job-budget":
        job["timeout-minutes"] += 1
    else:
        step["run"] = step["run"].replace("--timeout=", "--timeout=1")
    with pytest.raises(AssertionError):
        _assert_dreams_required_steps(workflow)
