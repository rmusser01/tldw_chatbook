---
id: TASK-38723
title: "Delete the architecture-review compatibility shims once nothing imports them"
status: In Progress
assignee:
  - '@claude'
created_date: 2026-11-04 02:52
updated_date: 2026-12-04 05:46
labels:
- follow-up
- architecture-review-2026-10-25
priority: low
references:
- tldw_chatbook/UI/Screens
- tldw_chatbook/UI/character_display_text.py
- tldw_chatbook/config.py
- tldw_chatbook/Provider_Contract
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Phase 2 of the 2026-10-25 architecture review (merged 2026-11-03, dev d204ddce70) moved modules and names but kept their old paths working so that branches written against the old paths would not break. Each shim is a second name for one object, and patches or reads through the wrong name are easy to get wrong. Once the in-repo importers are gone, the shims are only cost.

Shims left by Phase 2:
- UI/Screens alias modules for the nine modules TASK-36944.8 moved: settings_speech_tts, settings_config_models, settings_advanced_config, settings_config_adapter, settings_image_gen_defaults, settings_video_gen_defaults, settings_web_search, model_browser_state and provider_model_resolution.
- UI/character_display_text.py, a star re-export (TASK-36944.6).
- config.py's lazy `__getattr__` re-exports of the 27 Canvas and Console capture-policy names (TASK-36945.2). The Backup_Recovery and startup-deferral subprocess tests use them on purpose as compat coverage.
- Chat.* sys.modules aliases of the Provider_Contract modules (TASK-36944.1).
- Re-exports in console_scope_picker_modal (TASK-36944.5), chat_approval_card (TASK-36944.3), console_inspector_section (TASK-36944.4), tool_catalog for PathAwareToolProvider and ToolPathTarget, and console_project_instructions for EPHEMERAL_ORIGIN_KEY (TASK-36944.10).
- Private `_x = x` aliases in the Backup_Recovery participants modules (TASK-36948.2), agent_service and run_log (TASK-36944.2).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every shim listed in the description is deleted, or the task notes name the in-repo importer or patch target that still needs it
- [x] #2 No test or production module imports, patches or reads a moved name through a deleted path
- [x] #3 Tests/Architecture (serial) and preflight show no new failures against dev
<!-- AC:END -->

## Implementation Plan

Rulings for this batch come from the coordinator's brief: the shims that stay, how open PRs on host files are handled, the codemod skip list, and TASK-38724's state names left alone. Importer lists were re-scanned at this base (`scan_shims.py` plus untruncated greps), and open PR file lists were fetched read-only.

1. UI aliases: retarget the test importers of the `UI/Screens` alias modules to the moved modules. Delete each alias module whose importers are all gone. A test line inside an open PR's hunk is not edited; its alias stays and the notes name the PR. Delete `UI/character_display_text.py`. Its compat test stays on the architecture-review lane, so it changes to pin that the old path is gone.
2. Chat aliases of `Provider_Contract`: an AST-checked codemod retargets test imports, patch-target strings and `import_module` strings to `tldw_chatbook.Provider_Contract`. It skips every test file an open PR changes. An alias module is deleted only when no importer is left. `PROVIDER_CONTRACT_MOVES` and the alias-identity test shrink to the aliases that remain, and the layering probe keeps importing every `Provider_Contract` module.
3. Participant aliases: delete the private `_x = x` aliases that nothing reads, in `participants`, `raw_participants`, `async_file_participants`, `chat_source_participants`, `persona_visual_participants` and `visual_identity_participants`. Keep the three `participants` aliases that tests read, and leave TASK-38724's state names alone.
4. Other re-exports:
   - `console_scope_picker_modal`: drop the "kept for existing importers" comment and its `noqa`.
   - `chat_approval_card`: retarget the importers to `Chat.approval_formatting` or `approval_constants`, and drop the names the card does not use. Retire the re-export identity test. `TOOL_DESCRIPTION_CAPTURE_CAP` is deferred if an open PR's hunk overlaps it.
   - `console_inspector_section`: retarget the importers to `Chat.console_inspector_state`, drop the two names the section does not use, and retire the identity test.
   - `tool_catalog.PathAwareToolProvider`: retarget its test importer. Delete the re-export unless its compat pin sits in an open PR's hunk.
   - `agent_service._WorkflowChildWait` and `_WorkflowLaunchReturn`: retarget the test importers and delete the aliases.
   - These stay under the ruling, and the notes name their importers: the `config.py` lazy re-exports, `run_log._setting`, `console_project_instructions.EPHEMERAL_ORIGIN_KEY` and `tool_catalog.ToolPathTarget`.
5. Compare failing test ids, head against base (detached `p4-base-fs`), over every changed test file and every file that imports a changed module. Then run `Tests/Architecture` serially, preflight (Python 3.12), `ruff_gate.py` and `ruff --select F`.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Deleted every shim that had no importer left at dev a0005ed972, and moved the importers that could move. Some shims stay. Four stay under the coordinator's rulings, and their importers are named below. Others are held back because an open PR changes the lines or files that still need them. Criterion #1 stays open for those held-back shims, so the task stays In Progress. That is a deferral, not a narrowing: each held-back shim can be deleted as soon as its PR lands.

Importers were re-scanned at this base with the triage's AST scanner (`scan_shims.py`) and with untruncated greps. The open PRs' file lists and hunks were read with `gh api .../pulls/<n>/files` (read-only). The rule for an importer test file another PR changes: edit it only when the line sits outside that PR's hunks. The Chat codemod instead skips every test file an open PR touches, as the ruling says.

Fix round 1 added a second check: does any open PR *add* a reader of a deleted name? The hunk check could not see that. For all 140 dev-based and stacked open PRs (the release and promote PRs excluded), two scans covered each PR's merge base with dev up to the PR head:
- an AST scan of every changed `.py` file (`_arch-sdd/fs_scan_prs.py`);
- a grep of every added line.

Every name an open PR reads is restored, under "Kept for open PRs" below.

**Deleted**
- **8 `UI/Screens` alias modules** (all but `settings_config_adapter`) and **`UI/character_display_text.py`** (TASK-36944.6/.8).
  - Four test imports move to `state.settings_config_models` and `UI.Settings_Modules.settings_config_adapter`.
  - `Tests/Utils/test_character_display_text_shim.py` is listed in the "PR Fast Lane (architecture-review tests)" job, so it is kept and now pins that the old path is gone. Red with the shim restored ("DID NOT RAISE"), green without it.
  - Two `.impeccable/surfaces` notes now point at `UI/Settings_Modules`.
- **`Chat.sampling_params`**:
  - An AST-checked codemod moves 202 import lines in 152 test files from the `Chat.*` aliases to `tldw_chatbook.Provider_Contract`. Each rewritten file's AST equals the original once the old paths are mapped to the new ones (0 failures). Every hit was an import statement; none was a patch-target string.
  - `PROVIDER_CONTRACT_MOVES` keeps only the five aliases that remain. The layering probe imports a separate `PROVIDER_CONTRACT_MODULES` list, so `Provider_Contract.sampling_params` is still checked.
  - Red with the old pins against the deleted alias: `test_old_provider_paths_are_the_moved_modules`, `ModuleNotFoundError`. Then 7/7 green.
- **Participant private aliases** (TASK-36948.2):
  - `participants`: 5 of 12 (`_core_access`, `_core_transaction`, `_core_closing`, `_retired_core_connections`, `_core_getter`);
  - `raw_participants`: all 18;
  - `async_file_participants._FileJob`;
  - `chat_source_participants._sidecar_identity` and `_validate`;
  - `persona_visual_participants._identity` and `_shape`;
  - `visual_identity_participants._identity` and `_shape`.

  TASK-38724's state names are untouched.
- **`chat_approval_card`**: drops the 4 re-exports nothing reads: `_ARGS_MIN_VALUE_LIMIT`, `_ARGS_SUMMARY_LIMIT`, `_ARGS_VALUE_LIMIT` and `_DESTINATION_TOKENS`. #3345's `Chat/approval_review.py` imports those from `Chat.approval_formatting`, not from the card. 6 sites in 4 test files now read `Chat.approval_formatting`; they sit outside #3345's hunks.
- **`console_inspector_section`**: drops `RAIL_CONTENT_WIDTH_MIN` and `SINGLE_LINE_ROW_BUDGET`. Their 4 test importers read `Chat.console_inspector_state`, and `test_inspector_section_module_still_exports_moved_names` is retired.
  - The section uses the other five names itself, so that import is its own and the "re-exported" `noqa` goes.
  - 11 importers reach those five names through the widget module, and they stay. They import the section's own names, which the section uses itself, not re-exports kept for importers. Moving them would change nothing at run time.
    - Production: `UI/Console_Modules/agent.py:169` and `right_rail.py:106` (both in #3345), and `UI/Screens/chat_screen.py:617` (14 open PRs).
    - Tests:
      - `Tests/UI/test_console_automatic_work_pause.py:38` (#3989);
      - `test_console_environment_section.py:37`;
      - `test_console_environment_wiring.py:1831,1855,1907` (#3345);
      - `test_console_fleet_history_navigation.py:20` (#3345, #3989);
      - `test_console_fleet_targets.py:22` (#3345);
      - `test_console_inspector_rail_deferral.py:44`;
      - `test_console_inspector_section.py:38` (#3342);
      - `test_console_rail_color_grammar.py:471`.
- **`console_scope_picker_modal`**: the module uses all 12 `rag_scope` names, so only the "existing importers" comment and its `noqa: F401` go. `ruff --select F` is clean.
- **`agent_service._WorkflowChildWait` and `_WorkflowLaunchReturn`**: 5 test files use `WorkflowChildWait` and `WorkflowLaunchReturn`.
- The `console_inspector_state` and `approval_formatting` docstrings no longer say the widget re-exports their names.

**Kept for open PRs: an open PR adds a reader (criterion #1's clause; restored in fix round 1)**
- **#3345:**
  - `participants._repository_types`: production `tldw_chatbook/Backup_Recovery/storage_admission.py:3049` (a lazy import in `require_repository`);
  - `participants._retire_current_thread_caches`: `Tests/Backup_Recovery/test_runtime_startup_handoff.py:20` (a subprocess script);
  - `chat_approval_card._is_destination_key` and `_snake_case`: #3345's new `Tests/UI/test_approval_argument_budget.py::test_shared_summary_extraction_preserves_native_public_exports`;
  - `chat_approval_card.summarize_arguments`, `summarize_row_arguments`, `_summarize_arguments`, `RATIONALE_DISPLAY_CAP`, `CONTEXT_LABEL` and `format_context_line`: `Tests/Chat/test_approval_constants.py::test_widget_reexports_formatting_helpers`. #3345 extends that test, so it is restored unchanged. The `Chat.approval_formatting` docstrings that describe the re-export are restored too.
- **#3570** (stacked on `codex/console-latency-continuation`, conflicting): `participants._close_settled_core_cache` and `_core_cached_connection`, imported at `tldw_chatbook/app_sqlite_retirement.py:12-13`.
- Open-PR mentions of deleted paths that are not readers, named here only:
  - #1655 (a draft, conflicting since 2026-10-17) edits the pre-move body of `UI/Screens/settings_speech_tts.py`. That edit already conflicts with the alias Phase 2 left, and the code now lives in `UI/Speech/settings_speech_tts.py`.
    - Once the alias is deleted, git's rename detection places the same conflict on `UI/Speech/settings_speech_tts.py`; it is 7 conflicted files at both base and head.
    - A `merge-tree` of every open PR onto head against onto base shows no other new conflicted file, and #3345 merges with 0 conflicts on both.
  - #3345 adds `RETIRED:` rows for two alias paths and `raw_participants._remove_temporary` to `backlog/docs/backup-recovery-owner-inventory.md`, and `_core_closing` in prose to `Docs/Architecture/notes-sync.md`.
  - #3572 and #3921 mention deleted paths only in evidence and audit documents.

**Held back: an open PR changes the lines that still need them (criterion #1 stays open)**
- **`UI/Screens/settings_config_adapter.py`**: still imported at `Tests/UI/test_settings_save_reach.py:543`, where #3345 adds a line directly above (its hunk covers 540-545).
- **`chat_approval_card.TOOL_DESCRIPTION_CAPTURE_CAP`** (lines 64-67): #3345 deletes lines 58-63 and inserts just after line 67. The name is still read by the compat pin `Tests/Chat/test_approval_constants.py::test_value_matches_widget_re_export`.
- **`tool_catalog.PathAwareToolProvider`**: its compat pin `test_old_ephemeral_origin_and_tool_catalog_paths_still_resolve` (footprint test, lines 83-89) is a hunk #3345 rewrites. The test importer `Tests/Agents/test_tool_catalog.py` now reads `agent_models`. `ToolPathTarget` stays under the ruling.
- **Five `Chat.*` aliases of `Provider_Contract`**: every remaining importer is a test file an open PR changes, so the codemod skipped it.
  - **`Chat_Deps`** (20 files):
    - **#3345**: `Agents/test_code_review_dispatch.py`, `Agents/test_preset_fallback.py`, `Chat/test_console_agent_call_thinking.py`, `Chat/test_console_failed_call_retry_ownership.py`, `Chat/test_console_failure_copy_typed.py`, `Chat/test_console_provider_failure_copy.py`, `Chat/test_console_tool_definition_rejection.py`, `Chat/test_console_trace_slot_drop.py`, `Chat/test_custom_endpoint_engine_swap.py`, `Chat/test_first_reply_failure_copy.py`, `Chat/test_kimi_zai_native_tools.py`, `LLM_Calls/test_local_validation_errors.py`;
    - `Chat/test_console_agent_bridge.py` (**#3345, #3736, #3919**);
    - `Chat/test_console_provider_gateway.py` (**#3345, #3636**);
    - `Chat/test_console_prepared_request.py` (**#3736**);
    - `Chat/test_console_voice_process_gateway.py` (**#3898**);
    - `Chat/test_local_reasoning_gateway.py` (**#3342**);
    - `Library/test_library_rag_answer_service.py` (**#3968**);
    - `LLM_Calls/test_hosted_chat.py` and `LLM_Calls/test_openrouter_response_extras.py` (**#3980**).
  - **`provider_continuation`** (23 files):
    - **#3345**: `Agents/test_agent_service.py`, `Agents/test_continuation_error_reasons.py`, `Agents/test_fleet_steering_mailbox.py`, `Agents/test_run_log_eviction.py`, `Agents/test_skill_file_runtime_tool.py`, `Chat/test_console_chat_controller.py`, `Chat/test_console_continuation_review_fixes.py`, `Chat/test_console_conversation_hydration.py`, `Chat/test_console_dispatch_continuation_handoff.py`, `Chat/test_console_dispatch_recovery.py`, `Chat/test_console_turn_library_authority.py`, `Chat/test_custom_endpoint_engine_swap.py`, `Chat/test_kimi_zai_native_tools.py`, `Chat/test_kimi_zai_provider_contract.py`, `Plugins/test_continuation.py`, `Plugins/test_revision_drain.py`;
    - `Chat/test_console_agent_bridge.py`, `Chat/test_console_prepared_request.py` and `Chat/test_console_provider_gateway.py` (same PRs as above);
    - `Chat/test_console_rewind_summarize.py` (**#3345, #3820**);
    - `Chat/test_console_trace_runtime.py` (**#3854, #3919**);
    - `Chat/test_console_trace_service.py` (**#3610**);
    - `UI/test_console_resume_active_path.py` (**#3345, #3570**).
  - **`provider_endpoint_contract`** (6 files):
    - `Chat/test_custom_endpoint_engine_swap.py` and `Performance/test_console_keystroke_work_census.py` (**#3345**);
    - `UI/test_console_endpoint_discovery.py` (**#3345**, #3570, #3771, #3893, #3895, #3909, #3913, #3917);
    - `UI/test_console_native_chat_flow.py` (**#3345, #3570, #3636**);
    - `UI/test_console_session_settings.py` (**#3636**);
    - `Wizards/test_first_run_setup_wizard.py` (**#3742**).
  - **`provider_setup_facts`** (1 file): `Wizards/test_first_run_provider_list.py` (**#3342**).
  - **`thinking_blocks`** (8 files):
    - **#3345**: `Chat/test_console_conversation_hydration.py`, `Chat/test_console_dispatch_continuation_handoff.py`, `Chat/test_fleet_usage_reattach.py`, `DB/test_character_conversation_selected_branch_fts.py`, `UI/test_console_thinking_edit_wiring.py`;
    - `Chat/test_console_provider_gateway.py`, `Chat/test_console_rewind_summarize.py` and `UI/test_console_native_chat_flow.py` (same PRs as above).
  - All paths above are under `Tests/`.
  - **Follow-up recipe:** after #3345 and #3572 merge, re-scan for alias importers at that base with an AST import scan, plus a text grep for `tldw_chatbook.Chat import <alias>` and `tldw_chatbook.Chat.<alias>` in any string, including code strings in subprocess scripts (the AST scan does not see those). Do not re-run over these same 47 files: #3345 adds new importers outside them, for example `Tests/Backup_Recovery/test_mobile_*.py` and `Tests/Chat/test_mobile_imported_dispatch.py`. #3572 adds a `'tldw_chatbook.Chat.provider_setup_facts'` string. Then run `_arch-sdd/fs_codemod.py` over every hit.
    - The codemod rewrites one-line `from tldw_chatbook.Chat import <alias>` imports and dotted paths.
    - It refuses, as FAIL "hand edit", any parenthesised, multi-line or multi-name `from tldw_chatbook.Chat import ...` that names an alias. Proof inputs are in `_arch-sdd/fs-codemod-proof/`: the parenthesised and multi-name files FAIL with exit code 1, and the one-line file is rewritten.
  - **#3342** (a draft, conflicting since 2026-11-02) also edits the pre-move bodies of `Chat/provider_endpoint_contract.py` and `Chat/provider_setup_facts.py`. Those hunks already conflict with the alias files.

**Kept under the coordinator's rulings, with the importers that still need them**
- **`config.py` lazy re-exports** (25 names, not 27):
  - production: `Chat/console_ordinary_tree.py:911` calls `config.get_canvas_execution_enabled()` (open PR #3571);
  - tests: the compat pin `Tests/test_config_save_settings_semantics.py`, and the deliberate subprocess users `Tests/Canvas/test_startup_deferral.py`, `Tests/Backup_Recovery/test_console_canvas_config_order.py`, `test_canvas_policy_maintenance.py` and `test_config_native_lock_order.py`.
- **`run_log._setting`**: a private API with 9 production reads in 8 files:
  - `Agents/agent_routing.py:98`, `agent_service.py:186`, `automatic_work_budget.py:82`, `automatic_work_runtime.py:18` and `execution_capacity.py:153`;
  - `DB/automatic_work.py:2354,2426`;
  - `UI/Console_Modules/goals.py:122` and `wiring.py:201`.

  `run_log` also reads it 5 times itself. 19 test files patch it 36 times.
- **`console_project_instructions.EPHEMERAL_ORIGIN_KEY`**: 11 production sites in 10 files:
  - `Agents/agent_service.py:79`;
  - `Chat/Chat_Functions.py:105`, `console_agent_bridge.py:220`, `console_exchange_capture.py:20`, `console_prepared_request.py:27`, `console_provider_gateway.py:57`, `console_trace_runtime.py:15` and `local_reasoning.py:240`;
  - `LLM_Calls/LLM_API_Calls.py:1636,3694`;
  - `Widgets/Console/console_conversation_inspector.py:57`.

  19 test files also import it.
- **`tool_catalog.ToolPathTarget`**: `Agents/code_review_service.py:72` and `Agents/local_tool_provider.py:101`, plus `tool_catalog`'s own uses.
- **`participants._repository_participant`, `_core_operation` and `_register_core_connection`**: dev's tests still read them (deleting only the importer-free aliases follows the ruling):
  - `Tests/App/test_app_sqlite_retirement_contract.py:11,130`;
  - `Tests/Chat/test_console_receipt_bootstrap.py:158`;
  - `Tests/Chat/test_console_workflow_scheduling.py:276,1004,1072`;
  - `Tests/Chat/test_fleet_attention.py:618,814`;
  - `Tests/Backup_Recovery/test_admission_path_resolution.py:293`;
  - `Tests/Chat/test_workflow_activity_admission.py:1086`.

**Evidence (macOS, through run.sh)**
- **A/B.** The set is every changed test file, plus every test file that imports a changed module or a changed test helper: 593 files, `-n 4`.
  - **At head:** 1,062 failed, 18,610 passed and 94 errors, which is 1,130 failing ids. None is an import or attribute error for a deleted name.
  - **The same ids at base:** 1,066 of them fail there too.
  - **The 64 head-only ids, re-run at head:** 51 pass.
  - **The 13 left, each run alone and serially at head and at base:**
    - 9 `test_finite_db_retirement`/`test_merged_service_cache_retirement` ids pass on both sides. The original failures came from a storage lease another test left live in the same worker, so they depend on test order and load.
    - 3 ids fail on both sides; they are dev's own: `test_console_dictionaries_screen::test_sync_native_console_chat_ui_does_not_resummarize_when_scope_is_unchanged`, and `test_console_internals_decomposition`'s `active_run_blocker_keeps_generic_placeholder` and `stop_button_hidden_unless_streaming`.
    - `test_console_internals_decomposition::test_console_stop_button_tooltip_scopes_to_this_tab` is flaky on both sides. In 3 more solo runs each, head failed 1 and base failed 2.

  No failing id is head-only.
- **`Tests/Architecture`** (serial, `--timeout=2400`):
  - base: 6 failed, 1,593 passed;
  - head: 6 failed, 1,593 passed.

  The failing ids are identical: the 5 size-ratchet rows and `test_backup_owner_inventory`, whose census diff is also identical. `agent_service.py` goes from 7,757 to 7,753 lines against a budget of 7,751, so that row stays red as it is on dev.
- **Preflight** (Python 3.12) passed. `Tests/lint/ruff_gate.py` exits 0, and `ruff check tldw_chatbook --select F` is clean.
- **Criterion #2** was checked by AST and grep scans after each deletion. Nothing imports, patches or reads a deleted name or module.
- **Fix round 1:**
  - The covering tests for the restored files (approval, participants, retirement and shim test files), `-n 4`: 9 failed and 11 errors at head; the same command at base gives 9 failed and 16 errors.
  - The 3 head-only ids pass alone, serially, at both head and base, so they are order or load dependent.
  - `Tests/Architecture` participants guard, footprint, layer direction and size ratchet, serial: 257 passed; the 5 failures are dev's own size rows.
  - Preflight (Python 3.12), `ruff_gate` and `ruff --select F` all pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
