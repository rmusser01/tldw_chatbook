---
id: TASK-35902
title: 'Console: apply the one-dialog rule to the remaining Console dialog openers'
status: In Progress
assignee: []
created_date: '2026-10-21 01:25'
labels:
  - console
  - crash
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-34720 put a 'the Console must be the top screen' check immediately before the push in the Console's status-line and Library access dialog openers, so a burst of activations opens one dialog instead of a stack (a typed sentence had stacked enough translucent modals to crash the app with RecursionError). Other Console openers still push without that check; the TASK-34720 review named the composer menu itself, the prompts modal, the '/system <args>' prompt-picker fallback, the style picker, the session and workspace switchers, and session settings. They are reached from Buttons (Enter only) or key bindings, so typed text does not repeat them the way it repeated the status-line segments, but nothing stops a burst of their triggers from stacking. Each new opener also has to remember the rule on its own; one shared helper would make it the default.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every Console push site is inventoried and classified as user-triggered dialog, nested sub-dialog or system prompt, with the classification recorded in the task notes
- [ ] #2 However many activations of each user-triggered Console dialog arrive together, at most one of its dialogs opens, and it opens again once that dialog closes
- [ ] #3 The Console's user-triggered dialog openers, including the ones TASK-34720 guarded, check through one shared helper
- [x] #4 A parametrized Pilot test on the real ChatScreen covers each newly guarded opener and fails on the code before the change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Inventory every push site (`push_screen`, `push_screen_wait`, injected push callables) in `UI/Screens/chat_screen.py`, `UI/Console_Modules/`, `Widgets/Console/` and `Chat/console_*` (none there), and classify each as user-triggered dialog, nested sub-dialog or system prompt.
2. Add one shared helper, `ChatScreen._console_may_open_dialog()`, next to `_owns_console_screen_stack()`.
3. Route the TASK-34720 guards (scope picker, Conversation Inspector, character picker, system prompt editor, Library access) and Switch model's TASK-33008.3 guard through it.
4. Guard the openers the TASK-34720 review named, plus the triage's Workspace Files push, right before each push (after any await): composer menu, Prompts modal, the `/system <args>` picker fallback, style picker, session switcher, workspace switcher, Chat settings, Workspace Files.
5. Parametrized Pilot test on the real ChatScreen, one case per newly guarded opener: a burst of four activations opens one dialog, a burst under another dialog opens none, one activation reopens it after close. Show it failing on origin/dev and passing with the fix.
6. Ratchet row, User Guide sentence, task notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Summary.** One shared helper, `ChatScreen._console_may_open_dialog()` (next to `_owns_console_screen_stack()`), now carries the one-dialog rule. The TASK-34720 openers and Switch model check through it, and eight more openers do so right before their push: the composer menu, the Prompts modal (Prompts… and Improve current draft), the `/system <args>` prompt-picker fallback, the image-style picker, the session switcher, the workspace switcher, Chat settings and Workspace Files. Nested sub-dialogs and system prompts are left alone. About fifty other user-triggered openers found by the inventory still push without the check (listed below), so AC#2 and AC#3 are met only for the openers named above, and the task stays In Progress.

**Where each check sits.** Always the last statement before the push, after every await: Chat settings checks after its context/model discovery awaits (beside the TASK-36534 backstop); the workspace switcher's `_current()` uses the helper and is re-run after its SSH-chip read (it used to check only before that await); Workspace Files checks inside its admission lock, before it records the visit, so a refusal leaves no stale ledger and its one-visit-per-workspace admission is unchanged; the `/system <args>` picker checks after the command's name resolution. A refused request is silent, as in TASK-34720.

**Files.** `tldw_chatbook/UI/Screens/chat_screen.py` (helper; checks in `_open_console_settings`, `action_open_console_session_switcher`, `_open_console_composer_menu`, `_open_console_style_picker_for_insert`; the three TASK-34720 guards renamed to the helper), `UI/Console_Modules/prompts.py` (Prompts modal, `/system` picker, system prompt editor), `UI/Console_Modules/workspace.py` (switcher, Files), `UI/Console_Modules/wiring.py` (Library access gets the helper), `UI/Console_Modules/model_switcher.py` (Switch model), `Tests/UI/test_console_one_dialog_rule.py` (new), test doubles given the new seam or an uncovered screen stack (`Tests/UI/test_chat_screen_console_inspector_loader.py`, `Tests/UI/test_console_model_apply_chips.py`, `Tests/UI/test_console_workspace_controller.py`, `Tests/UI/test_workspace_archive_async_completion.py`, five constructor-free doubles in `Tests/UI/test_console_session_settings.py`), `Tests/Architecture/test_screen_size_ratchet.py` (chat_screen 24686/744 -> 24692/745, exact; dev 2ea33145bc measured 24678/744), `Docs/User_Guide/console.md` (one sentence). `workspace.py` grows 4 lines and stays under its row (9228 of 9230).

**Test.** `Tests/UI/test_console_one_dialog_rule.py::test_a_burst_of_one_console_dialog_trigger_opens_one_dialog`, eight cases on the real ChatScreen (`ConsoleHarness`, `_configure_native_ready_console`, TASK-34720's `_settle`/`_dialogs_over`): four activations back to back -> exactly one dialog of the type; Escape; a test cover dialog up -> four activations open nothing over it; cover popped -> one activation reopens it. The workspace switcher case holds its SSH-chip read (the real function runs after the hold) and covers the Console while it waits, because its old check already refused a cover that was up before the request. On unchanged origin/dev code all eight fail (composer menu, Prompts, style picker, session switcher and Chat settings stack four dialogs; the `/system` picker, workspace switcher and Workspace Files open over the cover); with the fix all eight pass. Run details are in the verification paragraph below.

**Verification (2026-12-11, branch on dev 2ea33145bc, Windows, private-profile pytest, `-n 2`).** New test: with the five product files restored from 2ea33145bc, 8 failed (five stacked four dialogs, three opened over the cover); with the change, 8 passed (147 s). Size ratchets 240 passed; ruff gate RATCHET OK; `check_markup_interpolation.py` OK; `preflight.sh` passes every check except Canvas Mermaid assets (a vendored-asset integrity mismatch in files this change does not touch; known to fail on this machine's Python 3.12.10). Suites that reach these openers or their doubles (42 files, over 1,900 tests: the opener, settings, prompts, workspace, switcher, model and modal-dismissal suites) were run with the change, and every failing node was re-run with dev's product code. All but these failed on dev too, for causes local to this machine (`RecoveryRequired: raw_source_selection_changed`, cp1252 encode/decode errors, Windows-invalid file names, optional deps): six test doubles lacked the new seam or had no Console on their fake screen stack and are fixed (Workspace Files claim tests, two `/endpoint` tests, the archive-receipt switcher test, the four `_open_console_settings` doubles); `test_console_settings_disclosure_fields_read_as_sized` and two system-prompt chip tests are timing flakes (alternating A/B, three runs a side: the disclosure case failed in 2 of 3 dev runs and 1 of 3 branch runs; the chip tests pass on re-run). `test_roleplay_writer_startup_failure_releases_fork_transition[constructor]` crashes pytest in teardown on dev and branch alike, so it was run apart. The new test is not in `scripts/ui_pr_gate_census.txt` (neither is TASK-34720's).

**Inventory (AC#1), dev 2ea33145bc.** 118 call sites. U = user-triggered dialog, N = nested sub-dialog (pushed by or over another dialog, or from another screen's flow), S = system prompt (no fresh user activation). Guard: H = shared helper, H* = shared helper added by this task, own = an opener-specific check, - = none.

| Site | Dialog | Class | Guard |
|---|---|---|---|
| chat_screen `_open_console_settings` | ConsoleSettingsModal | U (Settings button, Ctrl+O, palette, /settings, recovery) | H* |
| chat_screen `action_show_workbench_help` | WorkbenchHelpPanel | U (F1) | - |
| chat_screen `action_open_console_session_switcher` | ConsoleSessionSwitcherModal | U (Ctrl+K, palette, /sessions) | H* |
| chat_screen `_open_console_new_endpoint` | ConsoleEndpointTemplateModal | N (over the Settings modal it opened) | own (Settings directly beneath) |
| chat_screen `_open_console_composer_menu` | ConsoleComposerMenuModal | U (☰ button, palette) | H* |
| chat_screen `action_save_console_prompt_draft` | ConsolePromptDraftSaveDialog | U (menu row, palette) | - |
| chat_screen `_open_console_prompt_comparison` | ConsolePromptComparisonModal | U (Review) | - |
| chat_screen `_open_console_generate_image_modal` | ConsoleGenerateImageModal | U (menu row) | - |
| chat_screen `_open_console_retrieval_scope_picker` | ConsoleScopePickerModal | U (Scope segment) | H (TASK-34720) |
| chat_screen `_push_console_inspector` | ConsoleConversationInspector | U (cost segment, Ctrl+Shift+P) | H (TASK-34720) |
| chat_screen `_open_console_character_picker` | ConsoleCharacterPickerModal | U (Assistant segment) | H (TASK-34720) |
| chat_screen `_handle_avatar_view_requested` | ConsoleImageViewerModal | U (rail avatar) | - |
| chat_screen dictionary/world book attach and detach workers (4) | DictionaryPicker, WorldBookPicker | U (rail buttons) | - |
| chat_screen `_open_console_prompt_queue` | ConsolePromptQueueModal | U (queue Manage) | - |
| chat_screen `handle_console_citation_sources` | citation sources modal | U (message Sources) | - |
| chat_screen `_open_console_style_picker_for_insert` | ConsoleStylePickerModal | U (palette) | H* |
| chat_screen `_wait_for_console_screen_result` | video flow pickers/confirms | U first step, N follow-ups | - |
| chat_screen `_console_command_rewind` | ConsoleRewindModal | U (/rewind) | - |
| chat_screen `_handle_console_attach_context` | EnhancedFileOpen | U (Attach, menu row) | - |
| chat_screen `handle_console_turn_file_card_undo_all_requested` | ChangeRevertConfirmModal | U (file card Undo all) | - |
| chat_screen `_summarize_console_range` | summarize preview | N (from the rewind modal) | - |
| chat_screen `_console_side_chat_requested` | ConsoleSideChatModal | U (selection menu) | - |
| chat_screen `_console_review_notes_flow` | ConsoleReviewNotesModal | U (message notes) | - |
| agent `open_held_tool_slots`, `_show_console_agent_run_log_modal`, `open_fleet_progress`, `open_fleet_history` | held slots, run log, fleet progress, fleet history | U | - (run log: own target check) |
| archive `request_conversation_resume` (3) | rename, two confirmations | N (Archive screen's flow) | - |
| archive `_complete_conversation_archive` | WorkspaceArchiveReceiptModal | S (completion receipt) | own (`_archive_screen_current`) |
| archive_recovery `rename` | ConsoleWorkspaceRenameModal | U | - |
| citation_records_question `ask_pending_question` | CitationRecordsQuestionDialog | S (after a reply settles) | own (waits while covered) |
| citation_records_question `_open_from_palette` | CitationRecordsQuestionDialog | U (palette) | - |
| dictation `_stop_console_dictation_body` | retry confirmation | S (transcription failed) | - |
| goals `_open_history`, `_open_setup`; `open_goal`; `build_goals_controller` (push seam) | goal history, setup; goal status | U; N (history row) | - |
| library_policy `open_access` (wiring injects the check) | ConsoleLibraryAccessModal | U (menu Library access…) | H (TASK-34720) |
| markdown_export `save_conversation_markdown` | ConsoleSaveMarkdownModal | U (conversation menu) | - |
| message `handle_console_message_action`, `_open_console_message_edit_modal`, `_open_console_thinking_edit_modal` | Save as, edit, thinking edit | U (message actions) | - |
| message `_offer_captured_note_handoff` | confirmation | S (offer after a capture) | own (Console on top) |
| message_delete `_delete` | ConsoleMessageDeleteReceiptModal | U (Delete's undo receipt) | - |
| model_switcher `_open_switcher` | ConsoleModelPopover (apply) | U (Provider/Model segments, Alt+M, card) | H (was its own TASK-33008.3 check) |
| model_switcher `open_model_picker` | ConsoleModelPopover (pick) | N (over Chat settings) | - |
| prompts `_open_console_prompts_modal` | ConsolePromptsModal | U (menu Prompts…, Improve) | H* |
| prompts `_launch_prompt_application` | PromptVariablesDialog | U (/prompt name), N (picker pick) | - |
| prompts `_open_console_prompt_picker_for_insert` | ConsolePromptPickerModal | U (/prompt, palette) | - |
| prompts `_open_console_prompt_picker_for_apply_system` | ConsolePromptPickerModal | U (/system args fallback) | H* |
| prompts `_open_console_system_prompt_editor` | ConsoleSystemPromptModal | U (segment, palette, /system) | H (TASK-34720) |
| response_rules `open_profile_rules` | ResponseRulesModal | N (Settings screen's F4) | - |
| retrieval `open_library_search` | ConsoleLibrarySearchModal | U (Workbench action) | - |
| review_selection `open_change_review` | ChangeReviewScreen | U (turn card) | - |
| session `_open_console_reaction_picker`, `_open_console_session_rename_modal`, `request_console_chat_fork`, `_await_confirmation` | reactions, rename, fork naming, confirmations | U | - |
| session project-instruction binding/dispatch (4) | ProjectInstructionSetupModal and notices | S (runtime asks) | own (Console-only) |
| tools_inspector_wiring `handle_tool_details_requested` | ConsoleToolDetailsModal | U (rail tool row) | - |
| video `_play_console_video`, `_console_command_stream_video` | VideoPlayerScreen | U | - |
| wiring `_show_console_feedback_comment`, `_present_console_trajectory`, `open_code_review_reports`, `show_manager` and `open_consent` seams | feedback comment, trajectory, review reports, response rules manager, dictation consent | U | - |
| wiring `_wait_for_terminal_screen_result` | terminal confirms, session modal | U (Arm, terminal actions) | - |
| wiring `present_code_review_original` | review original | S (before a verifier starts) | own |
| wiring goals/library-policy push seams | (see goals, library_policy) | - | - |
| workflows `open_history`, `_setup`, `open_detail` | workflow history, setup, status | U (detail also N from history) | setup: own (exclusive worker) |
| workspace `request_workspace_files` -> `open_workspace_files_modal` | ConsoleWorkspaceFilesModal | U (tray Files, workspace menu) | H* (plus its one-visit admission) |
| workspace `_open_console_workspace_switcher` | ConsoleWorkspaceSwitcherModal | U (Alt+W, palette, /workspace, Change) | H* (its `_current()`, now rechecked after the await) |
| workspace `_restore_console_workspace` | rename for Restore as | N (switcher result) | - |
| workspace `_open_console_workspace_rename`, archive confirm, `_create_console_workspace`, `_open_workspace_persona_default`, `_present_console_conversation_appearance_picker`, `open_console_conversation_rename`, `confirm_console_conversation_delete` | rename, archive confirm, create, persona default, appearance, conversation rename/delete | U | - |
| workspace `_open_console_workspace_scope_picker` | ConsoleScopePickerModal | U (workspace menu) | own (exclusive worker) |
| workspace archive receipt | WorkspaceArchiveReceiptModal | S (completion receipt) | own (Console on top) |
| worktree `open_recovery` | WorktreeRecoveryDialog | U (Recover agent work) | - |
| Widgets/Console: capture policy dialog (2), code review modal, conversation inspector (3), exchange export (2), hooks review `_mutate`, prompt queue (2), review notes, session switcher F1, settings endpoint template, video capacity guard, workflow status, response rules (2), trace export (3) | confirmations, pickers, help, sub-editors | N (pushed by the dialog on top) | - |
| Widgets/Console hooks review `request_hook_review`, `project_runtime_hook_review` | ConsoleHooksReviewModal | S (runtime hook review) | own |

**Not done (AC#2/AC#3 gap).** Every U row with "-" above still pushes without the check. They were not in the set this change was scoped to (the openers the TASK-34720 review named, plus the triage's Workspace Files), and AC#4 asks for a Pilot case per newly guarded opener, many of which need a transcript, an agent run, a workflow, a video or a terminal to reach. They need a follow-up task (or this task's ACs narrowed to the named openers by its owner).
<!-- SECTION:NOTES:END -->
