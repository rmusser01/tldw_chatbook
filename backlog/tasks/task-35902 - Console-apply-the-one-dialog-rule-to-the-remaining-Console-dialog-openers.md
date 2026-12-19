---
id: TASK-35902
title: 'Console: apply the one-dialog rule to the remaining Console dialog openers'
status: Done
assignee: []
created_date: '2026-10-21 01:25'
updated_date: '2026-12-17 23:14'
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
- [x] #2 However many activations of each opener this task guards (the composer menu with its Prompts… and Improve current draft rows, the `/system <args>` picker fallback, the image-style picker, the session switcher, the workspace switcher, Chat settings and Workspace Files) arrive together, at most one of its dialogs opens, and it opens again once that dialog closes. Narrowed by the owner on 2026-12-17; the remaining user-triggered openers are TASK-35902.1
- [x] #3 The openers this task guards, the ones TASK-34720 guarded and Switch model check through one shared helper. Narrowed by the owner on 2026-12-17; the remaining user-triggered openers are TASK-35902.1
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
**Summary.** One shared helper, `ChatScreen._console_may_open_dialog()` (next to `_owns_console_screen_stack()`), now carries the one-dialog rule. The TASK-34720 openers and Switch model check through it, and eight more openers do so right before their push: the composer menu, the Prompts modal (Prompts… and Improve current draft), the `/system <args>` prompt-picker fallback, the image-style picker, the session switcher, the workspace switcher, Chat settings and Workspace Files. Nested sub-dialogs and system prompts are left alone. A dialog's own button that opens one of these over it names itself: `_console_may_open_dialog(over=dialog)` requires that dialog on top instead of the Console (PR #4159 review: Prompts' **Configure provider / model** must still open Chat settings over Prompts). About fifty other user-triggered openers found by the inventory still push without the check (listed below). They are TASK-35902.1 (owner decision below).

**Where each check sits.** Always the last statement before the push, after every await: Chat settings checks after its context/model discovery awaits (beside the TASK-36534 backstop), against `over` when its caller passes one (`_open_console_provider_recovery(over=)` and `retry_console_connection(over=)` pass it through); the session switcher checks at the top of its action, which has no await before the push; the workspace switcher's `_current()` uses the helper and is re-run after its SSH-chip read (it used to check only before that await); Workspace Files checks inside its admission lock, before it records the visit, so a refusal leaves no stale ledger and its one-visit-per-workspace admission is unchanged; the `/system <args>` picker checks after the command's name resolution. A refused request is silent, as in TASK-34720, except Switch model's **More settings…** hand-off: it runs after Switch model closes, and when Chat settings does not open (a dialog covered the Console during discovery, for one) a notice says the Switch model changes weren't applied, since its unsaved draft is gone.

**Files.** `tldw_chatbook/UI/Screens/chat_screen.py` (helper with `over`; checks in `_open_console_settings`, `action_open_console_session_switcher`, `_open_console_composer_menu`, `_open_console_style_picker_for_insert`; `over` through `_open_console_provider_recovery`; the More settings notice; the three TASK-34720 guards renamed to the helper), `UI/Console_Modules/prompts.py` (Prompts modal and its `configure_provider` wrapper, `/system` picker, system prompt editor), `UI/Console_Modules/connection_probe.py` (`over` through the retry recovery), `UI/Console_Modules/workspace.py` (switcher, Files; two missing constructor `Args:` lines), `UI/Console_Modules/wiring.py` (Library access gets the helper), `UI/Console_Modules/model_switcher.py` (Switch model), `Tests/UI/test_console_one_dialog_rule.py` (new), test doubles given the new seam or an uncovered screen stack (`Tests/UI/test_chat_screen_console_inspector_loader.py`, `Tests/UI/test_console_model_apply_chips.py`, `Tests/UI/test_console_workspace_controller.py` (also a `_session` with TASK-35310's activation window, red on dev since `b6859aee5f`), `Tests/UI/test_workspace_archive_async_completion.py`, five constructor-free doubles in `Tests/UI/test_console_session_settings.py`), `Tests/UI/test_console_prompts_controller.py` and `Tests/UI/test_console_workbench_contract.py` (the recovery is now called with `over=` the Prompts dialog), `Tests/Architecture/test_screen_size_ratchet.py` (chat_screen 24686/744 -> 24714/745, exact; dev 87e7233194 measures 24678/744), `Docs/User_Guide/console.md` (the openers sentence, scoped to dialogs you have open, and the More settings notice). `workspace.py` grows 6 lines and is at its row (9230 of 9230).

**Test.** `Tests/UI/test_console_one_dialog_rule.py::test_a_burst_of_one_console_dialog_trigger_opens_one_dialog`, eight cases on the real ChatScreen (`ConsoleHarness`, `_configure_native_ready_console`, TASK-34720's `_settle`/`_dialogs_over`): four activations back to back -> exactly one dialog of the type; Escape; a test cover dialog up -> four activations open nothing over it; cover popped -> one activation reopens it. The workspace switcher case holds its SSH-chip read (the real function runs after the hold) and covers the Console while it waits, because its old check already refused a cover that was up before the request; Workspace Files holds `_resolve_workspace_files_visit` and `/system` its prompt-name lookup the same way, so a check moved before those awaits fails (mutation-checked). Two more cases: Prompts' **Configure provider / model** opens Chat settings over Prompts, and a Switch model More settings hand-off refused by a cover (held in model discovery) shows its notice and opens nothing. On unchanged origin/dev code all eight fail (composer menu, Prompts, style picker, session switcher and Chat settings stack four dialogs; the `/system` picker, workspace switcher and Workspace Files open over the cover); with the fix all eight pass. Run details are in the verification paragraph below.

**Verification (2026-12-11, branch on dev 2ea33145bc, Windows, private-profile pytest, `-n 2`).** New test: with the five product files restored from 2ea33145bc, 8 failed (five stacked four dialogs, three opened over the cover); with the change, 8 passed (147 s). Size ratchets 240 passed; ruff gate RATCHET OK; `check_markup_interpolation.py` OK; `preflight.sh` passes every check except Canvas Mermaid assets (a vendored-asset integrity mismatch in files this change does not touch; known to fail on this machine's Python 3.12.10). Suites that reach these openers or their doubles (42 files, over 1,900 tests: the opener, settings, prompts, workspace, switcher, model and modal-dismissal suites) were run with the change, and every failing node was re-run with dev's product code. All but these failed on dev too, for causes local to this machine (`RecoveryRequired: raw_source_selection_changed`, cp1252 encode/decode errors, Windows-invalid file names, optional deps): six test doubles lacked the new seam or had no Console on their fake screen stack and are fixed (Workspace Files claim tests, two `/endpoint` tests, the archive-receipt switcher test, the four `_open_console_settings` doubles); `test_console_settings_disclosure_fields_read_as_sized` and two system-prompt chip tests are timing flakes (alternating A/B, three runs a side: the disclosure case failed in 2 of 3 dev runs and 1 of 3 branch runs; the chip tests pass on re-run). `test_roleplay_writer_startup_failure_releases_fork_transition[constructor]` crashes pytest in teardown on dev and branch alike, so it was run apart. The new test is not in `scripts/ui_pr_gate_census.txt` (neither is TASK-34720's).

**Nested callers swept (PR #4159 review, 2026-12-12).** Review pass 1 found that Prompts' **Configure provider / model** did nothing: the Prompts dialog calls the provider recovery while it is still open, and the recovery reaches `_open_console_settings`, whose new check refused because Prompts was on top (every earlier test of that path mocked the recovery). Now Prompts passes a `configure_provider` wrapper that calls the screen's current recovery with `over=` the Prompts dialog, and `_open_console_provider_recovery`, `retry_console_connection` and `_open_console_settings` pass it on to the check. Checked for the same shape, every caller of the eight openers and of their wrappers (`_open_console_provider_recovery`, `retry_console_connection`, `on_console_settings_open`, the `settings` and `provider-recovery` Workbench actions):
- Callables handed to a pushed dialog: only `ConsolePromptsModal(configure_provider=)` reaches one of the eight. The guarded dialogs' other constructor callables (session switcher `on_full_search`, history/character loaders, `character_open_library`; Chat settings `open_response_rules`, `model_picker` (pick mode, unguarded), testers) reach none.
- Widgets that call or post to them (`ConsoleControlBar(on_sidebar_toggle_requested=)`, the settings summary button, the trace recovery card's Change policy, `WorkbenchActionRequested` from the Workbench widgets, control bar, composer bar, transcript and setup card, the workspace tray's Files request, the workspace row menu (mounted inline on the ChatScreen) and the character-context hand-off to the session switcher (left rail)) all live inside the ChatScreen. A message posted inside a pushed dialog bubbles to that dialog's screen and the app, never to ChatScreen's handlers, so these act only on an uncovered Console.
- Dismiss callbacks (composer menu rows, the workspace archive receipt's View, the restore-failure reopen of the workspace switcher) and palette commands run after Textual has popped the dialog (`ResultCallback` uses `call_next`; `pop_screen` removes the screen at once; the palette dismisses before `call_later`).
- Switch model's More settings hand-off runs after Switch model closes, so it is not nested; it now notifies when refused (review item 2).
- From Prompts while the first-run card blocks, the recovery would take `open_card_recovery_switcher`, which has no `over` and is refused under a dialog, as on dev. Review pass 2 measured that this cannot be reached. Prompts opens only from the composer menu. While the card blocks, a Pilot probe (blocked OpenAI key, 160x45) found the ☰ button under the card: `get_widget_at` returns `ConsoleSetupModal`, and a click opens nothing. Tab, Shift+Tab, F6 and Ctrl+Shift+F only cycle the card's three actions. The palette's composer-menu entry and its per-action entries both return while the card blocks. So it is left as is. Not produced: the card starting to block under an already open Prompts, in a never-sent chat whose provider turns blocked while Prompts is up. That click would do nothing, as on dev.
- `Docs/User_Guide/console.md` now says Prompts stays beneath Chat settings *when* the button opens Chat settings. With a missing key, the same button takes `open_provider_setup` (Settings ▸ Providers & Models; read, not driven), which the old sentence overpromised.

**Verification, review round (2026-12-12, branch on dev 87e7233194, Windows, private-profile pytest, `-n 2`, loaded machine).** `test_console_one_dialog_rule.py`: 10 passed. With the five product files restored from the previous head 360f0707d6: the Prompts case (timed out waiting for Chat settings) and the hand-off case (no notice) failed, the 8 burst cases passed. With the Files and `/system` checks moved before their awaits (a mutation run): both held cases failed with `opened over a dialog: ['_Cover', ...]`. `test_console_workspace_controller.py`, `test_console_prompts_controller.py` and `test_console_workbench_contract.py`: 234 passed, 12 failed on the first run. Three prompts improvement cases failed on dev too (the gateway double lacked `cached_context_window`) and pass with that repair. The other nine are load flakes. Re-runs and alternating A/B, three rounds a side, found:
- `test_mounted_failed_open_repaints_prior_and_forces_composer` failed 4 of 9 case-runs on dev and 3 of 9 on the branch.
- `test_console_empty_transcript_provider_recovery_label_matches_setup_blocker` failed 1 of 3 on each side.
- `test_console_active_stream_sync_skips_unchanged_chrome_and_inspector` failed 2 of 3 on dev and 1 of 3 on the branch.
- The `[replace_snapshot]` chip case failed on dev's re-run.
- The rest passed on re-run.

18 more files reach the changed seams: recovery, setup card, endpoint discovery, Switch model entry points and switcher, unsaved guard, retention, trace recovery, internals, archive flow, rename, switcher modes, decision-card hotkeys, inspector loader, archive completion, model chips, Prompts modal, character activation. They gave 614 passed, 24 failed. Re-run with dev's product files, 19 of those 24 failed on dev too. The sets differ by one node each way:
- `test_set_up_provider_opens_on_the_provider_whose_key_is_exported` failed only on dev.
- `test_console_large_paste_collapse_can_be_disabled_from_config[False]` failed only on the branch. Its two variants take turns failing on both sides (3 of 4 variant-runs per side over two rounds).

The whole `Tests/Architecture`: 1545 passed, 63 failed. Re-run with every PR file restored to dev and the new test removed, 62 failed identically (Windows paths and cp1252, venv symlinks, recovery-entrypoint subprocesses, dev's own watchlists module growth and `_post_mount_failed` app lookup). The 63rd is `test_chat_screen_remains_within_reviewed_projection_without_ratchet_raise`, which pins the chat_screen row by value. It had been red on this branch since its first commit, and its `LIVE_RATCHET_ROW` now moves with the row. Other checks:
- ruff gate: RATCHET OK, 1065 findings against a baseline of 1099.
- `ruff format`: no new drift (each changed file has dev's hunk count).
- `check_markup_interpolation.py`: OK.
- backlog checks: OK.
- `preflight.sh`: fails only the Canvas Mermaid assets check, as before.

**Verification, review pass 2 (2026-12-12, same base, Windows, private-profile pytest).**
- `test_console_one_dialog_rule.py`: 16 passed (`-n 2`). That is the 10 earlier tests plus two new fake-stack unit tests: `test_a_dialogs_own_opener_opens_only_while_that_dialog_is_on_top` (4 cases: `[console, prompts]` True; `[console, prompts, other]`, `[console]` and empty False) and `test_without_over_the_console_must_own_the_stack` (2 cases).
- With the helper mutated to `over in self.app.screen_stack`, `[covered-by-another]` failed.
- No product file changed, so the ratchet rows stay 24714/745.
- Checks: ruff gate RATCHET OK (1065 against 1099); `ruff check` and `ruff format --check` clean on the test file; markup check OK; backlog checks OK.

**Inventory (AC#1), dev 2ea33145bc.** 118 call sites. U = user-triggered dialog, N = nested sub-dialog (pushed by or over another dialog, or from another screen's flow), S = system prompt (no fresh user activation). Guard: H = shared helper, H* = shared helper added by this task, own = an opener-specific check, - = none.

| Site | Dialog | Class | Guard |
|---|---|---|---|
| chat_screen `_open_console_settings` | ConsoleSettingsModal | U (Settings button, Ctrl+O, palette, /settings, recovery, Switch model's More settings); N from Prompts' Configure provider / model (recovery or retry with `over=` Prompts) | H* (`over` for the nested caller) |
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

**Owner decision (2026-12-17): merge + follow-up.** Every U row with "-" above still pushes without the check. They were not in the set this change was scoped to (the openers the TASK-34720 review named, plus the triage's Workspace Files), and AC#4 asks for a Pilot case per newly guarded opener, many of which need a transcript, an agent run, a workflow, a video or a terminal to reach. The owner chose to merge this PR and move them to a follow-up, so AC#2 and AC#3 are narrowed to the openers this task guards and TASK-35902.1 takes the rest. TASK-35902.1 also takes:
- the push sites dev added after this inventory. The PR #4159 review found four: the `/reasoning-prefill` editor, the skill cost dialog, the side-chat retention prompt and the folder access review.
- laning this task's burst test and TASK-34720's in the UI PR gate census.

**Rebase and review minors (2026-12-17, PR #4159 burn-down, macOS, run.sh).**
- Rebased onto dev 4b2bd65944. The only conflict was `_open_switcher`, where dev's 1d0095203d had added a `parent_modal` branch for the reasoning-prefill hand-off.
  - That branch now checks through `_console_may_open_dialog(parent_modal)`, keeping dev's extra condition that the Console is still on the stack. No behaviour change.
- The chat_screen row is the exact measurement, 24690/745 (dev measures 24654/744; this task adds 36 lines and 1 method). `LIVE_RATCHET_ROW` moves with it.
- The User Guide now says the `/system <name>` picker opens when no saved prompt matches the name, or when more than one does.
- PR #4159 review round 1 verdict: Ready to merge, with 0 Critical and 0 Important findings. Both of its Minors are fixed (the `_open_switcher` branch and the User Guide sentence above).
- Rebased again onto dev 5fa465ad9c; the rebase was clean.
- The burst test's Workspace Files case failed once at load ~90 (`assert ConsoleWorkspaceFilesModal() is ChatScreen`): the held call outlived the fixed settle, so the opener checked after the cover was gone. The covered case now waits for every held call to return before it asserts.
  - Red: with a 3 s delay in the held call and the Files check removed, the old test passed and the new one failed (`opened over a dialog`).
  - Green: with the check restored and the delay kept, all three held cases pass.
<!-- SECTION:NOTES:END -->
