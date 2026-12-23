---
id: TASK-48345
title: Keep Temporary Chat prompts out of the saved prompt history
status: Done
created_date: 2026-12-22 22:05
labels:
- console
- privacy
- bug
priority: high
updated_date: 2026-12-22 23:00
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Temporary Chat promises that it is not saved locally and is lost when its tab closes. Every prompt sent from one was nevertheless appended in full to prompt_history.jsonl, and then offered by Up-arrow recall and ghost text in every other chat. Prompt history (TASK-1364) was added after the audit of what a Temporary Chat can write, and its file is not keyed by a conversation id, so the guard that audit relies on never applied. Owner decision 2026-12-22: Up-arrow should still work inside a Temporary Chat, from memory only, until that chat closes. ADR required: no. Reason: brings one file under the existing Temporary Chat promise; no storage format, dependency or public contract changes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A prompt or command sent from a Temporary Chat is never written to the prompt history file
- [x] #2 Inside that chat, Up/Down recall and ghost text offer its own prompts together with the saved history
- [x] #3 No other chat, saved or temporary, is offered those prompts, including when the chat changes while a recall is still loading
- [x] #4 Closing the chat drops its prompts from memory
- [x] #5 After a Temporary Chat is saved, prompts sent from then on join the saved history and earlier ones are still not written
- [x] #6 Saved chats record and recall prompts as before
- [x] #7 The user guide and the Temporary Chat write audit describe the behaviour
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Map every reader and writer of the prompt history
2. Write failing tests for the history store, the composer race, the command ranking cache and the mounted Console
3. Add an in-memory history owned by the Temporary Chat's session and one lookup that picks the history for a chat
4. Point both controller write paths, command recording and the composer at that lookup, swapping the composer's history on a chat switch
5. Check in the running app on a sandboxed scratch profile that nothing reaches disk
6. Update the user guide and the write audit
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`chat_prompt_history(saved, store, session_id)` in `Chat/prompt_history.py` is the one lookup. It returns the shared file-backed store for a saved chat and a `TemporaryChatHistory` for a temporary one. That object holds the chat's prompts in memory, merges them by time with the saved entries for recall, and lives on `ConsoleChatSession.temporary_prompt_history`, so closing the chat drops it.

- Both controller write paths and command recording use the lookup. The composer is given the active chat's history before its draft is loaded on a switch.
- A recall that finishes after the chat changed is discarded; otherwise it would have put a private prompt in the other chat's draft.
- The command-popup usage cache now keys on the history (weakly, so a closed chat's is not kept or mistaken for a later one) as well as its revision.
- A chat that is gone by the time its send is recorded gets no history at all: whether it was temporary is no longer known.
- The unused duplicate of the history factory in `UI/Console_Modules/prompts.py` was replaced by the per-chat lookup.
- The controller's lookup sits inside the best-effort guard, so a history problem still cannot break an accepted send.
- Two controller tests recorded from a chat their helper marks temporary, so they pinned the leak. They now use a saved chat on a real database. The queue tests now use the real history class in place of a stand-in. The stand-in stays only for `test_hooks_v2_continuations.py`, which this change leaves as it is on dev: CI runs every test in a changed test file, and four tests there already fail on dev (TASK-42249, TASK-42575).
- `Tests/UI/test_console_composer_history.py` lacked the `bootstrap_profile` marker its neighbours have; adding it made two tests that errored in setup pass.

Independent review (2026-12-22, head f27d535863) found four problems, all fixed:
- A saved chat that was still loading took over recalled or ghost text from the Temporary Chat. `private_text_added` on the composer marked that text, and the draft switch then leaves it all with the Temporary Chat. Keys typed there are still carried over.
- Swapping the composer's history on every switch lost the unsent draft behind a recall. The recall position and that draft are now banked per chat with its undo history.
- The popup usage cache could match a closed chat's freed history.
- One maintainer document described the old owner.
While fixing these: the final draft sync after a close banked the closed chat's undo text again; it now banks nothing for a closed chat.

Second review (2026-12-22, head 0b4cb27c24) found five more, all fixed, each with a test that failed first:
- Clicking a tab while a saved chat was still opening cleared `private_text_added`, so the private text moved after all. The click now leaves it alone while a switch is pending.
- Undo and redo in that window put private text back without marking it. They now mark it.
- Accepting a slash completion on a recalled command lost the unsent draft behind the recall.
- A draft emptied while its chat was hidden came back in the middle of a recall, so ghost text stayed off and Up skipped the newest prompt.
- Older bug: after a saved chat failed to open, text typed in the Temporary Chat moved to the next chat when it closed. The switch snapshot is now dropped when the opening ends.

`test_console_send_records_to_shared_prompt_history` had failed on dev because its set-up no longer sent anything. Rebuilt on a working Console, it exposed a real bug: an accepted send left the recall position where it was, so the next Up skipped prompts. An accepted send now ends the recall. The prompt-picker focus colour test now expects the colour TASK-36479 introduced.

Third review (2026-12-22, head 73c06d44df) found two, both caused by the second round's fixes and both fixed with a test that failed first:
- An open that ended while a handoff's new chat still waited for its draft swap dropped that chat's switch snapshot, and the text typed for it was lost. The snapshot now goes only when the visible draft already belongs to the active chat.
- Accepting a picture ran the same projection as an accepted send, so it ended a recall and dropped the unsent draft behind it. Only an accepted send now ends the recall.

Fourth review (2026-12-22, head d6ee6de129) found nothing wrong with the third round's fixes and five more gaps, all also on dev. Four are fixed, each with a test that failed first:
- With tab presses queued behind other work, a second tab click cleared the mark on private text, and the first press then moved that text into the saved chat. The mark is now a count (`private_text_serial`), kept in each switch snapshot and click record and never reset.
- Recording any prompt dropped the unsent draft behind a recall, so a queued send, or a send in another saved chat, lost it. Recording no longer touches that draft; the next Up at the live draft replaces it.
- A recalled slash command that ran did not end the recall, so the next Up skipped the newest prompt.
- Dictation that ended in a hidden chat dropped the draft behind that chat's recall.

The fifth, fixed at the owner's request: a rebuilt Console lost the draft behind a recall. An ordinary trip to another screen keeps the Console and never lost it; the screen is rebuilt when the runtime changes between local and server mode, or after it has failed. Each chat now holds its place in the recall (`ConsoleChatSession.composer_recall`, memory only, gone when the chat closes), saved as the Console is left. The new screen uses it only if the draft still belongs to that recall. A Console that crashes while it is showing saves nothing, so there the draft is still lost. Undo history is still not carried over.

Fifth review (2026-12-22, the uncommitted fixes above) found no way for private text to reach disk or another chat. Its findings are fixed:
- Dictation ending in a hidden chat revived a recall that a send had already ended, so Down replaced the dictated words with an old draft. Whether a recall still belongs to a draft is now decided in one place (`banked_recall`).
- The kept recall could outlive its use and bring back a sent draft after a crash. It is dropped once adopted, and when the same Console is shown again.
- Keys typed while leaving a chat cost a rebuilt Console the draft. It now follows the same rule as a chat switch.
- A prompt inserted in place of a recalled command and a finished image edit kept the recall position. `clear_draft` now ends the recall itself; only the clears that Ctrl+Z undoes keep it.
- Append and Impersonate into a hidden chat dropped its recall, like dictation (`write_hidden_draft`).
- A prompt still being read when the chat was switched or the draft edited could be loaded over the newer text.
- The command test ran no command; it now sends `/help prefill`.

Sixth review (2026-12-23, same uncommitted fixes) found no privacy problem, two existing tests the fifth round had broken (Impersonate, and the import census for image styles) and one loss it had added: "Save draft and clear" ended the recall, so the draft behind it was gone. All fixed; that clear can now also be undone. Picking an image style is one undo step and keeps the recall. Tests were added for the fixes that had none; the finished image edit is covered only through `clear_draft`.

Added at the owner's request (2026-12-23): text typed after clearing a recalled prompt, or an edited recalled prompt, was lost on the next Up. As in a shell, it now stays in that prompt's place until the recall ends (a send, or a clear Ctrl+Z cannot undo), so Up and Down reach both it and the unsent draft. It is kept with the recall across chat switches and a rebuilt Console, in memory only.

Review of that change (2026-12-23) found eight small points, most of them older gaps beside it. Fixed: text sent while Up or Down moved on is no longer offered as unsent; a chat's own unsent text brought back during a tab switch stays with that chat; a successful `/omfg` and a held send accepted from its card end the recall.

Left as they are: typed text that matches a past prompt is not kept in place, because the history already offers it. While text typed in a recalled prompt's place is kept, a prompt recorded meanwhile by another chat is hidden behind it until the recall ends; nothing is lost. If you add to a sent message and press Up before it is accepted, the whole text, sent part included, stays as unsent. No worse than on dev: a failed `/generate-image` or `/generate-video`, or a refused `! ` command, puts its command back without the draft behind the recall, and a Console recomposed in place (when its staged-evidence area is missing) starts without one.

Size-limit rows rose by the added lines (composer +89, session +79, run controls +1, store to 22412).

Not covered: entries already in prompt_history.jsonl carry no chat id, so earlier Temporary Chat prompts cannot be identified and were not removed.

Verified on 2026-12-22 against dev 6527c65bef.
- Running app, sandboxed scratch profile, real keys: after sending in a Temporary Chat, no file in the profile contained the text; Up recalled it in that chat; a normal chat did not offer it; a message sent in the normal chat was recorded.
- Review fixes, same sandboxed profile on top of dev 106ae994d5: unsent drafts behind a recall came back after switching between a saved and a Temporary Chat in both directions. Second-review fixes, same profile: Up after sending a recalled prompt starts from the newest one, and opening a saved chat without a tab from a Temporary Chat left the saved chat's draft empty and no file with the private text. Third-review fixes, same profile: after an accepted send Up starts from the newest prompt, the unsent draft behind a recall survived switching to a saved chat and back, and no file contained the private text. Fourth-review fixes, same profile: the unsent draft behind a recall survived a trip to Library and back. Sixth-review fixes, same profile: Up then Down brought back the unsent draft, and after a recalled `/help` ran, Up started from the newest prompt. Typed-text fix (2026-12-23), same profile: text typed after Up and Ctrl+U, and the first unsent draft, both came back with Up and Down; after the send only the history offered the sent text. The narrow races while a saved chat is still loading were tested in the mounted Console, not by hand.
- Mounted Console tests in `Tests/UI/test_console_temporary_capture_flow.py`: `test_a_temporary_chats_prompts_stay_in_that_chat`, `test_a_private_prompt_does_not_follow_you_into_a_saved_chat`, `test_text_typed_after_a_failed_open_does_not_move_to_the_next_chat`, `test_the_unsent_draft_behind_a_recall_survives_a_chat_switch`, `test_an_open_that_ends_keeps_what_was_typed_for_another_new_chat`, `test_accepting_a_picture_keeps_the_text_typed_after_it`, `test_a_second_tab_click_does_not_release_a_temporary_chats_prompt`, `test_a_temporary_prompt_recorded_meanwhile_keeps_the_recalled_draft`, `test_a_command_that_ran_ends_its_recall`, `test_dictation_into_a_hidden_chat_keeps_its_recalled_draft`, `test_the_unsent_draft_behind_a_recall_survives_a_rebuilt_console`, `test_showing_the_same_console_again_drops_the_kept_recall`. The fifth- and sixth-review fixes are covered without a mounted Console in `Tests/UI/test_console_composer_history.py`. Closing and saving a Temporary Chat are covered by unit tests in `Tests/Chat/test_prompt_history.py`, not in the running app.
- Related Chat, UI and Backup_Recovery suites, both size ratchets, the ruff and mypy gates and preflight pass, apart from failures also seen on unmodified dev: `test_console_undo_after_accepted_send_does_not_resurrect_sent_content`, `test_console_mount_refreshes_never_wait_for_a_config_rebuild` (timeouts on a loaded machine), `test_raw_refusal_during_switch_settle_preserves_both_session_drafts`, `test_agents_panel_forms_count_until_saved_or_reloaded`, `test_workspace_card_forms_and_picks_count_until_applied`, `test_compact_and_send_lets_the_wake_go_on_after_your_reply`, `test_provider_entry_failure_atomically_settles_durable_owner` and, in `test_hooks_v2_continuations.py`, the plugin-drain, other-root-capacity, lost-scheduler and uncertain-failure tests. The full suite was not run.
<!-- SECTION:NOTES:END -->
