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
- Two controller tests recorded from a chat their helper marks temporary, so they pinned the leak. They now use a saved chat on a real database. The queue and hook tests now use the real history class in place of a stand-in.
- `Tests/UI/test_console_composer_history.py` lacked the `bootstrap_profile` marker its neighbours have; adding it made two tests that errored in setup pass.

Independent review (2026-12-22, head f27d535863) found four problems, all fixed:
- A saved chat that was still loading took over recalled or ghost text from the Temporary Chat. `private_text_added` on the composer marks that text, and the draft switch then leaves it all with the Temporary Chat. Keys typed there are still carried over.
- Swapping the composer's history on every switch lost the unsent draft behind a recall. The recall position and that draft are now banked per chat with its undo history.
- The popup usage cache could match a closed chat's freed history.
- One maintainer document described the old owner.
While fixing these: the final draft sync after a close banked the closed chat's undo text again; it now banks nothing for a closed chat.

Two size-limit rows rose by the added lines (composer +12, session +3).

Not covered: entries already in prompt_history.jsonl carry no chat id, so earlier Temporary Chat prompts cannot be identified and were not removed.

Verified on 2026-12-22 against dev 6527c65bef.
- Running app, sandboxed scratch profile, real keys: after sending in a Temporary Chat, no file in the profile contained the text; Up recalled it in that chat; a normal chat did not offer it; a message sent in the normal chat was recorded.
- Review fixes, same sandboxed profile on top of dev 106ae994d5: unsent drafts behind a recall came back after switching between a saved and a Temporary Chat in both directions. Opening a saved chat with private text in the composer was tested in the mounted Console, not by hand.
- Mounted Console tests in `Tests/UI/test_console_temporary_capture_flow.py`: `test_a_temporary_chats_prompts_stay_in_that_chat`, `test_a_private_prompt_does_not_follow_you_into_a_saved_chat`, `test_the_unsent_draft_behind_a_recall_survives_a_chat_switch`. Closing and saving a Temporary Chat are covered by unit tests in `Tests/Chat/test_prompt_history.py`, not in the running app.
- Related Chat, UI and Backup_Recovery suites, both size ratchets, the ruff and mypy gates and preflight pass, apart from failures also seen on unmodified dev: `test_console_send_records_to_shared_prompt_history`, `test_compact_and_send_lets_the_wake_go_on_after_your_reply`, `test_provider_entry_failure_atomically_settles_durable_owner` and, in `test_hooks_v2_continuations.py`, the plugin-drain, other-root-capacity, lost-scheduler and uncertain-failure tests. The full suite was not run.
<!-- SECTION:NOTES:END -->
