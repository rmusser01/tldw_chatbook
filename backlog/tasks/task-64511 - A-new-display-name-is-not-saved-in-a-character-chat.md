---
id: TASK-64511
title: A new display name is not saved in a character chat
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:55'
updated_date: '2026-12-29 23:55'
labels:
  - console
  - bug
dependencies:
  - TASK-64391
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After the user changes their global display name, an open character chat shows the new name in its system prompt, but the change is refused when it is saved. The user is told it may not survive reopening. The refusal happens because the chat was saved without its character's name at the first send or fork. A related fault: a temporary chat cannot be saved at all if the character's name has double spaces or is longer than 180 characters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A new global display name is saved in the system prompt of a sent character chat, and is there after reopening
- [x] #2 The same holds for a saved fork of a character chat
- [x] #3 The same holds for chats that were saved without the character's name before this change
- [x] #4 A character name with double spaces or more than 180 characters refuses no send, fork or save of a temporary chat
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real store and a SQLite file, reopening each chat in a second store.
2. Build the context of the first send and of a fork with `session_roleplay_context`, which leaves out a name that cannot be saved.
3. Let a system prompt write pass its check when the saved context has no character name.
4. Run the store, fork, promotion and persistence tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A system prompt write is refused when the saved roleplay context differs from the live one. The first send and a fork saved the context without the character's name, so the two always differed. A character with a greeting was not affected: the greeting saves the chat, name included, before the first send.

- The first send and `_fork_conversation_kwargs` now use `session_roleplay_context`, so all places that save a chat store the same context.
- `session_roleplay_context` leaves out a name that the saved context cannot hold. `merge_console_roleplay_context` still raises for one. This also fixes saving a temporary chat, which failed with a `ValueError` for such a name.
- `update_conversation_system_prompt` accepts a saved context without a character name, so chats saved before this change take a new display name too.

The write is still refused when another name is saved. Ignoring the name altogether would also have helped after a character is renamed, but review showed that a swapped character looks the same: a swap does not save the new character's id, so on reopening the old character's name would replace the right one in the saved prompt.

Files: `console_chat_store.py` (4 lines shorter, size limit lowered), `console_chat_fork.py`, `console_roleplay_metadata.py`, `chat_persistence_service.py`. Tests: `Tests/Chat/test_console_character_name_saved.py`.
<!-- SECTION:NOTES:END -->
