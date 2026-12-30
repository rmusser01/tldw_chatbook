---
id: TASK-64631
title: A character swapped into a saved chat is lost on reopening
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 03:30'
updated_date: '2026-12-30 03:30'
labels:
  - console
  - characters
  - bug
dependencies:
  - TASK-64511
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Choosing Swap in this chat in a saved Console chat saves the new character's prompt but not which character it is. When the chat is opened again it belongs to the old character, or to the old persona, and shows its name while it uses the new character's prompt template. Found in the review of TASK-64511.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A character swapped into a saved character, persona or plain chat is still that chat's character after reopening, and a new display name is then saved in its prompt
- [x] #2 The same holds for a character name with double spaces or more than 180 characters
- [x] #3 A swap in a chat that was not sent yet is saved, with and without a greeting
- [x] #4 When the new character cannot be saved, the user is warned and the saved chat stays completely on its old one
- [x] #5 The settings of an open chat name the new character right after a swap
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real swap method, the real store and a SQLite file, reopening each chat in a second store.
2. Save the character in the same write as the roleplay context, and clear the persona's memory mode on a swap.
3. Run the store, settings, persistence and Console UI tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A swap changed the character only in the open chat and saved the new prompt template and name. The conversation row kept the old character or persona.

- `update_conversation_roleplay_context` takes the character's local id and saves it in the same write as the context. The store sends it with every context write of a character chat, not only a swap, so that a later save completes a swap that could not be saved.
- A swap clears the persona's memory mode. The database refuses it on a character chat, so the first message after a swap in an unsent persona chat was refused, or the swap itself when the character had a greeting. This is probably also the cause of TASK-34100.16.1.5.4, which stays open: its workspace flow was not repeated.
- A swap updates the character's label in the chat's settings, which showed the old character until the chat was reopened. It also always counts as an identity change, so that an older pending save cannot undo it.

The prompt is a second write. If only that one fails, the chat has the new character with the old prompt, the user is warned, and reopening corrects the prompt.

Not changed: chats swapped before this fix keep the old character, because the new one's id was never saved, and a swap does not rename the chat.

Files: `console_chat_store.py` (+9 lines), `chat_persistence_service.py`, `UI/Console_Modules/session.py` (+1 line); both size limits raised by exactly that. Tests: `Tests/Chat/test_console_character_swap_saved.py`.
<!-- SECTION:NOTES:END -->
