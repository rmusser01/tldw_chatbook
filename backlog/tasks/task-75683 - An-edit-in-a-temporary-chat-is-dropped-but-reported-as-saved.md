---
id: TASK-75683
title: An edit in a temporary chat is dropped but reported as saved
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 21:30'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Editing a message in a temporary Console chat changes nothing, yet the Console says "Edited message.". Ratings are lost the same way. A temporary chat stores nothing, and the store took "nothing written" for a write the database refused. It happens whenever a database is attached, which is always the case in the app. Older tests ran without one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An edited question, reply or reply variant in a temporary chat keeps its new text
- [x] #2 A rating in a temporary chat is kept
- [x] #3 Saving the temporary chat afterwards saves the edited text and the rating
- [x] #4 A saved chat whose write fails keeps its old text and rating, and the Console says so instead of "Edited message."
- [x] #5 An edit, a rating or a thinking edit made while the temporary chat is being saved is refused with a reason, not lost
- [x] #6 An edit above a reply that is still being written is refused in a temporary chat, as in a saved one
- [x] #7 A temporary chat with a learned response rule can still be saved after an edit removed the reply the rule came from
<!-- AC:END -->

## Implementation Plan

1. Reproduce with a real database: in the store, and through the edit window of the mounted Console.
2. Let the one function that writes an existing message report success for a temporary chat.
3. Refuse the three changes a user can make to a message while the chat's save is running.
4. Check the result in the edit window and the rating action before confirming it.
5. Added after the review: refuse an edit above a running turn, and tell the rule store which replies an edit removed.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Edits and ratings in a temporary chat are now kept, and saved if the chat is saved later.

- **Cause:** `_persist_existing_message` answered "not written" for every message of a temporary chat, and its callers took that as a refused write. It now answers yes for a temporary chat, because there is nothing to write. This one line covers edits, ratings and reply variants. A saved chat still refuses.
- **During a save:** the save writes the rows it read at its start, on its own thread. An edit, a rating or a thinking edit made meanwhile is refused with "This chat is being saved. Try again in a moment.". The change holds the save's lock (`message_change_outside_save`), so a save starts before or after it.
- **Two effects of edits that now work,** both found in the review. An edit removes the messages below it. In a temporary chat that could remove a reply still being written, and the chat could then no longer be saved; it is refused now (`refuse_edit_above_running_turn`). It could also remove the reply a response rule was learned from, which made every later save fail; the rule store is told now, as it already was for a delete.
- **Console:** the edit window and the rating action compare the stored result before they confirm it, and report a database error instead of letting it escape. The two new log lines name only the error type.
- **Callers checked:** thinking edits were not lost, except during a save. The paths that finish a reply return earlier for a temporary chat, or ignore the answer.

Not changed: a delete or a branch switch made while a temporary chat is being saved, and a delete above a running reply in a temporary chat, look to have the same gaps. Found by reading, not reproduced.

Changed: `console_chat_store.py`, `console_ephemeral.py`, `UI/Console_Modules/message.py`, the guide page `branching-and-rewind.md`, and tests.
<!-- SECTION:NOTES:END -->
