---
id: TASK-76327
title: Deletes and branch switches made while a temporary chat is saved are lost
status: Done
assignee:
- '@claude'
created_date: '2026-12-31 16:45'
labels:
- bug
- console
priority: high
dependencies:
- TASK-75683
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Saving a temporary Console chat writes the rows it read at its start, on its own thread, while the Console stays live. A delete made meanwhile is missing from the saved copy, so the deleted messages come back when the chat is reopened. A branch switch made meanwhile is lost the same way. Separately, a delete above a reply that is still being written removes that reply in a temporary chat; a saved chat refuses it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A delete, or a Resend that first deletes a reply, made while a temporary chat is being saved is refused with a reason, and nothing is removed
- [x] #2 A save that starts during a delete stores the chat without the deleted messages
- [x] #3 An Undo made while the chat is being saved can be tried again, and an Undo after the save never shows messages the saved chat does not hold
- [x] #4 A branch switch made while a temporary chat is being saved is kept: the saved chat reopens on that branch
- [x] #5 A rewind to the first prompt, made before or during the save, is kept as well
- [x] #6 A delete above a reply that is still being written is refused in a temporary chat, as in a saved one, and the chat can still be saved afterwards
<!-- AC:END -->

## Implementation Plan

1. Reproduce each gap on a real database with the save held where it has read the rows.
2. Give a temporary chat's delete and Undo the two checks an edit already has (TASK-75683), in one step without a wait in between.
3. Let the save store the branch in view when it changed since the save began, and keep a switch from falling between the save's two steps.
4. Added after the review: store a rewind to the first prompt, which has no message in view.
5. Cover the mounted Console, update the guide, and run the delete, branch and temporary-chat suites.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A temporary chat's saved copy now holds what the screen shows, whatever the user does to it during the save.

- **Delete:** refused during the save with "This chat is being saved. Try again in a moment.". A temporary chat has nothing to write, so its delete now runs in one step (`delete_subtree_for_undo`) under the save's lock. Before, it waited for another thread, and a save could start in between. A Resend that first clears a message has the same check.
- **Undo:** refused during the save, and can be tried again. After the save it is refused for good, because nothing would write the restored messages.
- **Branch switch:** not refused. When the save ends it stores the branch then in view (`store_position_in_view`). `set_active_leaf` holds the save's lock for a temporary chat (`change_ordered_with_save`), so a switch cannot fall between the save's last two steps.
- **Rewind to the first prompt:** that position has no message in view, so the save has to name the prompt. The session remembers it. A rewind made before the save was lost too; it is kept now.
- **Delete above a running reply:** refused with the check an edit already had, now named `refuse_change_above_running_turn`.

Internal deletes through `store.delete_message` are not checked. They remove a question that was not accepted yet, which a save leaves out.

Known limits: the position is written while the save's lock is held, so a busy database can hold up the Console as it does for a switch in a saved chat. If that write fails it is logged, and the chat reopens on the branch in view when the save began. A summary made with "Summarize up to here" during a save looks lost in the same way; found by reading, not reproduced.

Builds on TASK-75683 (PR 4693).

Changed: `console_message_delete.py`, `console_branch_cursor.py`, `console_ephemeral.py`, `console_turn_resend.py`, `console_chat_store.py`, the guide pages `chat-basics.md` and `branching-and-rewind.md`, and tests.
<!-- SECTION:NOTES:END -->
