---
id: TASK-54719
title: Saving a temporary chat fails after a message in it was deleted
status: Done
assignee:
- '@claude'
created_date: '2026-12-28 20:00'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary chat keeps a record of the mix-ins used for each reply. When a question or its reply is deleted, that record stays and names a message that no longer exists. Saving the chat then fails, and fails again each time, so the user cannot keep the chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The mix-in record of a deleted question or reply no longer stops a temporary chat from being saved
- [x] #2 The saved chat keeps the mix-in records of the turns that remain
- [x] #3 A delete that was undone before the save loses no record
- [x] #4 A temporary chat can be saved after Resend replaced a stopped reply or a question cancelled in the folder picker
- [x] #5 A temporary fork can be saved after a message copied into it was deleted
<!-- AC:END -->

## Implementation Plan

1. Reproduce each case with a test that goes through real sends, the delete and the save.
2. At the save, leave out records of messages that are gone, and links to those records.
3. Leave the records in the open chat, because Undo can bring the message back until the save.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A temporary chat can be saved again after a message in it was deleted. The save now leaves out each mix-in record whose question or reply is gone, and clears a link to a record that is left out. The records of the turns that remain are saved as before.

**Why at the save and not at the delete.** The Console's Delete offers Undo, and a restored message needs its record. Forking a temporary chat also refuses a record whose predecessor is missing.

**Why links are cleared.** Resend and Regenerate link the new record to the one of the reply they replace. Without that one, the new record would be refused too.

**Forks.** A temporary fork holds the records of its copied turns as history, and failed in the same way. The history is cut to the messages that are still there with the existing `MixinForkState.remap`.

**Folder picker.** After Cancel the question keeps its failed reply. Resend is offered once that reply is deleted, and that delete left the record behind.

**Evidence.** The new tests go through real sends, the delete and the save. The delete, Resend and fork cases failed on dev 097186b3c3 with `mixin_native_anchor_missing` or `mixin_anchor_ownership`, and pass now. Undo passed before and after. The Regenerate cases were added after that run and were only run with the fix.

**Not changed.** By reading, two other records stop the save in the same way after a delete: Library activity of a deleted question, and a Canvas made by a deleted reply.

Files: `Chat/console_prompt_mixin_service.py`, `Chat/console_chat_store.py`, `Tests/Chat/test_console_temporary_save_after_delete.py`.
<!-- SECTION:NOTES:END -->
