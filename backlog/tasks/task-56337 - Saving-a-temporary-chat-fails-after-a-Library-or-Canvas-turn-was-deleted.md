---
id: TASK-56337
title: Saving a temporary chat fails after a Library or Canvas turn was deleted
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28'
labels:
  - bug
  - console
  - library
  - canvas
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary chat can no longer be saved once a question that used Library tools, or a reply that made or changed a Canvas, was deleted from it. Every save fails, so the chat can only be kept by copying it out. TASK-54719 is the same symptom for a third record, the prompt mix-in attempts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A temporary chat is saved after a question with Library activity was deleted, with the activity of the remaining questions
- [x] #2 Library activity recorded after that save is saved too
- [x] #3 A temporary chat is saved after a reply with a Canvas was deleted, with every Canvas version whose message remains
- [x] #4 A Canvas card shows the version number its Canvas opens with after the save
- [x] #5 A Canvas renamed while a send waited for "Save & Send" keeps the new title
- [x] #6 Undoing the delete before the save keeps the Library activity and the Canvas
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both failures with tests at the store
2. Leave the records of deleted messages out of the write, not out of the open chat
3. Renumber and re-link the Canvas versions that remain
4. Run the related tests, the checks CI selects and a review
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both writes named a message that is not saved and refused the whole save (`Library activity requires a durable turn opener.`, `canvas_origin_mapping_missing`).

- Records are left out at the save, not at the delete, because Undo can bring a message back until then.
- Library: the save's contribution skips events whose question is not saved. Confirming the save still releases them; left pending, they would block every later activity write of that chat. An ordinary write to a saved chat refuses an unknown question as before.
- Canvas: a saved Canvas needs its versions numbered without gaps and each parent present. Regenerating a reply and deleting the original leaves a gap, and a block imported from an earlier message can outlive the reply that made the Canvas. The kept versions are therefore renumbered, and a version whose parent is gone continues from the nearest kept one. The cards of the saved replies take the new number.
- "Save & Send" saves the chat without its unsent question. A rename made while that send was paused belongs to the question; it used to refuse the save and is now saved under the message above. If that message has another branch without its own later Canvas version, the new title shows there too.
- Renumbering also covers versions made on two branches with the same number, which refused a save without any delete.
- The staging store in `Canvas/staging.py` has the same check but nothing in the app uses it, so it is unchanged.

Modified: `Chat/library_activity.py`, `Chat/console_library_activity_buffer.py`, `Chat/console_canvas_controller.py`, `Chat/message_metadata.py`, `Chat/console_chat_store.py`. Added: `Tests/Chat/test_console_temporary_save_library_canvas.py`.
<!-- SECTION:NOTES:END -->
