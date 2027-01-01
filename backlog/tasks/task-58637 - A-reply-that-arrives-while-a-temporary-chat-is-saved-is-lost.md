---
id: TASK-58637
title: A reply that arrives while a temporary chat is saved is lost
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 10:20'
labels:
- bug
- console
priority: high
dependencies:
- TASK-55873
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary chat is saved on a background thread, and the chat stays usable meanwhile. A reply that starts before that write is finished is shown in the chat but never stored. After a restart it is gone, and so is its question.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A question sent while the save is writing is there after a restart with its reply, each under the row before it, also when its send was started before the save (one short gap is left open, see Limits)
- [x] #2 The same holds for Continue and Regenerate started while the save is writing, and for a slow reply that ends long after the save
- [x] #3 The restored reply can be continued, and its mix-in attempt is recorded
- [x] #4 A message sent from the composer during the save leaves the composer and is stored once
- [x] #5 When the save fails, the waiting turn runs in the chat, which is still temporary
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a turn that runs while the save is writing on its own thread, with a restore from the database.
2. Let a turn wait for a running save of its temporary chat right before it adds its first row, so that it runs in the saved chat.
3. Do the same for Continue, Retry, Regenerate and Edit & resend at the check they share.
4. Remove the loop that stored a question accepted during the write.

## Implementation Notes

A turn now waits for a running save of its temporary chat and then runs in the saved chat. The save writes from the rows it read before the write, and a temporary chat stores nothing, so a turn beside the save was in neither.

`wait_for_temporary_save` polls the reservation the store already holds for a save. It is called at three places:

- `_submit_draft_body`, right before the block that turns a temporary chat's send into a saved chat's send (TASK-55873). A send that waited goes through that block.
- `_submit_draft_body`, after the prompt history is written, for a save that starts during that write.
- `refuse_turn_action`, the check that Continue, Retry, Regenerate and Edit & resend share.

**Why not save the late rows afterwards.** That was built first, in the loop after the commit, and dropped in review. A reply can end long after the save, the transcript poll can store a half-finished reply that is never completed, and the real gateway starts the provider past the point where the late rows were noticed. A turn that waits needs none of this, because the normal path stores it. The loop that stored a question accepted during the write (TASK-55873) is gone for the same reason.

A send cancelled during the wait was not sent: its question leaves the chat and goes back into an unchanged message box. A question that starts with `$` or `/` stays in the chat, marked as not sent.

**Limits.**

- Continue, Retry or Regenerate that is already streaming when the save starts, and ends while it writes, is still not saved. The same holds for a message that starts with `$` or `/`, an automatic follow-up, and voice, image and video rows added during the write. All were so before.
- If the app stops before the reply of a turn that waited is finished, **Retry** on its recovery card can be refused after the restart ("Library authority changed"), because the turn began with the temporary chat's permissions. This holds for Continue, Regenerate and Edit & resend, and for a send that waited at the second place. The question stays saved.
- **A turn can still be lost in one small gap.** If the save takes its snapshot after the turn's last check and before the turn has added its rows, the turn is on screen but not in the saved chat: after a restart its reply is gone, or its question and its reply. The turn does not wait for anything in that gap, so it is short (not measured), and the save has to take its snapshot in exactly that moment. Forcing the save into the gap in a throwaway test showed both losses; the next message is then saved as usual. Closing the gap needs one lock around the turn's check and first rows, and a second look for a running turn once the save holds its reservation. That lock would be held on the UI thread while the store takes its other locks, so it is a task of its own, TASK-83903 (`ponytail:` comment in `wait_for_temporary_save`).
- There is no time limit: a write that hangs holds the send as well.
- A send waiting at the second place has passed the check that its question is on the branch shown (TASK-59129). A branch changed during that wait is not noticed; before, the same held for the prompt history write alone.

Files: `console_ephemeral.py` (loaded at start-up, so the first send imports nothing new on the UI thread), `console_chat_controller.py`, `console_compaction_gate.py`, `console_chat_store.py`, the diagnostic inventory, `Docs/User_Guide/console/semantic-trace-capture.md`; tests in `test_console_turn_resend.py` and `test_console_temporary_capture_flow.py`; the size rows follow the change's own lines.
