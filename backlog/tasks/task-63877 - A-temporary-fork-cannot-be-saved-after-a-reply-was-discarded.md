---
id: TASK-63877
title: A temporary fork cannot be saved after a reply was discarded
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:30'
labels:
  - console
  - bug
dependencies:
  - TASK-61231
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Save chat fails in a temporary fork in which a reply was discarded from its recovery card. The message is "Could not save this chat. It is still temporary." An ordinary temporary chat with the same history can be saved, so a user who forked can lose the whole fork.

Found by the review of PR 4613 (TASK-61231).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A temporary fork with a reply discarded from its recovery card can be saved
- [x] #2 The discarded reply reopens from the saved fork as it does from an ordinary temporary chat
- [x] #3 The other replies of the fork keep their stopped or failed label after saving
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real controller: send, recovery card, Discard, save, in a fork and next to it in an ordinary temporary chat.
2. Save the discarded reply of a fork without the fork-only record, as an ordinary temporary chat does.
3. Tests, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Discard keeps the reply in the message tree with the status `discarded`. Saving a temporary fork wrote a fork-only record for that reply, and the record takes only complete, stopped and failed, so the whole save failed with `Fork message status is not durable.`

An ordinary temporary chat never writes that record. It stores the discard in `assistant_generation_state`, and the reply reopens as "Response discarded." with that state. `_promote_ephemeral_session_atomically` in `Chat/console_chat_store.py` now does the same for a discarded reply in a fork. The record was not widened to accept `discarded`, because the reply has nothing in it to keep: a fork cannot copy a discarded message, so there is no source trace id. The file stays at its line limit.

The test is `test_a_reply_discarded_from_its_recovery_card_is_saved` in `Tests/Chat/test_console_temporary_fork_save_metadata.py`, with the real controller, store and SQLite file, in a fork and in an ordinary temporary chat. The forked case failed before the change; the ordinary one passed. Only the cause of the recovery card is staged: the store is made to refuse the close of the reply.

Also checked in the running app (this branch next to its parent commit, 2026-12-29) with a scratch profile, a scripted local model and the same staged refusal: a temporary chat was forked, the next reply got its recovery card, Discard was pressed, then Save chat. The branch reported "Chat saved."; the parent commit reported "Could not save this chat" and stayed temporary.

Not changed, found on the way:

- After that Discard the chat still shows "Waiting for reply…" and refuses the next send with "A run is already running in this tab." The tests show the same in an ordinary temporary chat. The refusal was staged, so which real failure leads there is not known.
- By reading only: a discarded reply reopens with the status `complete`, so Fork accepts it after a reopen, in every kind of chat.
- By reading only: Save chat pressed while a Regenerate is still streaming fails in a fork; it works once the reply has ended.
<!-- SECTION:NOTES:END -->
