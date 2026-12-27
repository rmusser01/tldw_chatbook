---
id: TASK-49213
title: Cancelling a first send must not unsave a chat saved meanwhile
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 17:50'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A new chat can be saved while its first send is still preparing or paused. Cancelling that send then detached the open chat from the saved one. The next save made a second conversation, so one chat became two. The detached session also stayed registered for the first conversation's Library policy, so allowing Library access on the reopened chat allowed it on the detached one too.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cancelling or rolling back a first send keeps the chat, and its title, when it was saved after the send began
- [x] #2 The next save of that chat does not create a second conversation
- [x] #3 A Library policy saved for a conversation never reaches a session that has left it
- [x] #4 Cancelling a send in a chat that is still unsaved restores its title as before
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the running Console can reach the fault.
2. Write tests that fail on dev for the duplicate chat and the policy leak.
3. Fix it in the store, where cancel, rollback and rebind meet.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Three routes reach it in the app.**
- A `! command` while the first send is paused. The raw-command worker saves the chat before it checks for a saved message to attach to, so the command is refused but the chat is already saved. Needs raw CLI unlocked and armed. Reproduced on the mounted Console screen.
- Cancel on the "Trace-captured send" card. That send is already accepted and saved, so no second action is needed.
- Cancel on the "Trace capture blocked" card, shown when the trace record cannot be saved. The send had saved the chat, but the session is told the chat's ID only after this pause. Found in review; reproduced in the live app.

**Fix, in `console_chat_store.py`.**
- `cancel_preparation` and `rollback_transient_send` share `_restore_pre_send_identity`. It leaves a chat saved when the send started unsaved and the chat has an ID now.
- `rebind_persisted_conversation` moves the session's Library policy holder to the new conversation.

**Fix, in `console_chat_controller.py`.** Cancel on the "Trace capture blocked" card gives the session its saved ID before it discards the send. Settings and Library choices made while the card was up were only staged, so Cancel now saves them too. Both steps are in `console_store_first_persistence.py`. The controller's size limit moves from 28,980 to 28,995.

The kept chat keeps the title its cancelled first message gave it.

**Not covered.** A queued or agent-started first send whose trace record cannot be saved still leaves an unlinked saved chat. It fails without a Cancel, through the other exit of the same handler.

**Changed test expectation.** `test_send_rollback_preserves_only_the_unchanged_saved_title[None-*]` asserted the detaching. A saved chat with an empty pre-send ID is exactly this fault, so both cases now expect the chat to stay saved.

**Repaired test.** `test_committed_save_publishes_to_sibling_holders_and_close_unregisters` failed on `dev` and turned this PR's CI red, because CI runs every test file a PR edits. It opened one saved chat twice in a store, which now returns the same session. The repair is PR 4423's, copied unchanged so the two PRs merge cleanly.

ADR-079 has a matching amendment.
<!-- SECTION:NOTES:END -->
