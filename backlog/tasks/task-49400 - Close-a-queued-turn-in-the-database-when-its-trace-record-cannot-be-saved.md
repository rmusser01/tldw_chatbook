---
id: TASK-49400
title: Close a queued turn in the database when its trace record cannot be saved
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 00:55'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With request capture on, a send is saved first and its trace record second. When the trace record of a queued message cannot be saved, the chat shows that turn as failed, but the database still lists it as the chat's unfinished turn. Every later send in that chat is then refused with "Couldn't save the prepared turn. Retry or cancel.", and nothing on screen lets the user clear it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a queued message fails this way, the next send in the same chat is accepted and stays in the same conversation
- [x] #2 The failed reply is saved and shown as failed
- [x] #3 If the failed turn cannot be closed either, the chat offers response recovery, and discarding it lets the next send through
- [x] #4 A chat whose first saved turn fails this way keeps the conversation that was saved for it
- [x] #5 The failure notice of a chat in the background names the failed reply, not the one before it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write tests that queue a message through the real queue and fail its trace record, and watch them fail on `dev`.
2. On that exit, close the turn with the settlement already used for turns cancelled before the provider, instead of marking the reply failed only in memory.
3. If that write fails too, hand the turn to response recovery.
4. Compare neighbouring queue, recovery and trace tests with `dev`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The turn is saved before its trace record is written. When that write failed for a queued or agent-started turn, `_handle_durable_trace_provenance_failure` called `mark_message_failed`, but the reply had not reached the chat yet, so the call raised `KeyError`, which was swallowed. The `console_dispatch_checkpoints` row stayed `accepted`, and the next send was refused with "Conversation already has an active dispatch checkpoint."

- **Closing the turn:** `close_turn_failed_before_publication` (`console_native_commit.py`) shows the saved turn in the chat and closes it with `settle_accepted_durable_turn`, which turns cancelled before the provider already use. It is in that module because the controller is at its size limit.
- **If closing fails:** the turn goes to response recovery, where Retry response and Discard both work. With this task alone Retry response was refused every time ("Mix-in attempt could not be saved; response was not sent."): the saved reply already carried its first mix-in attempt, the reply in memory did not, so the retry was rejected as a conflict. TASK-49873 fixed that. If even the reply cannot be shown, the checkpoint alone is published so that Discard is still offered.
- **First saved turn:** its conversation ID is published on this exit only. Publishing it at the start of the handler would also affect the manual exit, where a later Retry repeats the step and would reset newer tool-override revisions. If this step fails partway, the turn still ends, but the chat may need reopening before it can send. The app opens a queue only behind an accepted send, so no user path to a queued first turn is known.
- **Background notice:** the failed turn now registers its own outcome and reply, as an accepted turn does.
- **Left as it is:** the closing write runs on the event loop, like the trace write that just failed, so a locked database holds the UI for the connection timeout. TASK-49401 moves both off the loop.
- **Also left here:** a background chat whose failed turn cannot be closed waited for recovery without a notice, as other recoveries did. TASK-49402 added the notice.

Evidence, 2026-12-26, base `dev` `03ada2ae09`:
- `Tests/Chat/test_console_queued_trace_failure.py` queues messages through the real queue. All 8 cases pass here and all 8 fail on plain `dev`.
- `test_console_trace_first_send_atomicity.py` and `test_console_native_commit_integration.py`: 27 passed.
- Five neighbouring tests fail here and on plain `dev` with the same errors: `test_retry_cancel_settlement_failure_retains_exact_preterminal_owner`, both cases of `test_native_start_child_and_wake_share_original_allowance` and both of `test_native_configured_v2_initialization_and_stop_proposal`.
- Merged with PR 4456 (`aed77c6283`): no conflicts, 31 tests of both changes pass, and the combined controller fits the limit that PR sets.
- Not checked: the full running app.
<!-- SECTION:NOTES:END -->
