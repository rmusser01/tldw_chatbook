---
id: TASK-49401
title: Keep the Console responsive while a send's trace record waits for the database
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 02:42'
updated_date: '2026-12-26 04:52'
labels:
  - console
  - bug
dependencies:
  - TASK-49400
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With request capture on, the trace record of every send is written on the event loop. While another connection holds the database's write lock, the whole UI stops until the lock clears or the connection timeout (15 s) runs out. If the write then fails for a queued or agent-started turn, closing that turn (TASK-49400) waits on the event loop the same way. In a test with the lock held for 4 s, the close alone stalled the loop for 4.06 s.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While another connection holds the write lock, writing a send's trace record does not stall the event loop
- [x] #2 Closing a queued or agent-started turn whose trace record failed does not stall the event loop
- [x] #3 Stopping, closing the chat or quitting during either write leaves the turn closed or offered for recovery, never both and never neither
<!-- AC:END -->

## Implementation Plan

1. Reproduce both stalls with the write lock held from another connection
2. Run the trace record and the closing of an unrecorded turn on a worker, under the save's existing owner, which Stop, close, quit and a cancelled caller already wait for
3. Give agent starts that owner once their save is done
4. Move the closing code out of the controller, which is at its size limit
5. Test each way of ending a turn during either write, for sent, queued and agent-started turns

## Implementation Notes

A send's trace record, and the closing of a queued or agent-started turn whose record failed, now run off the event loop. With the write lock held for 2 s, the loop stood still for all of it before the change, in all five cases. The new tests hold it for 3 s and allow a stall of at most 1.5 s. They count only time under the lock: the reply that follows still loads its tokenizer and modules on the loop, which took up to 1 s on a busy machine.

**Approach**
- Both writes go through `_run_owned_native_call`, like the save before them. The save's owner stays registered until they end, so Stop, close, quit and a cancelled caller wait for one outcome and nothing settles the turn twice. Agent starts now register that owner after their save.
- Stop, close, quit or a cancelled caller wins over a trace record that then fails: the turn ends as stopped or failed, without a Retry card. If the turn cannot be ended either, it is left to its recovery card, where Retry response builds it again. That Retry is still refused by a separate older fault, "Mix-in attempt could not be saved" (TASK-49873, fixed in its own PR), so the retry test here answers it with a scripted reply. After that failure two things can still wait for the lock on the event loop, as in any send: saving a capture or privacy choice made before the chat's first message, and saving the context a prompt hook added (both in TASK-49432).
- If the store is replaced during a write, the old turn's end stays in its own store. A chat replaced inside the same store is not handled: only `ConsoleChatStore.restore_state` does that, and the app never calls it.
- `close_turn_failed_before_publication` now holds the whole closing path that was in the controller, whose size row drops to 28,945. `console_chat_store.py` is at its limit too, so the function that builds a message's trajectory rows moved to `console_native_commit.py` unchanged, and that row drops to 22,401. Every queued or agent-started turn whose record failed ends there, stopped or not. A sent message that is stopped keeps the path of any other cancelled send, because its card can use the turn's live state.
- The user message's own trajectory record is written in the background once the turn's end has been published, because it can wait for the lock ten times over. A backup waits for it, and a quit gives it the usual grace; a writer still waiting then keeps the process alive until the lock clears or the exit watchdog ends it. It is also written when the turn could not be closed, so a reply retried from the recovery card is recorded in its own turn. The one exception is a quit already under way when the database refuses to close the turn: then it is skipped.

**How turns end** (`Tests/Chat/test_console_trace_write_off_loop.py`)
- Every combination of Stop, cancel, close and quit during either write closes the turn exactly once, except one: quitting while a queued turn's record is being written leaves it open if that record is then saved, and the reopened chat offers it for recovery.
- Stop during the closing write saves the reply as failed, not stopped, because the turn had already failed.
- A turn still being written is never offered for recovery, also when its chat is opened again or Regenerate or Edit & resend is tried.
- Releasing the owner early, or forgetting a cancelled caller, makes these tests fail.

**Second review** (Opus): one important and nine minor findings, all answered.
- Important, caused by this change: after a refused close, a retried reply was recorded under the previous message's turn and the user's message had no record.
- The chat waited for the user message's own record before showing how the turn ended.
- A stop noted only on the turn's owner (`signal_stop`) did not count while its record was being written, so the turn showed a Retry card or ended as failed.
- An agent start stored its continuation before it had an owner. The other findings were test strength, docstrings and the user guide.
- Seven new test cases cover these and fail on the version it reviewed. The record's thread is now checked too: writing it on the loop fails the closing tests.

**Third review** (Opus): one important and five minor findings, and a slow quit its probe measured. All answered.
- Slow quit, caused by the second round's fixes: a quit while the database refused to close the turn also waited for the user message's own record, 172 s in all with the lock still held (15.6 s for the close alone).
- Important, caused by this change for a sent message: after Stop, quit or a cancelled caller, a record refused by a lock that stayed held was followed by the message's own record on the event loop, which waits for the same lock ten times. The message's rows are now claimed before the turn is published and written off the loop after it ends, on every path that follows a refused record.
- The others were wording here, in the docstrings and in the user guide, the stall limit, and one more on-loop write for TASK-49432.

**Fourth review** (Opus): one important and three minor findings. A 40 s lock with Stop or quit no longer stalled the loop (0.1 s at most).
- Important, caused by this change: after Stop, a queued or agent-started turn whose record and end were both refused got a recovery card whose Retry response failed on every press. Its live state was kept without a trace request, and only a sent message can get one from there.
- The others were a comment, these notes and one more on-loop write for TASK-49432.

**Fifth review** (Opus) of the first answer to that, which dropped the live state on the path of a cancelled send: one important and three minor findings.
- Important: that path had not handed the queue on, so a stopped queued turn that could not be shown in the chat kept its queue claimed, and the chat refused every send even after Discard. Such turns now end through `close_turn_failed_before_publication` instead, which already did this, as before this task.
- A stopped queued message kept its one-time reasoning prefill reserved, so no later message used it. It is now given back. The base has the same fault for a queued message stopped while it is saved.
- A sent message stopped while its store was replaced kept its live state. That had no test, and has one now.

**Sixth and seventh reviews** (Opus) of the whole change: no fault in the product code. They asked for the stopped queued message's prefill case, clearer wording in three places, and for that test to really reach Stop with the prefill held.

**Not fixed here, same on the base:** Stop on an agent start between its save and its owner's registration leaves the turn open with no recovery offered, and the chat refuses the next send until the app restarts. A Library access choice made on a new chat before its first turn is shown is replaced by the one the send was saved with. This change makes that window longer, because the UI no longer freezes while the record waits. PR 4456 fixed it for Cancel on the trace card only.

**Cost:** each send with capture on opens one more database connection on the worker, about 60 ms on a heavily loaded machine.

**Failures that also happen on the base (3022fa4413), with the same assertions**
- `test_console_chat_start.py`: `test_native_start_child_and_wake_share_original_allowance` (2) and `test_native_configured_v2_initialization_and_stop_proposal` (2)
- `test_console_durable_turn_acceptance.py`: `test_explicit_accepted_cancellation_settles_stopped_without_receipt` (3). On a busy machine its one-second wait for the first send can run out before that assertion; with a longer wait both fail at line 776
- `test_console_durable_commit_offload.py::test_send_does_not_stall_event_loop_while_write_lock_is_held`: the loop is busy with first-send imports before the save meets the lock
- `test_console_stop_work_contract.py::test_each_real_work_branch_is_stoppable_work[native_commit]`
- `test_console_first_send_atomicity.py::test_provider_entry_failure_atomically_settles_durable_owner`
- `test_console_terminal_citation_persistence.py::test_settlement_failure_after_arming_keeps_the_armed_finalizer`
- `Tests/UI/test_console_native_chat_flow_send.py::test_console_streaming_chunks_render_after_slow_provider_validation`
- `test_console_workflow_scheduling.py` (7): the wake-delivery cases built on `mixed_wake_journey` and `planning_wake_journey`

`test_console_durable_commit_window.py::test_the_commit_window_is_open_exactly_while_the_commit_runs[failed]` timed out once under load and passes alone, here and on the base.

Three more `test_console_workflow_scheduling.py` cases (`test_actual_capacity_race_...[fleet-race]`, `test_real_foreign_survivor_setup_uses_original_native_sources`, `test_original_postrelease_notification_error_preserves_disposition[True]`) failed once in the full run under load and passed when rerun, here and on the base.

**Left out:** the similar writes of Retry and Cancel on the trace card, message actions, provider retries and the user message's trajectory record in a normal send still run on the event loop (TASK-49432).
