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

A send's trace record, and the closing of a queued or agent-started turn whose record failed, now run off the event loop. With the write lock held for 2 s, the loop stood still for all of it before the change, in all five cases; the new tests allow at most 0.5 s. They count only time under the lock: the reply that follows still loads its tokenizer and modules on the loop, which took up to 1 s on a busy machine.

**Approach**
- Both writes go through `_run_owned_native_call`, like the save before them. The save's owner stays registered until they end, so Stop, close, quit and a cancelled caller wait for one outcome and nothing settles the turn twice. Agent starts now register that owner after their save.
- Stop, close, quit or a cancelled caller wins over a trace record that then fails: the turn ends as stopped or failed, without a Retry card.
- If the store or chat is replaced during a write, the old turn's end stays in its own store.
- `close_turn_failed_before_publication` now holds the whole closing path that was in the controller, whose size row drops to 28,933.
- The user message's trajectory record is written after the turn is closed. If the database refuses to close the turn, that record is not written: it would wait on the same lock five more times before the recovery card could appear.

**How turns end** (`Tests/Chat/test_console_trace_write_off_loop.py`)
- Every combination of Stop, cancel, close and quit during either write closes the turn exactly once, except one: quitting while a queued turn's record is being written leaves it open, and the reopened chat offers it for recovery.
- Stop during the closing write saves the reply as failed, not stopped, because the turn had already failed.
- A turn still being written is never offered for recovery, also when its chat is opened again or Regenerate or Edit & resend is tried.
- Releasing the owner early, or forgetting a cancelled caller, makes these tests fail.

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

**Left out:** the similar writes of Retry, message actions, provider retries and the user message's trajectory record in a normal send still run on the event loop (TASK-49432).
