---
id: TASK-57812
title: Keep Stop working when the database refuses to save the stopped reply
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 03:20'
labels:
  - console
  - bug
dependencies:
  - TASK-57043
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Pressing Stop while the chat database refuses writes can close the whole app. A sent message has a recovery card for a refused save. A Retry of a failed reply and a reply the app starts itself have none, so the database's error reaches the Stop key or button and nothing catches it. The user loses the app at the moment they try to stop something.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria

<!-- AC:BEGIN -->
- [x] #1 Pressing Stop during a Retry whose save is refused leaves the app open, the chat stopped, and the reply shown as stopped with the text it had
- [x] #2 The chat says that the reply is not saved yet, and the next message sent there saves it and carries its text to the model
- [x] #3 Continue, Regenerate and Edit & resend work on such a reply with an agent reply
- [x] #4 A reply the app started itself can be stopped the same way
- [x] #5 A sent message keeps its recovery card and its blocked chat, with no extra notice
- [x] #6 Closing a tab still reports a refused save and keeps the tab open
- [x] #7 A database that stays locked does not freeze the app, and Stop still works while the next message waits for it
- [x] #8 The User Guide says what Stop does when the reply cannot be saved
- [x] #9 A reply that another window changed or deleted in the meantime is not written over, and the chat says so
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Press Stop in the running app, on a scratch profile, while the save is refused.
2. Write tests that lock the real database with a second connection.
3. Settle the reply on screen in `_mark_stream_stopped`, the one place every Stop passes through.
4. Save it again before the next send reads the saved rows.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Stop marks the reply stopped, and `mark_message_stopped` raises when the write is refused. `_stop_session_run` handled that only for replies with a recovery card (`ConsoleDispatchSettlementError`). For any other reply the error went through the Stop key's action, which closes the app. Confirmed in the running app: `unhandled_exception ... OperationalError ... _mark_message_stopped`. The reply's own task was not cancelled, and the agent path's finaliser then published "stopped" over a reply that stayed streaming.

**Fix.** `_mark_stream_stopped`, which every Stop passes through, now calls `stop_reply` (`console_pre_provider_stop.py`). If the write is refused and no card owns the reply, the reply is stopped on screen with its text, and a System row says it is not saved yet. `end_unsaved_reply` holds the part shared with `fail_reply` (TASK-57043).

**Saving it later.** Stopping on screen alone was not enough. A captured request is built from the saved rows, so the next message sent the model an empty reply (plain path) or was refused (agent path). `_submit_draft_lifecycle` therefore saves such replies before anything reads the saved rows. The save runs off the event loop, because a locked database is waited for (up to 15 s). It goes through `run_preparation_read`, so Stop cancels a send that waits for it. A cancelled Retry of a prepared send is paused again, so its card comes back; without that the chat stayed blocked. Such replies are kept in a set of their own: ids in `_pending_persistence_message_ids` are inserted as new rows by the stream flush, which would duplicate a reply that already has one.

**Closing a tab** while the reply runs passes `must_save`, so it still raises and its handler still reports the failure and keeps the tab. Closing it after such a Stop saves the reply first; if the database still refuses, the close goes on, because the chat has already said the reply is not saved. This save is not one that Stop can cancel: that would cancel the task handling the ✕ click.

**When the database cannot be read either**, the store cannot roll back and calls the reply stopped although nothing was saved, so `stop_reply` does not go by the status. It asks the store who owns the reply, and whether its saved version number moved. A sent message keeps its recovery card (`ConsoleDispatchSettlementError`); any other reply that was not saved is queued, and the chat says so.

**A quarantined reply** (its newer version is saved but could not be read back, so only a reload may change it) is left alone: Stop ends the run, says nothing about saving, and queues nothing. The rule came with dev's batch 4 for `fail_reply` and moved into `end_unsaved_reply` when this branch was rebased.

**A queued reply that was deleted in this chat** stays queued, because Undo may bring it back.

**One that another window changed first** is not written over: the chat shows the saved version and a System row says so. If that window saved no text (it only rated the reply, say), the stopped text is saved on top, so it is not lost. If the failed attempt had saved some text of its own, that text wins; the store cannot tell it from an edit.

**One that another window deleted** cannot be saved. The chat says so and asks to close and reopen it. Until then its sends are refused ("Couldn't save the prepared turn"), as in any chat whose last reply was deleted in another window; that was so before this change. The reply is not taken off the screen, because a question that waits unsent may hang below it and would go with it.

**Tests.** `Tests/Chat/test_console_stop_with_refused_save.py` locks the real database with a second connection. 16 of the first 18 cases fail without this change; the other two (a sent message keeps its card, a refused tab close is still reported) guard what must stay. The cases added by the reviews after the rebase cover a reply that cannot be read back, one changed, rated or deleted by another window, and Undo. The waits allow 30 seconds: with the shared helper's 5 the last case failed at a load of 100, before Stop was pressed.

**Running app** (scratch profile, scripted model, save refused): before, Stop closed the app. After, it stays open, the reply reads Stopped, the next message is answered, and the database then holds the stopped text. With a save that waits nine seconds, Stop shows "Stopping…", nothing reaches the model, the draft stays in the composer, and sending it again works.

**Test run (before the rebase onto dev 0001434604).** All 142 test files that touch Stop, close a tab or are picked by CI: 6,264 passed. 59 failures and errors are the same on the parent commit (PR 4599's branch). `test_console_streaming_chunks_render_after_slow_provider_validation` fails at random on both: once in two whole-file runs each, all four at the same time. The run also caught a bare executor offload in an earlier version of this change; it now uses `run_finite_local_worker`, and its no-op validator has a row in `Tests/Architecture/test_bare_store_offload_census.py` like the three others.

**After the reviews, on dev 51fe8fd9b4.** This change's 26 tests, preflight, Ruff and the size limits pass, and the running-app check above was repeated with the same result. The 71 test files that CI picks or that touch Stop: 3,386 passed, 23 failed, 1 error. 20 of these are on the earlier list of failures without this change. The other four:
- `test_mounted_stop_button_cancels_pending_stop_proposal` fails at random on plain dev too, once in two runs on each side.
- `test_interactive_tool_loop_trace_failure_reaches_controller_boundary` and `test_real_completed_tool_work_is_retained_during_native_repair` pass alone, twice each on both sides.
- `test_reasoning_prefill_rebased_recovery.py` could not be loaded because the test copy had no `Helper_Scripts` folder. All 9 tests pass in the real checkout.

**Noticed, not changed.**
- Under a lock the plain path cannot close its trace call either. Continue, Regenerate and Edit & resend are then refused ("Not sent: trace capture could not start") until a normal send repairs it.
- After a refused tab close on the agent path the reply keeps saying "streaming" while the chat is stopped, as before.
<!-- SECTION:NOTES:END -->
