---
id: TASK-57043
title: End a reply as failed when neither it nor its failure can be saved
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 00:30'
labels:
  - console
  - bug
  - errors-recovery
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the database refuses to save the end of a reply that has no recovery card behind it, nothing ends that reply. For Retry of a failed reply the chat stays marked as running, and the error leaves the action uncaught, in a screen worker that closes the whole app on an error. With an agent reply one refused write is enough; with a plain reply it takes two in a row.

A reply the app starts itself, when background agents finish or a goal continues, has the same gap in a smaller form: the chat does end as failed, but the reply stays "streaming" until a restart and refuses Retry.

Resend does the same when the database refuses to clear the broken reply: the chat stays marked as running and the error escapes.

A sent message, Continue, Regenerate and Edit & resend are not affected: each has a recovery card that offers Retry or Discard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Retry whose reply cannot be saved ends as failed on the agent path and on the plain path, whether the database refuses once or every time, and it says why in the chat
- [x] #2 The app stays open after such a Retry, and the reply offers Retry again
- [x] #3 The next message in that chat is sent and answered once the database accepts writes again
- [x] #4 A reply the app started itself ends as failed also when that cannot be saved, and its background results then still wait for the user's review
- [x] #5 A chat that is not open gets exactly one failed notice for it
- [x] #6 A turn that has a recovery card still ends blocked, with its card and its one recovery notice
- [x] #7 A Resend that cannot clear the broken reply removes nothing, says so, and can be pressed again
- [x] #8 A Retry whose reply was saved, or that the user stopped, is not called failed when a later step errors
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Map today's outcome for every action, on both reply paths, with one, two and endless refused writes.
2. Write tests that fail on the current code for Retry (both paths) and for a reply the app starts itself.
3. Add one helper that marks a reply failed and shows it as failed even when that is refused. Use it in the shared refusal step, which the plain Retry now ends in, and in the send path's failure handler.
4. Check the running app before and after, on a scratch profile; User Guide; local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A reply that no recovery card owns now always ends, and its chat with it, also when the database refuses to save that.

**Cause.** `store.mark_message_complete` and `mark_message_failed` put the reply back to streaming when their write is refused, then raise. For a sent message, Continue, Regenerate and Edit & resend a recovery card takes over. A plain Retry had nothing behind it: the error left `retry_message`, the run state stayed `streaming`, and the worker behind the button closed the app. On the agent path one refused write is enough, because the reply is finished after the step that catches errors.

**Changes**
- `console_action_capture.fail_reply`: marks a reply failed; when that is refused and no card owns the reply, shows it as failed in memory. It raises the database's error either way. Used by `_fail_unsent` and by the send path's failure handler, which only app-started replies reach without a card. Their chat already ended as failed and paused for review; now the reply does not stay "streaming".
- `retry_message_body`: an error from the Retry's stream ends through `_fail_unsent`. If the reply was in fact saved or stopped and only a later step failed, it ends as that instead (review finding).
- `console_turn_resend._delete_rows_after`: the database's own error is a refusal like the others (review finding; the same stuck chat and closed app through Resend).
- No new line in `console_chat_controller.py`, which is at its size limit. User Guide: Retry and Resend in `console/chat-basics.md`.

**Not changed, seen on the way**
- Stop during such a Retry ends the chat as stopped, but when the database refuses to save the stop, `stop_active_run` raises into its caller. Not checked in the app.
- With one refused write an app-started agent reply ends with "Accepted turn failed before provider dispatch.", which is not true at that point. One refused write also takes the ordinary "reply failed" route, which does not hold the results for review. Both as before.

**Tests.** New `Tests/Chat/test_console_unsaved_reply_ends_failed.py`: 14 cases, 13 of which fail on `dev` (51c7766b23); the 14th, one refused write on the plain path, already worked. `test_real_canvas_controller_allows_exact_failed_assistant_retry` had pinned the escaping error as "a separate fault" (TASK-49707) and now checks the fixed behaviour. The one recovery notice of a turn with a card stays covered by `test_console_background_recovery_notice.py`.

**Running app** (scratch profile, local fake model, the closing write refused): before, one refused write after Retry closed the app, and so did a Resend that could not clear the reply; the log names the unhandled `OperationalError`. After, the app stays open, the reply reads Failed with its text and offers Retry, Retry and Resend then work, and the next message sent straight after the unsaved reply is answered.

**Checks.** All test files that call Retry or Resend were run, with the wake, goal, recovery-notice and size-ratchet files, Ruff `F` and `./scripts/preflight.sh`. Red here and on `dev` alike: 2 in `test_code_identity_ratchet.py` (PR 4558), 5 in `test_console_provider_apply_defaults_flow.py`, 1 in `test_console_tool_overrides_lifecycle.py`, 1 in `test_console_agent_marker_anchoring_e2e.py`. Two local review passes; all findings but one were taken. The one left: a quarantined reply also gets "Retry it again", which cannot work until the chat is reopened (forced in a probe, very rare).
<!-- SECTION:NOTES:END -->
