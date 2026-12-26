---
id: TASK-49707
title: Retry anyway fails in the same app session while Canvas is on
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 06:30'
labels:
  - console
  - canvas
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a reply cannot be closed after a failure, its chat offers Retry anyway or Discard. With Canvas on, which is the default, Retry anyway fails every time in the same app session: the user reads "Response recovery failed. Try again or discard.", nothing is sent, and the cause is not logged. Discard is then the only choice that works. With Canvas off, the same Retry is sent and its reply finishes.

Found in the running app while checking TASK-49402, which does not touch Canvas. The error is `canvas_assistant_owner_already_registered`, raised when the retry registers a Canvas run for a reply that the failed attempt's run still seems to own. How that ownership should end was not investigated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With Canvas on, Retry anyway sends the request after the write that closes a reply failed, in a saved chat and in a temporary one
- [x] #2 The retry saves its own Canvas revisions exactly once, and every Canvas revision saved before the first attempt is untouched. What the first attempt staged is discarded with its reply, as ADR-121 decides for a failed turn (reworded; see the notes)
- [x] #3 A recovery action that fails leaves its cause in the log, without conversation text
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the fault with the real controller, agent bridge, Canvas tools and SQLite file, for Retry anyway, Retry response and plain Retry.
2. Find who should end a reply's Canvas run and tie the run to that, in one place outside `console_chat_controller.py`.
3. Record the cause of a failed recovery in the log file, without conversation text.
4. Tests that fail on `dev` with the reported error; User Guide; local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** A reply registers a Canvas run before its agent starts. Only a run that ended as failed, or a turn whose closing write committed, released it. A reply that ended any other way kept it, so every later attempt at that reply raised `canvas_assistant_owner_already_registered`. Retry anyway hit this after a refused closing write. Retry response and the plain Retry of a failed reply hit it when the reply failed between registering Canvas and starting its run. All three are the same cause and are fixed together.

**Fix.** The run now ends with the reply that registered it. `_run_agent_reply` (`console_agent_reply.py`) opens an `ExitStack` around the whole reply, `register_canvas_turn` adds `ConsoleCanvasController.end_reply` to it, and that discards the run unless its turn was committed. After a reply has returned, only a later attempt at it could still have settled its run, which would have saved the old attempt's Canvas under the new reply. This also ends two other effects of the leftover run: after Discard, the next turn's update of the same Canvas was refused as a conflict; and in a temporary chat any regenerated reply made Save chat refuse for good.

**Criterion 2 was reworded.** It said the first attempt's revisions are "neither lost nor duplicated". ADR-121 discards the staged revisions of a failed turn, and the User Guide already said so. Keeping them would attach Canvases to a reply that did not make them, and the retry, whose request does not hold the first reply, would usually make them again.

**Logging.** The new `persist_failure` (`Utils/persistent_diagnostics.py`) records the type and raise site of an error and of up to three errors behind it, through the existing `persist_event` fields, and never reads a message. It is called where a recovery action can fail: the two handlers of an accepted turn, both recovery actions' refusals, Retry's catch-all, the closing write, the agent run that returns its error, and the provider gateway, which drops the original error on purpose. A closing write that is turned down without an error logs which check refused it.

**Tests.** `Tests/Chat/test_console_recovery_canvas_owner.py`: Retry anyway in a saved chat (one and two failed closes) and a temporary one, Retry response, plain Retry, Discard, Canvas turned off before the retry, a worker that outlives its reply, Save chat after a regenerated temporary reply, and what the log records. A temporary chat never writes to the database, so it has no closing write to refuse: its test refuses the close in the store and raises the card itself. `test_console_stop_connecting_tools.py` now also reads the new records, so a Stop logged as a failure still fails it. One case of `test_real_canvas_controller_allows_exact_failed_assistant_retry` expected the run to stay held after a failed close, and closed the reply by calling the store, which nothing in the app does. It now retries again, which on plain dev fails with this task's error.

**Checked in the running app** (scratch profile, scripted local model, one closing write refused; this branch on dev ba3940e058, 2026-12-25). On plain dev, Retry anyway sent nothing and showed "Response recovery failed.", with no cause in the log. With the fix it sent the request, the reply finished, the card went away and the next message was answered.

**Found, not changed here.** In a temporary chat, a Canvas made by a regenerated or plainly retried reply is dropped without a word: such a reply has no closing step that would confirm it. That was so before this change too. And if a temporary chat's closing step ever failed, it would show no recovery card; no real cause of that is known. In a saved chat, when the closing write of a plain Retry fails, the error leaves `retry_message` uncaught and the run state stays at streaming (seen in a test, the same on plain dev). The worker behind the button has no handler for it, so by reading the code the app exits; not checked in the running app.
<!-- SECTION:NOTES:END -->
