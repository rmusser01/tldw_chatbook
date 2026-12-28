---
id: TASK-52417
title: A spoken Send says nothing when its hook review is cancelled
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 23:40'
labels:
  - console
  - voice
  - tests
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a Send is refused before it goes out, for example because its hook review was cancelled, the received route ends its task with an error. A typed Send does not wait for that task, so it only shows its notice. The spoken "Console, send." waits for it and got the error instead of an answer: the Console said neither "Sent." nor that nothing was sent. Four tests in `Tests/UI/test_console_hooks_review.py` have been red on `dev` since commit 077e5bfa09 (2026-10-31) for this reason. No PR lane runs that file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A spoken Send that is refused before its message is accepted counts as not sent, and the Console says so
- [x] #2 The refusal notice appears once and the draft is kept, as for a typed Send, whose behaviour does not change
- [x] #3 An error that is not a refusal still reaches the caller that waits
- [x] #4 The four hook-review tests pass, on the route a Send takes today
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the four tests on current `dev`.
2. Turn a refusal into "not sent" where the waiting caller reads the task. The task keeps its error, because the runtime's own bookkeeping reads it.
3. Test the refusals, a programming error and an error after acceptance through the real spoken Send.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The received route ends a refused Send with an error, and `_finish_custodied_turn` reads it for the log and the recovery shelf, so the task has to keep it. The one caller that waits for the task, `_dispatch_console_draft_send` inside a worker, passed the error on. The spoken Send never got its answer.

**Fix.** `received_send_outcome` (`Chat/console_received_dispatch.py`) waits for the task and answers whether the message was accepted. A `RuntimeError` or `ValueError` before acceptance counts as "not sent": these are the types the received route itself shows as a refusal, so the hook review, "Hooks changed; Send again." and "Chat or settings changed while preparing Send. ..." are all covered. Any other type, or an error after acceptance, still reaches the caller. The send log's `ui_dispatch` line now ends as `refused` for such a Send, where it said `failed`. A typed Send does not wait and is unchanged.

Resending a refused message waits in a worker too. It now ends like any other refused Send and keeps the draft. By reading the code, the error could close the app there, because that worker exits the app on an error; not tried.

**Tests.** `test_spoken_send_says_a_received_refusal_was_not_sent` runs the real spoken Send against four refusals, a programming error and an error after acceptance; the four refusals fail without the fix. The existing spoken test did not notice the bug because it takes the older dispatch route. Two of the four red tests (`test_next_send_cancel_keeps_draft_then_allow_resumes_once`) had a second cause: they replaced the prompt queue's `dispatch`, which a reviewed Send no longer calls, and their app has no database, so the allowed Send was refused. Their stand-in is now the runtime's turn, as in `test_escape_during_approval_keeps_send_cancelled`, where the old one could not notice a Send that went on.

**Not changed.** A spoken Send that the user stops with Stop while it is being prepared still gets no answer. The two red tests in `Tests/Architecture/test_code_identity_ratchet.py` are repaired by TASK-53630, which is not on `dev` yet. Also red on plain `dev` (d8a2a5b27f): 12 cases of `test_mounted_send_has_diagnostic_evidence_before_provider_entry` and `test_fallback_request_preserves_pressed_revision_through_cancel[image_only]`.

Modified: `Chat/console_received_dispatch.py`, `UI/Console_Modules/composer_run_controls.py`, `Tests/UI/test_console_hook_review_send_freeze.py`, `Tests/UI/test_console_hooks_review.py`, `Docs/User_Guide/console/voice-and-hands-free.md`.
<!-- SECTION:NOTES:END -->
