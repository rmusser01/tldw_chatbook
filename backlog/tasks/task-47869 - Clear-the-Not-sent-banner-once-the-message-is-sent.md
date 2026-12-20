---
id: TASK-47869
title: Clear the 'Not sent' banner once the message is sent
status: Done
created_date: 2026-12-19 21:17
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). After a pre-send refusal ('Your message was not sent …'), the 'Not sent … Restore / Discard' banner stayed above the composer after the same text was later sent successfully. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The banner clears when the draft it refers to is sent or discarded
- [x] #2 Regression test covers refuse-then-send
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the cause and record file:line here first (done, see Implementation Notes).
2. When a custodied turn is accepted, retire any shelf entry in the same session whose draft equals the sent text: a new `retire_sent_turn_recoveries` in `Chat/console_unsent_turn.py`, called from `_finish_custodied_turn`'s finally block (+2 lines in console_runtime.py, which has a size budget). It reuses `discard_turn_recovery`, so held or in-flight entries keep the existing guard.
3. Discard already clears an entry; the regression test pins both paths.
4. Test (red first) through the real ChatScreen: archive the chat, send "Second" (refused, shelf shown), unarchive, send "Second" again (accepted, shelf gone, no recoveries). Then archive, send "Third", press Discard (shelf gone).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause, traced before any change:
- A send the controller or the archive check refuses before durable acceptance ends its custodied task with `_ConsoleTurnRefusedError` (tldw_chatbook/Chat/console_received_dispatch.py:1013 and :909). `ConsoleRuntime._finish_custodied_turn` (tldw_chatbook/Chat/console_runtime.py:3763-3779) then records a shelf entry with `_record_turn_recovery` (console_runtime.py:3703-3733). That entry is the "Not sent: … Restore / Discard" shelf (`derive_prompt_queue_presentation`, tldw_chatbook/UI/Console_Modules/prompt_queue.py:331-338, fed by `recoveries_for_session` through wiring.py:3225-3243). A refused composer send keeps its text in the composer (console_runtime.py:3578-3581, TASK-33621.20).
- Only four paths remove an entry: Restore (`restore_turn_recovery`, console_runtime.py:3564), Discard (`discard_turn_recovery`, :3591), the paused send's card settling (`forget_turn_recoveries_for_preparation`, :3632) and a cancelled send handed back to the draft (`return_turn_recovery_to_draft`, :3652). When the user later sent the same text and it was accepted, the finally block of `_finish_custodied_turn` (console_runtime.py:3785-3790) released custody but never looked at the shelf. `recoveries_for_session` (:3488) kept offering the entry, so the banner outlived the message it described.

Fix:
- New `retire_sent_turn_recoveries(runtime, record, accepted=)` in tldw_chatbook/Chat/console_unsent_turn.py. When a custodied turn is accepted, it discards the shelf entries of the same session whose draft equals the sent text (stripped), through `discard_turn_recovery`, so an entry its card holds keeps the existing guard. It is called from `_finish_custodied_turn`'s finally block: 2 lines in console_runtime.py, 7228 of a 7229-line budget. Edited text that differs from the refused message keeps its entry, because the banner refers to that other text. Discard already cleared an entry, and the test pins it.
- Test (red first: the entry survived the accepted resend): Tests/UI/test_console_blocked_send_recovery.py::test_a_refused_message_sent_later_clears_its_not_sent_shelf. It runs through the real ChatScreen: archive the chat, send "Second" (refused, shelf shown), unarchive, send "Second" (accepted, shelf gone, no recoveries left), archive again, send "Third", press Discard (shelf gone).
- Docs: context-and-rag.md (the Not sent shelf paragraph).
Review fixes (2026-12-20):
- Order and guard: `retire_sent_turn_recoveries` ran in `_finish_custodied_turn`'s finally before `_release_custody` and the terminal callback, so a storage error from `discard_turn_recovery` (raised on purpose) skipped both. It now runs after release, using the request captured before release clears it. After the rebase onto 1337708e6d the finished turn's release tail (prefill release, custody release, shelf retire) lives in `console_unsent_turn.release_finished_turn`, so console_runtime.py is 1 line shorter than its budget, which is lowered to 7221. ConsoleTranscript drops its redundant `can_focus = True` (ScrollableContainer sets it) for `FOCUS_ON_CLICK`, keeping console_transcript.py at its 8536 budget. It never raises: a failure logs `exception_type` only.
- Matching: an entry is retired only when its text and its attachment ids equal the sent request's, so the same words sent without the image keep the entry.
- Tests (red at 1a73363bf1): Tests/Chat/test_console_runtime_shutdown.py::test_an_accepted_send_retires_a_shelf_entry_only_with_its_attachments and ::test_a_shelf_that_cannot_be_tidied_still_releases_the_turn.
- Diagnostic inventory: one new TASK-492 call, `logger.warning("Console sent-turn shelf cleanup failed (exception_type={})", type(exc).__name__)`, with no draft text or ids. Docs/security/production-diagnostic-inventory.json was regenerated after reading it with `--statements`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
