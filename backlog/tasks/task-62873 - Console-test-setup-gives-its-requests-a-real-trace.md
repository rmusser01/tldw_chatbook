---
id: TASK-62873
title: Console test setup gives its requests a real trace
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 23:00'
labels:
- testing
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
About 20 Console UI test files share one setup that replaces the provider call with a double. The trace check reads the call's signature, and the double hid it, so no captured request that used the double was ever really traced: a chat's first one was recorded as an "unavailable" marker, and the next one was refused. That made a working journey look broken (Save & Send in a temporary chat with earlier turns) and would hide a real trace failure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A captured request that uses the setup's own double is recorded as a complete trace
- [x] #2 A UI test covers Save & Send in a temporary chat with one finished turn: the question is sent with the earlier turn and traced as complete
- [x] #3 That test fails with the old double and passes with the new one
- [x] #4 Every test file that uses the setup gives the same result before and after, or the difference is explained
<!-- AC:END -->

## Implementation Plan

1. Wrap the double in `_received_console_case` with `functools.wraps` over the real `chat_api_call`.
2. Add the Save & Send journey test and check it against both doubles.
3. Run all files that use the setup on the base and on the change, and compare the results test by test.

## Implementation Notes

The double in `_received_console_case` is now wrapped with `functools.wraps(Chat_Functions.chat_api_call)`, as other Console tests already do. `project_chat_handler_kwargs` reads that signature to rebuild the request for the trace check.

**New test.** `test_save_and_send_after_a_finished_turn_is_sent_and_traced`: a temporary chat with one finished turn, Capture On, a held question, Save & Send. It checks what was sent, that the call's row is `complete`, and that the chat's trace holds no "unavailable" marker. The row settles just after the reply is shown, so the test waits for it. It reads only its own chat's rows, because the tests of one process share a database.

**Workarounds removed.** Four tests turned capture off because this setup refused a second captured message. They now keep it on: `test_a_chat_saved_while_a_new_send_is_checked_gets_its_reply`, `test_a_queued_message_still_gets_its_reply_after_a_save`, and both tests in `test_console_stop_connecting_tools.py`. Two of them have their own double, which is wrapped too.

**Evidence (2026-12-30, on dev 0001434604).** With the old double the new test stops at "Trace capture could not start" (`surface_provenance_mismatch`). With the new one it passes alone and with its whole file in one process. All 20 files that use the setup give the same result before and after: 284 tests pass on both, plus the new one. The four tests without their workaround pass with capture on.

**Left as they are.** Five other doubles still have a bare signature: two in `test_console_received_intent_feedback.py` (one of them also serves `test_console_received_route_wrapped_collaborators.py`), one each in `test_console_temporary_capture_flow.py`, `test_console_poll_reconciliation.py` and `test_console_send_start_window.py`. None of their tests checks a trace. `test_console_accepted_setup_stop.py` and `test_console_stop_during_failed_commit.py` also turn capture off, without saying why.

Files: `test_console_received_intent_feedback.py`, `test_console_temporary_capture_flow.py`, `test_console_stop_connecting_tools.py`.
