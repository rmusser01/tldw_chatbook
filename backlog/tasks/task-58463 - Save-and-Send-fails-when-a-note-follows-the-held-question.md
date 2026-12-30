---
id: TASK-58463
title: Save & Send fails when a note follows the held question
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 18:00'
labels:
- bug
- console
priority: high
dependencies:
- TASK-55873
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In a temporary chat with Capture On, a send is held on a card that offers Save & Send. When a note stands under the held question, such as the "@" file note that the send itself adds or the answer of a command, Save & Send does nothing: the chat stays temporary and the question stays unsent.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Save & Send saves the chat and gets its reply when an "@" file note stands under the held question
- [x] #2 Save & Send saves the chat and gets its reply when a command's answer stands under the held question
- [x] #3 The question is saved once its send is accepted, and the reply is saved under the question
- [x] #4 Save & Send saves and sends nothing while the held question is not on the branch shown, and works again once it is
- [x] #5 Save & Send sends nothing when Continue already answered the held question
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a test that drives the real card, once with an "@" draft and once with a note added while the question is held.
2. Remove the store's argument that names the held question: a save already leaves out every question whose send is not accepted yet, with the notes under it (TASK-55873).
3. Check every caller, and set the size rows of the two files.
4. From review: the old argument also refused a question that is off the branch shown. Keep that in `save_and_send`.

## Implementation Notes

`save_and_send` passed the held question to `promote_ephemeral_session` as `excluded_transient_message_id`, and the store accepted it only as the active leaf with nothing under it. An "@" draft adds its own note under the question, so Save & Send could never work for such a send, and the card gave no message.

The argument is removed. TASK-55873 already leaves out every question whose send is not accepted, with the notes under it, so the argument added nothing to the save itself. `save_and_send` was its only caller.

**What the old check also did.** It refused Save & Send when the question was no longer the active leaf, for example after a swipe to another branch or a `/rewind`. The request is built from the branch shown, so without that check the send would go out without its question, and a deleted question would block the chat after the save. The same check refused a question that Continue had already answered; without it, Save & Send accepted that question a second time. `save_and_send` now requires the question to be the last row shown, not counting notes.

**Limits, as before this change.** Send without capture has no such check, and neither has a card that is used after a plain Save chat (TASK-55873 lists that a continued question is then stored twice). A refused card action shows no message.

**Tests stay on the first question.** In this test setup, with Capture On, the second message of any chat stops with "Trace capture could not start". A chat that was never temporary does the same, so it is not a fault of Save & Send.

Files: `console_chat_store.py`, `console_chat_controller.py`; tests in `test_console_temporary_capture_flow.py`; two size rows.
