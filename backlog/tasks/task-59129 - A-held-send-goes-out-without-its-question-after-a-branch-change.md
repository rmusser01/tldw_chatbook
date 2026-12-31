---
id: TASK-59129
title: A held send goes out without its question after a branch change
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 21:15'
labels:
- bug
- console
priority: high
dependencies:
- TASK-58463
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A send can be held on a card (Save & Send, Send without capture, the Library and compaction cards) while the user moves to another branch, uses `/rewind`, or deletes the held question. The request is built from the branch shown, so a card button that continues the send can send a request without the question and keep the reply as an answer to something else. If the question was deleted, the send stops without a word and blocks the chat's later sends. TASK-58463 closed this for Save & Send only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No card button sends a held question that is not on the branch shown, in a temporary chat and after a plain Save chat
- [x] #2 The held send stays paused, and is sent once with its question when the question is shown again
- [x] #3 A held send whose question was deleted can be cancelled, and the chat's next send goes on
- [x] #4 Compact and send makes no summary while the question is not shown
- [x] #5 The card says why nothing was sent
- [x] #6 A send that is refused after Retry (a hook, the emergency stop, a busy workspace, a cancel, an error) is held on a card again or dropped, so it never locks the chat, and text typed meanwhile is kept
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with tests that press the real card buttons, with the question off the branch shown and with it deleted.
2. Check for the question in `_continue_prepared_submission`, after the provider check, for sends that are not committed yet, and again where the send waits afterwards.
3. Refuse before the work that cannot be undone: the save in Save & Send and the summary in Compact and send.
4. Give the pause its own reason, so the card does not blame the provider.
5. Check on the mounted card whether a refusal's reason is shown.

## Implementation Notes

A send that is not committed yet now goes on only while its question is on the branch shown. Otherwise it is held again with the new pause kind `QUESTION_NOT_SHOWN`; its card says why and offers Retry send and Cancel send.

**Cause.** The request is built from the branch shown, and the held preparation was never compared with it. On the old code, Send without capture from a temporary chat sent the earlier messages only and kept the reply under the earlier turn. In a chat saved meanwhile, the turn was accepted and then blocked. With the question deleted, a `KeyError` left the preparation READY: no card, no reason, and every later send refused.

**Where it is checked** (`_held_question_is_shown`):

- `_continue_prepared_submission`, after the provider check, for every card button.
- `_submit_draft_body`, because hooks and tool checks take time: before the question is read, before the request is built (a first send that has a preparation is covered here too), and before the send is committed.
- Compact and send refuses before it writes a summary. It and Send without compacting keep their own card. Save & Send keeps its own, stricter check from TASK-58463, which must come before the save.
- Committed sends are not checked: their request is frozen, so another branch does not change it (`test_a_saved_send_goes_on_from_another_branch`).

**A refused card action.** It is silent only when the send is no longer paused, because the card is then gone. That case now shows the reason as a notice (`markup=False`). A send that is still paused already showed it on its card, so nothing was added there.

**After Retry** (found by the last reviews). Retry moves a held send to COMMITTING, the other card buttons to READY. A send refused after that (a hook, a busy workspace, a stored-capture update, a cancel, an error) could stay there: no card, no Cancel, and every later send refused. The same happened after a DESTINATION_CHANGED hold before this change. `_settle_refused_continuation` now ends that when `submit_draft` comes back and the send's commit has not begun:

- The question is still sendable: the send is held again. A compaction hold gets its own card back, because nothing else keeps its text and attachments (Compact and send then only sends, once its summary is written); any other send gets the PERSISTENCE card with Retry and Cancel. A queued send's entry goes back to its queue, and the next Retry sends it.
- The refusal marked the question as failed (a blocking hook, the emergency stop, a cancel): the send is dropped, because a failed row is left out of the next request. `_abandon_preparation` now works from COMMITTING too.

A dropped send without a draft revision no longer replaces text typed meanwhile (`cancel_preparation`). A retry after the last check no longer writes its skill notes a second time.

**Limits, all older than this change:**

- Send without capture still sends a question again that Continue has already answered. It was not refused here, because Cancel, the only other way out, deletes that question and its reply while the chat is temporary.
- The commit itself still waits after the last check, so a branch change in that moment can still attach the reply to the branch shown.
- After going away and back, Compact and send can refuse with "Conversation changed before compaction could start."; Send without compacting works. The User Guide says so.
- A queued send held this way can answer Retry with "could not be saved" until the queue's own review is done. It is not sent.
- A `/` or `$` draft with capture off has no preparation, so nothing compares its question with the branch shown while it is being checked.

**Files:** `console_chat_controller.py`, `console_chat_store.py`, `console_turn_preparation.py`, `provider_continuation_recovery.py`, `session.py`, their size rows, the Console context guide page, and tests in `test_console_temporary_capture_flow.py`, `test_console_compaction_ask_hold.py`, `test_console_turn_preparation.py`, `test_console_trace_request_missing_pause.py`, `test_console_trace_first_send_atomicity.py` and `test_console_automatic_library_preparation.py`.

**After the rebase onto PR 4605's head 4182b4af46 (on dev 0001434604, 2026-12-30).** Only the `session.py` size row changed (7,083). The changed test files: 458 passed. The wider Console files: 827 passed, 2 failed, both cases of `test_first_trace_factory_failure_has_actionable_uncaptured_recovery`, which fail on that head too.

**Checks (2026-12-30, on PR 4605's head 6727ae38ee).** The changed test files: 458 passed. The new flow and first-send tests fail on that head without this change. The wider Console files: 825 passed, 4 failed. Those four fail on that head too: both cases of `test_first_trace_factory_failure_has_actionable_uncaptured_recovery`, and two tests in `test_console_library_pause_recovery.py` that fail at random (`test_cancel_after_a_resend_...`, `test_a_card_retry_whose_failed_commit_...`; same rate in 20 runs each). `test_a_card_action_interrupted_after_its_send_went_out_...[Retry Library search]` failed once here and not again in 26 more runs; the cause is not known. Not tried by hand in the running app.
