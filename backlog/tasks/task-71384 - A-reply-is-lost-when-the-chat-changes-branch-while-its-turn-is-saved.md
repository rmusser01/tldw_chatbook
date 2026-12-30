---
id: TASK-71384
title: A reply is lost when the chat changes branch while its turn is saved
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 16:20'
labels:
- bug
- console
priority: medium
dependencies:
- TASK-59129
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The user can move to another branch with `<` / `>` while a message is being saved for sending. The reply is then put under the branch shown, not under its question. The turn is saved, but nothing goes to the model, the chat says "Mix-in attempt could not be saved; response was not sent.", and it refuses new messages until Retry response or Discard is pressed. A busy database makes the wait long enough to hit. In a temporary chat the reply shows up under the wrong question.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A message whose chat moved to another branch while it was saved is sent once, with its question, and its reply stands under that question
- [x] #2 This holds for a first press and for Retry on a card
- [x] #3 It holds in a temporary chat
- [x] #4 The chat takes the next message afterwards
- [x] #5 Retry pressed after a branch change keeps its card, and sends the question once it is shown again
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a branch change inside the save, for a first press and for Retry.
2. Put the reply under the question that the commit recorded, in the store step every durable send goes through.
3. Do the same where a send that saves no turn is accepted.

## Implementation Notes

The reply of a sent message now goes under its own question, whatever branch is shown when the save ends.

**Cause.** The commit saves the reply under its question, but the chat put it under the branch shown. The step before the request then took the last question above the reply, an older one, for the turn's own. The database refused that attempt, so nothing was sent.

**Fix.** `ConsoleChatStore.show_question_branch` returns to the question's branch when the question is off the branch shown. It is called where the committed turn is copied into the chat (every durable send and its recovery), and where a send without a durable turn is accepted.

**Must land after TASK-59129 (PR 4658).** That change checks that the question is shown before the request is built. Without it, a branch change before that point would now send a request without the question, because the mismatch above no longer stops it. This branch therefore sits on PR 4658's head.

**What TASK-59129 already covers.** The switch while a card is up, followed by Retry, which this work started from. It has its own test here: Retry after a failed save, away from the question, is refused and keeps its card.

**Files:** `console_chat_store.py`, `console_chat_controller.py`, their size rows, `branching-and-rewind.md` and `Tests/Chat/test_console_reply_under_its_question.py`.

**Checked** on 2026-12-30, on PR 4658's head `53578cfe33` (dev `7b4ece594f`): 5 of the 6 new tests fail without the fix and all pass with it. The 21 closest other test files pass, except `test_a_refusal_that_closes_the_card_says_why[False]`, which fails 6 of 6 times with and without this change. Preflight and the Ruff gate pass. An earlier run of 84 more files, on 4658's previous head, found no failure that this change causes. Not tried by hand in the running app.
