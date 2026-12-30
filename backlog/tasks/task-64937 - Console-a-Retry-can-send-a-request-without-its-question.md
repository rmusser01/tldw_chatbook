---
id: TASK-64937
title: Console a Retry can send a request without its question
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 18:05'
labels:
- bug
- console
priority: high
dependencies:
- TASK-58147
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A paused send can be refused when the user presses **Retry send**, for example by the emergency stop or a failing hook. The question is then taken back. When it cannot be removed because the database is locked, the send returns to its card. The next Retry is accepted, but the request leaves the question out, so the model answers something the user did not ask. TASK-58147 (PR 4633) already fixed the other half: a refused Retry no longer blocks the chat's later messages.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When a refused question cannot be removed, its send is back on its card and the next Retry sends the question
- [x] #2 This holds for a send paused by a Library search and for one paused by a changed provider, and for a queued message
- [x] #3 A refused first send, which has no card, still marks a question it cannot remove as not sent, as before
- [x] #4 A Retry refused by a blocking hook, a skill, a failed request build or a busy workspace leaves the chat usable, and so does a refused agent chat start
<!-- AC:END -->

## Implementation Plan

1. Reproduce it on PR 4633 with a question that cannot be removed.
2. End the send first at every refusal before the acceptance, and mark its question afterwards, unless the send is back on its card.
3. Pin the refusals that the tests of TASK-58147 do not cover.

## Implementation Notes

Builds on TASK-58147 (PR 4633), which ends a refused send on every exit. Only the order was still wrong: the question was marked as failed first and its send ended afterwards. When the removal then failed, the send went back to its card with a failed question, and a request leaves failed questions out.

- `ConsoleChatController._end_refused_send` ends the send first and marks its question afterwards. It leaves the question alone when the send is back on its card. All twelve places that did both now call it.
- A send resumed from its card can be "ready" while it runs (after a Library search, for example) and only returns to its card at the end, so its state alone does not show that it has one. `_sends_run_from_card` holds the sends that run from their card.
- The mix-in check inside a send no longer marks the question itself; the send's exits do that. A send the card's own mix-in check refuses goes back to its card too.

Not changed: a first send whose question cannot be removed still has no card, and its chat still refuses later messages until it is closed. A review also found that a Retry pressed after the user switched to another branch saves the turn there without starting a response. Both existed before.

Modified: `tldw_chatbook/Chat/console_chat_controller.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Chat/test_console_chat_start.py`. Added: `Tests/Chat/test_console_refused_retry_question.py`.
