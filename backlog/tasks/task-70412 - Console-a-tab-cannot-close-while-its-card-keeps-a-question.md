---
id: TASK-70412
title: Console a tab cannot close while its card keeps a question
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 19:00'
labels:
- bug
- console
priority: high
dependencies:
- TASK-68931
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A question that was not sent is taken back when its send ends. When it cannot be removed, for example because the database is locked, two problems remain. A tab whose send waits on a card cannot be closed, and after one failed attempt it refuses to close until the app restarts, even when the database works again. A first send that is already being saved gets a card, but the user sees the database error instead of why the send stopped.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A tab whose send waits on a card, or is being saved, closes although its question cannot be removed
- [x] #2 A first send that stops while it is being saved shows why it stopped, not a database error, and keeps its card
- [x] #3 A question on a card counts as not sent, and a Retry sends a request that contains it
- [x] #4 Cancel on a card keeps the card when the question cannot be removed
<!-- AC:END -->

## Implementation Plan

1. Reproduce both with a failing removal, for every exit of a send that is being saved.
2. Let a closing tab cancel a paused send without needing its card.
3. Let a first send that stays on its card report its own reason.

## Implementation Notes

**A tab that could not be closed.** Closing a tab cancels its paused send, and that cancel put the send back on its card whenever the question could not be removed. The error left the close half done, so every later close refused. `cancel_preparation` now takes `keep_card`. A closing tab passes False: the send ends, the question is marked as not sent, and the tab goes. The user's own Cancel still keeps the card.

**The database error.** `_abandon_preparation` raised the removal's error over the reason the send had stopped with. When the send went back to its card it now logs the error type and returns, so the caller reports its own reason. A card's Retry still raises, because that error is what returns the send to its card. A Stop during a failed save (`console_native_commit.py`) follows the same rule.

**A question on a card counts as not sent.** Three gaps showed up on the way:

- A send that stopped while being saved kept a question that no longer counted as pending, so saving a temporary chat saved it as sent. It is pending again.
- When the app shut down before the send was accepted, or a queued send could not be bound, the question lost its place in the chat, and Retry sent an empty request. Both now end through `_end_refused_send`.
- A send that ended by raising left a shelf entry that did not name its card, so Restore was still offered after Retry had answered. `paused_send_of` names it, also for phone and voice turns, which have no draft.

**Not changed.**

- When a tab closes over a question that Continue had already answered in a temporary chat, the question shows as not sent until the tab is gone. Nothing saved is lost.
- Retry on the card of a refused hook continuation cannot work, because its queue entry is used up. Cancel works. This is older than this task.

**Files.** `console_chat_store.py`, `console_chat_controller.py`, `console_native_commit.py`, `console_unsent_turn.py`, `console_send_start.py`, tests in `test_console_unsettled_send_exits.py`, the User Guide's Console basics page, two size-ratchet rows and the diagnostic inventory (two warnings that name only an error type).

**Checks.** All new test cases fail without the change. An independent review found no critical problem; its findings are fixed or listed above. Not checked in the running app.
