---
id: TASK-68931
title: Console a refused first send can block its chat
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 16:00'
labels:
- bug
- console
priority: high
dependencies:
- TASK-64937
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A send can be refused before it is accepted, for example by the emergency stop or a failing hook. Its question is then taken back. When a first send's question cannot be removed because the database is locked, the send never ends. It has no card with Retry or Cancel, and every later message in the chat is refused with "Another send is still preparing for this conversation." until the tab is closed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a first send is refused and its question cannot be removed, the next message in the chat is accepted
- [x] #2 The question stays visible as not sent, its text is back in the composer, and no later request contains it
- [x] #3 The user sees why the send was refused, not a database error
- [x] #4 A queued message refused this way goes back to its queue and is sent once when the queue resumes
- [x] #5 A send run from its card still goes back to that card when its question cannot be removed
<!-- AC:END -->

## Implementation Plan

1. Reproduce it for each refusal before the acceptance, in saved and temporary chats, with a failing removal.
2. Let the cancel of a send without a card succeed when its question cannot be removed, and mark that question as not sent.
3. Keep the card for a send that has one.

## Implementation Notes

`ConsoleChatStore.cancel_preparation` ended a send only if its question could be deleted first. A paused send then stays on its card, but a first send has none and kept its chat for good. The cancel of a send that is not paused now succeeds anyway, and its question stays in the chat marked as not sent. All callers pass here, so this also covers a user's Cancel, a cancelled send and closing the tab.

- A send run from its card can be "ready" while it runs. `ConsoleChatController._abandon_preparation` pauses it first, so it goes back to its card as before (TASK-64937).
- A queued message refused by a stop no longer tries to remove its question a second time, which raised the same database error again.
- The mark is made outside the preparation lock, as the store's lock order asks.
- One new warning names only the exception type; the diagnostic inventory row was read and regenerated.

Not changed: a tab whose send waits on a card still cannot be closed while the question cannot be removed. A first send that is already being saved gets a card, but the user can see the database error. Both existed before.

Verified on 2026-12-30 on this branch in the real app, with a scratch profile, a local fake model and a removal that fails: the refusal is shown with Restore and Discard, the next message is answered, and the request holds no refused question. The same steps on the base branch show no refusal and block the next message.

Also run: the 64 test files that CI selects or that use the changed functions. 60 pass. In the other four (`test_console_chat_start.py`, `test_console_agent_progress.py`, `test_console_runtime_shutdown.py`, `test_console_library_pause_recovery.py`) the same tests fail on the base branch, some always and some at random.

Modified: `tldw_chatbook/Chat/console_chat_store.py`, `tldw_chatbook/Chat/console_chat_controller.py`, `Docs/security/production-diagnostic-inventory.json`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Chat/test_console_unsettled_send_exits.py`, `Tests/Chat/test_console_refused_retry_question.py`, `Tests/Chat/test_console_fork_transition_census.py`.
