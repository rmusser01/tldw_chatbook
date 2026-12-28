---
id: TASK-52063
title: Continue on an earlier reply fails after a refused send
status: Done
assignee:
- '@claude'
created_date: '2026-12-27 23:50'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send is refused before it reaches the model (for example because the llama.cpp server is down), the question stays in the chat as a failed row and is not saved. Continue on an earlier reply then always fails with "Mix-in attempt could not be saved; response was not sent.", even once the server is back, and no request goes out. The user can neither continue that reply nor retry the failed one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a refused send, Continue on an earlier reply sends its request and shows the reply
- [x] #2 Retry, Regenerate and Continue of that new reply work too
- [x] #3 The refused question is in no request, no hook input and no saved turn of these actions
- [x] #4 The refused question itself cannot be continued; the app says to send it again
- [x] #5 The saved reply belongs to the last question that was sent
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with a test that goes through a real refused send; try Retry and Regenerate on the earlier reply as well.
2. Find every place that takes the nearest user row above a reply as the owner of its turn.
3. Skip a refused question there, with the existing `is_refused_echo` check.
4. Check the reported steps in the running app, on a scratch profile.

## Implementation Notes

A refused question stays in the chat as a failed row that was never saved. Many places looked for "the nearest user row above the reply" to find the question a reply answers, and took the refused row. Continue then tried to record its attempt under a question that is not in the database, and stopped.

- `turn_user()` in `Chat/console_message_actions.py` is the new shared lookup. It skips refused questions with the existing `is_refused_echo` check.
- It is used for the owner of a mix-in attempt, the hook input of a replayed reply, and the turn of a captured Retry, Regenerate or Continue. Library activity, the character's mood text and the response-rule task root skip the refused row the same way.
- `_provider_messages_through_message` drops refused questions. Without this, a second Continue sent the refused question to the model.
- Continue on the refused question itself sends nothing and says "This message was not sent. Send it again to get a reply."
- `Docs/User_Guide/console/chat-basics.md` describes both.

Retry and Regenerate directly on the earlier reply already worked before the change.

Evidence (2026-12-28, branch rebased on `origin/dev` 23ffd361bd):

- The new tests in `test_console_turn_resend.py` and `test_console_trace_action_calls.py` go through a real refused send. The Continue cases failed before the repair.
- The reported steps were run in the app on a scratch profile with a fake llama.cpp server: Continue twice, Regenerate, and Continue on the refused question. No request held the refused question, and every reply was saved under the last question that was sent.

Left as is: undoing a captured Continue that is refused can clear the saved branch pointer when the last row was never saved. Any unsaved last row does this, and did before this change.
