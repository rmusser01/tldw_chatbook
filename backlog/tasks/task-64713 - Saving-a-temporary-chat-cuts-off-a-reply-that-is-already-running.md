---
id: TASK-64713
title: Saving a temporary chat cuts off a reply that is already running
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 18:00'
labels:
- bug
- console
priority: high
dependencies:
- TASK-58637
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary chat can be saved while Continue, Retry, Regenerate, a message that starts with `$` or `/`, or an automatic follow-up is still being answered. The save stores the words that are there at that moment. If the reply ends while the save is writing, the chat comes back after a restart with a cut-off reply that is shown as complete. Rows of a live voice chat that are added during the write are missing altogether.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While any reply is running in a temporary chat, saving it is refused with a notice that says what to do, and the running reply is not disturbed
- [x] #2 After the reply has ended, the chat is saved and comes back after a restart with the whole reply
- [x] #3 While a voice chat is live in a temporary chat, saving it is refused with a notice; it can be saved once the voice chat has ended
- [x] #4 A save that starts in the moment between a turn's check for a running save and its first row does not miss the turn
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with replies that end, and rows that are added, while the save is writing on its own thread.
2. Refuse the save once it is reserved if a turn is adding its first rows, a reply is running, or a voice chat is live.
3. Show the reason of the refusal instead of the general failure notice, also for Save & Send.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A save of a temporary chat is now refused while work is running in it. The notice says what to do, and the chat stays temporary.

- `Chat/console_ephemeral.py`: the store keeps a small set of marks. A turn sets one in `wait_for_temporary_save`, and its reply sets another through `holds_temporary_save`, a decorator on `stream_assistant_response`, the one function every reply runs through. A live voice chat sets a third. The save checks them after it has reserved the chat, so a turn that starts later waits, and one that started earlier is seen. This closes the gap that the `ponytail:` comment of TASK-58637 named.
- Each running reply has its own mark, because a stopped reply can end after the next one has begun.
- A run reads as complete a moment before its turn returns. A save pressed right then waits up to 5 seconds for the turn (`wait_for_closing_turn`) instead of being refused. The save's worker group is now per chat, so a save in another chat does not cancel one that waits.
- Save & Send shows the same reason and "Nothing was sent."
- Pictures and videos needed no change: `EPHEMERAL_BLOCKED_ACTIONS` blocks both in temporary chats.

Reproduced first: Continue, Regenerate and a `$` message that ended during the write came back cut off and marked complete, and a voice row was missing. The new tests fail when the matching mark is ignored (checked for each mark) and pass with it.

Not covered: token usage of a sub-agent that outlives its turn can still arrive during a write and be left out of the saved chat. No text is affected.
Verified on 2026-12-29 on top of PR 4630 (22f727d7d4): the changed test files and the tests CI selects for the change pass, except tests that fail the same way on that base. `test_h3_start_immediately_paints_enabled_stop_on_live_screen` has a 0.5 s limit and failed in 4 runs on a busy Mac; timed, its wait is the same with and without the change.
<!-- SECTION:NOTES:END -->
