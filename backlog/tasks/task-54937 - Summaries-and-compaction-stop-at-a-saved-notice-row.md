---
id: TASK-54937
title: Summaries and compaction stop at a saved notice row
status: Done
assignee:
- '@claude'
created_date: '2026-12-28 19:50'
labels:
- bug
- console
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Some notices in a chat are saved with it, for example "Send blocked by hook: ...", the text a prompt hook adds, or "Citation repair canceled by user.". Once a chat holds one, its turns can no longer all be summarized, also after a restart: long chats keep going out in full, and Compact now answers as if the chat were too short.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With such a notice between, inside or after its exchanges, a long chat is still compacted automatically
- [x] #2 In such a chat, Compact now and both Summarize actions in `/rewind` work, also when the notice is the newest row
- [x] #3 The notice text is in no summary request
- [x] #4 The stored summary is used in the next message sent to the model
- [x] #5 Summaries made before this change stay valid
- [x] #6 Automatic compaction during an agent wake still leaves the exchange that the wake answers in the chat
<!-- AC:END -->

## Implementation Plan

1. Reproduce it with tests that go through a real blocking hook, a real context hook and the citation notice, restart the chat, and use each of the four summary paths.
2. Leave saved SYSTEM rows out of the units that `complete_durable_units` builds. Keep them in the snapshots, so the commit fence and the stored digests do not change.
3. Adjust the three checks that compare the last unit with the newest saved row.
4. Check with a real wake that automatic compaction does not fold the exchange that the wake answers (asked in review).

## Implementation Notes

A request to the model never carries a saved SYSTEM row, so no summary unit does either. `complete_durable_units` leaves those rows out, and the notice text is therefore in no summary. The checks for Summarize from, for `/rewind` and for the retry fence now compare with the newest row that is not a notice.

The snapshots still hold the notices. The digests of stored summaries and the commit fence use the snapshots, so both are unchanged.

An agent wake saves its notice and its empty reply row before the chat is compacted. The empty row keeps the exchange that the wake answers unfinished, so automatic compaction does not fold it. A new test with a real wake pins this; it needed no code.

Not covered:

- In a running session, a blocked send also leaves the refused question in the chat, unsaved. That stops compaction until a restart, and TASK-54527 (PR 4557) fixes it.
- An exchange with a second reply (after a wake, or after Continue) still ends the units: TASK-33621.155.
- With Capture On, the first send after a summary is refused when a "Citation repair canceled by user." row lies between turns that are still sent. With one such row this was so before the change. A chat that an earlier notice kept from being summarized can now reach it too. ADR-337 lets the trace proof pass over a hook's rows only, so it needs its own decision.

The User Guide already describes these actions as working, so it did not change.

Files: `Chat/console_context_compaction.py`, `UI/Screens/chat_screen.py`, and four test files under `Tests/Chat`.
