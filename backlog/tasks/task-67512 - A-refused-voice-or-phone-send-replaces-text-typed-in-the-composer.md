---
id: TASK-67512
title: A refused voice or phone send replaces text typed in the composer
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 21:35'
labels:
- bug
- console
priority: high
dependencies:
- TASK-67411
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A hands-free voice turn or a message sent from a paired phone can go out while the composer holds text the user is still typing. If that send is refused or stopped, its own text can be written into the composer and the typed text is gone for good.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Typed text stays in the composer when a voice send is refused, with and without a compaction hold before it
- [x] #2 The refused voice text and its attachments are offered as one unsent turn beside the typed text
- [x] #3 Typed text stays in the composer when a message sent from a phone is refused or stopped
- [x] #4 A refused composer send, and a refused voice send over an empty composer, is given back as before
<!-- AC:END -->

## Implementation Plan

1. Reproduce the loss through the real Console screen: held, refused at once, and from a phone.
2. Make the shared cancel write a draft only when the send still owns it, or when it is empty.
3. Run the tests of every caller of that cancel.

## Implementation Notes

The loss was real, and wider than first suspected: no compaction hold is needed. On the unfixed store, speaking over typed text with the emergency stop on already replaced it. A phone send was seen to lose the typed text in one case, **Stop** during a failed save. When it was refused at once, the composer was already left alone.

**Cause.** These sends carry no draft revision, because they own no draft. `ConsoleChatStore.cancel_preparation` read "no revision" as "write the text back regardless".

**Change.** One condition in `console_chat_store.py`: without a revision, the text goes back only into an empty or blank draft (as TASK-59129 does when it drops a held send). Every refusal passes through this function, so no caller changed. The unsent turn already keeps the text and attachments when the composer holds something else.

**Tests.**

- `Tests/UI/test_console_compaction_hold_refused_resume.py`: a held voice send refused or cancelled, with text typed before or after speaking; voice and phone sends refused at once; a voice send over an empty composer; Stop during the failed save of a voice or phone send. They use the real screen, runtime, controller, store and database. The held Cancel cases and the phone send refused at once passed before the fix too and stay as guards.
- `Tests/Chat/test_console_received_intent_inputs.py`: one test had pinned the overwriting. It now states the new rule for a typed, an empty and a blank draft.

**Known limits, not changed here.**

- A send refused over an empty composer is in the composer and also listed as an unsent turn, as every refused composer send is.
- **Cancel send** on a trace card gives the text back only if the composer is empty, as the guide says. That holds for composer and voice sends alike.
- Review feedback sent while text is typed does carry the typed text's revision, so its refusal may still replace that text. This was found by reading only.
