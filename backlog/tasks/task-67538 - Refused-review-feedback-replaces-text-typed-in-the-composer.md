---
id: TASK-67538
title: Refused review feedback replaces text typed in the composer
status: Done
assignee:
- '@claude'
created_date: '2027-01-01 18:20'
labels:
- bug
- console
priority: high
dependencies:
- TASK-67512
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review feedback on selected text is written in its own box and sent as the next turn, while the composer may hold text the user is still typing. If that send is refused, cancelled or stopped after it was handed over, the feedback can be written into the composer over the typed text, which is then lost. The guide promises that the composer draft is left alone.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Typed text stays in the composer when review feedback is refused, cancelled or stopped after it was handed over
- [x] #2 The refused feedback is offered once, as an unsent turn beside the typed text
- [x] #3 A refused composer send, and feedback cancelled over an empty composer, is given back to the composer with its attachments as before
<!-- AC:END -->

## Implementation Plan

1. Reproduce the loss through the real Console screen: refused at once, held for compaction, and stopped during a failed save.
2. Send text that was not captured from the composer without a draft revision while the composer holds text, as voice sends already are.
3. Check every reader of the revision, then run the tests of the send, refusal and recovery paths.

## Implementation Notes

The loss was real. Review feedback carried the draft revision of whatever was typed, although it never came from the composer. While that text was left untouched, `ConsoleChatStore.cancel_preparation` took the feedback for the typed draft's own send and wrote it over the text. This was reproduced through the real screen for feedback held for compaction and then refused or cancelled, and for feedback stopped during a failed save, where the typed text was gone without an unsent turn.

**Not affected:** feedback sent while the emergency stop is already on. The send gate refuses it before the handover and TASK-42655 already keeps both texts.

**Change.** One rule, `owned_draft_revision` in `UI/Console_Modules/sent_draft.py`, used where `wiring.py` builds the send's request (`wiring.py` is at its size limit): text without a captured draft carries no draft revision while the composer holds text. TASK-67512 already leaves typed text alone for such a send and offers its message as an unsent turn. Over an empty composer the revision stays, as for a voice send, so **Cancel send** still gives the message and its attachments back there. The first version dropped it there too; the review caught that.

**Tests.** `Tests/UI/test_console_compaction_hold_refused_resume.py`: feedback cases beside the voice and phone ones (held then refused or cancelled, stopped during a failed save) and Cancel over an empty composer. The tests must not type the same text again after the send: that moves the revision and hides the loss.

**Known limits, not changed here.**

- **Cancel send** on a trace card gives the text back only to an empty composer, so feedback cancelled there beside typed text is not offered again. Before this change it replaced the typed text instead. TASK-68143 (PR 4653, still open) will keep such a message.
- A key typed in the moment while feedback is being prepared refuses it; its text is kept as TASK-42655 describes.
