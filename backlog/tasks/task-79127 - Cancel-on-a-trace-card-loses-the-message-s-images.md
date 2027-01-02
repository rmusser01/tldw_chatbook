---
id: TASK-79127
title: Cancel on a trace card loses the message's images
status: Done
assignee:
- '@claude'
created_date: '2027-01-01 12:00'
labels:
- bug
- console
priority: medium
dependencies:
- TASK-68143
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send's trace cannot be saved, the send stops on a card that offers Cancel send. Cancel gives the text back, but images and files sent with the message are deleted with it, so the user has to find and attach them again. A message that was only an image is lost completely.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Cancel on either trace card, the message's attachments are staged again in the chat it was sent from, in their order, with the text
- [x] #2 If a follow-up is that chat's draft, the attachments wait with the message as its unsent turn, and Restore stages them once
- [x] #3 A message that had attachments and no text is given back the same way
- [x] #4 Another chat's attachments and shelf are never touched, and attachments staged after the press stay
- [x] #5 A refused Cancel gives no attachment back, and none is ever staged twice
<!-- AC:END -->

## Implementation Plan

1. Reproduce through the real Console screen, for both trace cards.
2. Take the attachments from the saved send before Cancel retires it, and return them where the text goes.
3. Check the image-only message and attachments that are still staged.

## Implementation Notes

The loss was real on both cards (`TRACE_CALL` and `TRACE_PROVENANCE`).

**Cause.** A trace pause comes after the save. The attachments have left the composer by then, and Cancel deletes the question row that holds them. TASK-68143 gave only the text back.

**Change.** The saved send keeps the attachments as they were staged until Cancel retires it. `saved_send_attachments` (`console_unsent_turn.py`) reads them before the action. `return_cancelled_trace_send` (was `return_cancelled_trace_text`) puts them where the text goes: staged in the message's own chat, or in its unsent turn when a follow-up is there. A message with attachments and no text is now given back too. The shelf says "your message is kept here" instead of "its text is kept here".

`session.py` grew by two lines, to its size budget of 7088, which is unchanged.

**Tests.** New cases in `Tests/UI/test_console_trace_cancel_tab_switch.py` drive the real screen, runtime, controller, store and database.
All 14 failed on the unfixed code because the attachments were missing. All 31 cases in the file pass now.

59 related test files and the module size ratchet were run on PR 4645 at d0c506295c with this change. 33 tests fail: 28 that were already failing on an earlier head of that branch (2e68b97fee), and 5 in `test_console_surface_refusal_recovery.py` and `test_console_trace_capture_recovery_flow.py` that fail the same way on d0c506295c without this change. The surface-refusal `cancel` case stops before it presses its button, so it does not test this change. Preflight and the Ruff gate pass.

**Known limits.** Both are older.

- An attachment staged after the press stays, next to the returned ones, so a chat can hold more than five. Leaving the Console and coming back then keeps only the first five. Restore on the shelf can do the same.
- A one-time `/prefill` and staged Library evidence are not given back by this Cancel.
