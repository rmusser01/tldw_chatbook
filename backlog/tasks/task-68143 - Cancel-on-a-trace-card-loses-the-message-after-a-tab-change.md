---
id: TASK-68143
title: Cancel on a trace card loses the message after a tab change
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 05:40'
labels:
- bug
- console
priority: high
dependencies:
- TASK-67411
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a send's trace cannot be saved, the send stops on a card that offers Cancel send. The message was already saved by then, so the composer is empty and Cancel removes the only copy. If the chat tab changes right after the press, the text comes back nowhere.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Cancel and a tab change, the message is the draft of the chat it was sent from, on both trace cards
- [x] #2 If a follow-up is that chat's draft, the follow-up stays and the message is offered as an unsent turn of that chat
- [x] #3 The other chat's draft, composer and shelf are never touched
- [x] #4 The same holds when the card is closed right after Cancel took effect
- [x] #5 The message is never given back twice, also when the composer is cleared or sent on during the repaint
- [x] #6 A refused Cancel changes neither the draft nor the shelf
<!-- AC:END -->

## Implementation Plan

1. Reproduce through the real Console screen, for both trace cards and both moments of a tab change.
2. Give the text back to its own chat as soon as Cancel took effect.
3. Check the neighbouring exits of the same action.

## Implementation Notes

The loss was real, on both cards (`TRACE_CALL` and `TRACE_PROVENANCE`). On the unfixed code 13 of the first 15 cases fail. Three exits lost the text:

- the tab changed right after the press;
- a follow-up was in the composer (TASK-33621.73, criterion #1);
- the card was closed during the repaint that follows Cancel.

**Cause.** A trace pause comes after the save, so no unsent turn is kept. The only code that gave the text back was the composer refill. It runs after the card's repaint, and only for the chat in front with an empty composer.

**Change.** `return_cancelled_trace_text` (`console_unsent_turn.py`) runs as soon as Cancel took effect, before the repaint. The text becomes its own chat's draft, or an unsent turn if another text is there. It reconciles the composer before and after: before, so a tab change still under way cannot save the emptied composer over the text; after, so a key pressed during the repaint does not start from an empty box.

`session.py` calls it, and its later composer refill no longer acts on trace cards; it could have added a second copy. A condition there that repeated itself was shortened, so the file is one line smaller and its size budget is unchanged.

**Tests.** `Tests/UI/test_console_trace_cancel_tab_switch.py` (17 cases) drives the real screen, runtime, controller, store and database. Each of the two reconciling calls was removed in a copy, and a test failed there.

**Phone and Buddy sends.** They did not come from the composer, but their text is given back the same way, because Cancel deletes the only copy the app has. The shown chat already worked like that.

**Known limits.** Both are older. A message with an `@file` comes back with the file's text in it. Images sent with the message are still not given back by this Cancel. The shown chat has the same limits.
