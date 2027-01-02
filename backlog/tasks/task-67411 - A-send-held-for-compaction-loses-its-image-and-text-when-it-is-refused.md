---
id: TASK-67411
title: A send held for compaction loses its image and text when it is refused
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 20:30'
labels:
- bug
- console
priority: high
dependencies:
- TASK-58147
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A message that would take a chat past its compaction threshold is held on a card before it is sent. While it is held, nothing else keeps a copy of it. If the user then chooses to send it and the send is refused, the question is deleted together with its attachments, and its text is lost too when something else was typed in the composer meanwhile.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A held message sent with "Send without compacting" and then refused is offered as an unsent turn with its text and attachments, with and without a follow-up in the composer
- [x] #2 The same holds when its save fails first and the Retry of that save is refused
- [x] #3 Cancel gives the text and attachments back to the composer, or offers them as an unsent turn when a follow-up is there
- [x] #4 The unsent turn is not offered while the message's card still covers it, nor after the message was sent, also when the card is closed while the reply runs
<!-- AC:END -->

## Implementation Plan

1. Reproduce both routes and Cancel through the real Console screen.
2. Keep the held send's unsent turn the way a capture card's is kept: recorded, but held off the shelf until its card settles it.
3. Let both cards share one Cancel, which reports where the text went.

## Implementation Notes

Both routes were real. On the unfixed code the new screen test finds neither the text nor the image on the shelf after the refusal. Without a follow-up the text was back in the composer without its image; with one, the text was gone too. Cancel lost the image as well (TASK-37810, closed with this).

**Cause.** A compaction hold recorded no unsent turn, because its card was thought to cover it. Once a button is pressed, a refused send can be dropped (for example by the emergency stop, a crashing hook or a cancel); only some refusals put it back on its card (TASK-59129).

**Change.** The held turn is kept the way a capture card's turn is (TASK-33621.18): recorded, but held off the shelf until the card settles it.

- `console_received_dispatch.py`: records the held turn and still returns the hold's result instead of raising a refusal.
- `console_turn_preparation.py`: `CONTEXT_COMPACTION` is a card-owned pause, so the existing card code settles the turn: dropped once sent, given back by Cancel, offered on the shelf otherwise.
- `console_chat_controller.py`: the two cards share one Cancel. The status line says "back in the composer" only when Cancel put it there; the same text typed again is a newer draft.
- `console_unsent_turn.py`: a send whose save is recorded counts as sent, even when an error just after the save makes the card report a refusal. So does one whose question Continue answered and a save stored. Otherwise the shelf would offer a message that is already in the chat. However such a send ends, its text leaves the composer, where the next Enter would send it again; Cancel and Stop say that the message is in the chat. A Retry that was refused back onto the compaction card gives the composer its text back.
- `Tests/Chat/test_console_unsent_turn.py`: one row said a compaction hold records no unsent turn; it now says the card holds it.
- `console_chat_store.py`: ending a send never puts back the text of a question the chat already saved.
- `session.py`: the card's action finds its send by id, so changing the tab right after the press loses nothing.

**Behaviour to know.** If the composer was emptied or changed before Cancel, the message is now offered on the shelf instead of being typed back in, also when the same text was typed again. Capture cards already do this.

**Tests.** `Tests/UI/test_console_compaction_hold_refused_resume.py` (26 cases) drives the real screen, runtime, controller, store and database. Each guard was also removed in a copy, and its test failed there.

**Known limit.** In a temporary chat nothing is saved, so an internal error just after the question was accepted can still offer it again. Capture cards do the same. It is offered twice, not lost.
