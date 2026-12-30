---
id: TASK-67411
title: A send held for compaction loses its image and text when it is refused
status: In Progress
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
- [ ] #1 A held message sent with "Send without compacting" and then refused is offered as an unsent turn with its text and attachments, with and without a follow-up in the composer
- [ ] #2 The same holds when its save fails first and the Retry of that save is refused
- [ ] #3 Cancel gives the text and attachments back to the composer, or offers them as an unsent turn when a follow-up is there
- [ ] #4 The unsent turn is not offered while the message's card still covers it, nor after the message was sent, also when the card is closed while the reply runs
<!-- AC:END -->

## Implementation Plan

1. Reproduce both routes and Cancel through the real Console screen.
2. Keep the held send's unsent turn the way a capture card's is kept: recorded, but held off the shelf until its card settles it.
3. Let both cards share one Cancel, which reports where the text went.
