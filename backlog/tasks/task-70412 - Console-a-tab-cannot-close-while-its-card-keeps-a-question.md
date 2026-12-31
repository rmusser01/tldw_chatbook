---
id: TASK-70412
title: Console a tab cannot close while its card keeps a question
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-30 19:00'
labels:
- bug
- console
priority: high
dependencies:
- TASK-68931
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A question that was not sent is taken back when its send ends. When it cannot be removed, for example because the database is locked, two problems remain. A tab whose send waits on a card cannot be closed, and after one failed attempt it refuses to close until the app restarts, even when the database works again. A first send that is already being saved gets a card, but the user sees the database error instead of why the send stopped.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A tab whose send waits on a card, or is being saved, closes although its question cannot be removed
- [ ] #2 A first send that stops while it is being saved shows why it stopped, not a database error, and keeps its card
- [ ] #3 A question on a card counts as not sent, and a Retry sends a request that contains it
- [ ] #4 Cancel on a card keeps the card when the question cannot be removed
<!-- AC:END -->

## Implementation Plan

1. Reproduce both with a failing removal, for every exit of a send that is being saved.
2. Let a closing tab cancel a paused send without needing its card.
3. Let a first send that stays on its card report its own reason.
