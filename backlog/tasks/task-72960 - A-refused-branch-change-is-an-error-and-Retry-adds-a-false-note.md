---
id: TASK-72960
title: A refused branch change is an error and Retry adds a false note
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-30 17:25'
labels:
- bug
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The database refuses to change a chat's branch while a saved turn's reply is still being written, in this window or in another one. Pressing `<` / `>`, restoring with `/rewind` or undoing a rewind then raises an error instead of telling the user why. Restoring to the first prompt says "Rewound for this session" although nothing moved.

Separately, Retry on a send's card adds the note "A run is already running in this tab." to the chat, and then sends the message anyway.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `<` / `>` during a running reply shows a short warning and keeps the branch, whichever window writes the reply
- [ ] #2 `/rewind` and Undo last rewind do the same, and keep the draft and the earlier undo position
- [ ] #3 A reply running in this window gets no recovery card from a refused `<` / `>`
- [ ] #4 Retry on a send's card adds no "already running" note
<!-- AC:END -->

## Implementation Plan

1. Reproduce each refusal on a mounted Console, with the reply held in this window and in a second store on the same file.
2. Route the three branch moves in the message controller through one helper that uses `branch_move_refused` and `pending_dispatch_refusal_copy`.
3. Write the double-send guard's note only for a send that the guard stops.
