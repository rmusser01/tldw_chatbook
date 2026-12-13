---
id: TASK-46521
title: Carry the compaction memory on the captured plain path for the shapes TASK-46519 leaves out
status: To Do
assignee: []
created_date: '2026-12-13 14:19'
labels:
  - console
  - trace
  - compaction
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-46519 made a captured plain-path send (character chats, a one-time `/prefill`, agent runtime off) carry its text compaction memory. It removes the replaced units from the request frozen at commit and joins the memory to the single leading rendered-system row. In every other shape it leaves the request unchanged, so the summary is paid for but never sent. The chat then reaches the TASK-45922 trimmed-history card, whose `/compact` advice cannot help it. Those shapes are:
- a memory with image rows (Visual transcript, or Hybrid with a vision model);
- a request that leads with several system rows, or with a saved-revision system row.

No diagnostic records that a memory was not carried, so the gap is invisible in the field.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With Capture on, a plain-path send after a visual or hybrid compaction carries the memory the uncaptured path sends and the trace records it as sent; or, if it cannot, the send says why instead of reaching the trimmed-history card after a paid summary
- [ ] #2 A request leading with several system rows or a saved system row carries its memory the same way, or the gap is recorded as an owner decision
- [ ] #3 A content-free diagnostic records each send whose memory was not carried, with the reason
- [ ] #4 Tests through the real controller, bridge, gateway and trace factory cover each shape and fail before the change
<!-- AC:END -->
