---
id: TASK-48662
title: Keep a cut-off second call out of history when a tool turn's reply ends inside
  it
status: To Do
created_date: 2026-12-24 20:43
labels:
- agents
- console
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A reply can hold one whole tool call followed by a second call cut off at the output limit. The whole call runs, but the cut fragment stays in the history sent to the model, and the model is never told that the second call did not run, so it may go on as if that work happened. The round-14 review measured the same behaviour at 6025666675 and 2e9284bce9.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The whole call in such a reply still runs
- [ ] #2 No dangling fragment of the cut call reaches the history sent to the model
- [ ] #3 Provider continuations stay valid after such a turn for kimi k3, k2.6 and DeepSeek
- [ ] #4 The model learns that the cut call did not run
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found in A1 review round 14 / live UAT, 2026-12-24
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
