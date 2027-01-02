---
id: TASK-47845
title: Keep a long streamed tool call alive and show its progress
status: To Do
created_date: 2026-12-19 20:38
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Console agent run on llama.cpp was killed with 'no reply for 90 s — the provider stopped sending' while the server was still streaming a large fs_write call (a logging proxy recorded 5 MB of tool-call argument deltas over 642 s until the client disconnected). Tool-call argument fragments are accumulated in the gateway and never handed to the content-stall watchdog, so any long file write looks idle; nothing in the UI shows progress while the arguments stream.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Streamed tool-call argument deltas count as stream activity for the stall watchdog on every gateway path that accumulates them, so a tool call that keeps streaming is never ended as a stall
- [ ] #2 While a tool call's arguments stream, the Console shows that the model is writing that tool call with a growing size, instead of a frozen status
- [ ] #3 A stream that truly goes silent mid-tool-call still trips the stall watchdog
- [ ] #4 The final merged tool call is still the last item yielded and no text precedes it (existing gateway tests stay green); regression test streams argument fragments past the stall window
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
