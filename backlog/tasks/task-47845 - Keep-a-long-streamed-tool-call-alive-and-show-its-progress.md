---
id: TASK-47845
title: Keep a long streamed tool call alive and show its progress
status: In Progress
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

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Regression tests first (Tests/Chat): a streamed tool call whose argument fragments arrive every 0.05 s for ~1 s through a 0.1 s stall watchdog, on the generic `_stream_generic_chat` path and the direct `stream_llamacpp_chat` path; a stream that goes silent mid-call still raises `StreamStallError`; the bridge/activity copy shows the writing line.
2. Gateway: a frozen `ProviderToolCallProgress(name, argument_bytes)` stream item; `_ToolCallAccumulator` counts argument chars; a throttle (once per `_TOOL_CALL_PROGRESS_INTERVAL_SECONDS`) emits it whenever arguments grew. Path A: the tool-call tee calls back into the worker, which enqueues a `tool_progress` queue item (not counted as delivered); the consumer yields it. Path B: yield it right after `feed_payload`. `stream_chat` passes it straight through (no trace/native/probe observation). Only requests with tools get one.
3. Console: `console_streaming_request` lets it reset the watchdog by arriving, never feeds it to the text gate or thinking capture, and emits a `tool_call` live-usage event; the bridge folds it into the published turn usage (tool name + bytes, and counts the growth as streamed output).
4. UI: the turn-activity line and the run chip read "Writing <tool>… · <size>" while the model writes a tool call.
5. User Guide line; run covering tests, importers, size ratchets, ruff.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
