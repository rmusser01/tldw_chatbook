---
id: TASK-44189
title: Bound queued replies when a Console stream consumer falls behind its provider
status: Done
created_date: 2026-12-02 17:02
priority: medium
references:
- tldw_chatbook/Chat/console_provider_gateway.py
- tldw_chatbook/Chat/console_streaming_request.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:43
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CON-07 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A synchronous adapter produces a response faster than the ordinary Console reader consumes its deltas. Fast buffered local/self-hosted responses can deliver bursts. Outstanding queue objects and cross-thread callback submissions grow with producer/consumer lag. A user stopping after the first visible chunk can already have paid to read and enqueue the entire reply. Exact production latency and memory cost were not measured.

Reached through Console agent _consume_body → watch_content_stalls → ConsoleProviderGateway.stream_chat → _stream_generic_chat. Affected code is ConsoleProviderGateway._stream_generic_chat (console_provider_gateway.py:6842,6927,6955,7428).

Evidence (measured). console-queue-probe.py used the real public gateway, one mock adapter invocation and its normal streaming SSE envelopes. With the caller paused immediately after its first delta, the producer drained all 4,000 content deltas, scheduling 4,001 put_nowait callbacks (including terminal) in one 23.3 ms observation. The queue is unbounded at line 6842. Producer admission waits only for VOICE_PROVISIONAL at lines 6845 and 6928. The native agent consumes this gateway at console_streaming_request.py:533. No profiling inside a real provider or full app was performed.

Smallest improvement. Cap producer run-ahead for ordinary generic Console streams before scheduling event-loop writes. Reuse the existing stop-aware condition (or a bounded burst of credits), waking blocked producers on Stop or close. Preserve ordering of content, thinking, structured events and completion. Small-to-medium gateway change with scheduling and throughput trade-offs.

Related work. Searched tasks (including Done), archive and drafts for _stream_generic_chat, backpressure, buffered chunks, unbounded queues and producer run-ahead. TASK-23175 explicitly limits its producer-admission work to provisional voice at its 2026-09-05 Plan Task 7 note. TASK-30015/33666 cover inactive provider reads and Stop/quit. TASK-33274 concerns text parsing after delivery. None owns the ordinary Console producer backlog.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With a synchronous fake provider sending 4,000 distinct deltas and the caller paused after one, outstanding submissions stay within a documented fixed bound independent of reply size.
- [x] #2 When the reader resumes, every delta and terminal event arrives once in order. Closing or cancelling during a full buffer terminates the worker without another consumer read or post-close delivery.
- [x] #3 Retain existing voice backpressure and cancellation coverage, and measure normal long-response throughput against the existing bridge with the same inputs.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use a bounded producer handoff for a synchronous Console adapter, with exact ordering and interruptible cleanup on stop, error and completion. Measure producer lead at multiple sizes.

ADR required: no
ADR path: N/A
Reason: Keep the existing workspace grep output and provider streaming contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The worker reserves a bounded delivery slot before reading and posting a chunk. The generic window is 16 and voice retains its one-item acknowledgement. The 4,000-item trace stopped at 16 produced and 16 queued while the reader paused, compared with 4,001 callbacks on dev. Early close, provider errors, complete ordering and voice delivery passed targeted tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
