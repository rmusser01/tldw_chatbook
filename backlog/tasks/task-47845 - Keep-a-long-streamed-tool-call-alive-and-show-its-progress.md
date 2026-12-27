---
id: TASK-47845
title: Keep a long streamed tool call alive and show its progress
status: Done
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
- [x] #1 Streamed tool-call argument deltas count as stream activity for the stall watchdog on every gateway path that accumulates them, so a tool call that keeps streaming is never ended as a stall
- [x] #2 While a tool call's arguments stream, the Console shows that the model is writing that tool call with a growing size, instead of a frozen status
- [x] #3 A stream that truly goes silent mid-tool-call still trips the stall watchdog
- [x] #4 The final merged tool call is still the last item yielded and no text precedes it (existing gateway tests stay green); regression test streams argument fragments past the stall window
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
**Cause (verified at base df15d46b33).** `chat_call_impl` wraps `stream_chat` in `watch_content_stalls` (`console_streaming_request.py:644`), and every yielded item resets the clock. Neither gateway path yielded anything while tool-call arguments streamed. The generic route (`_stream_generic_chat`) is the one llama.cpp takes when tools are offered and there is no protected owner (`console_provider_gateway.py:6385`). There the tool-call tee fed each SSE line to `_ToolCallAccumulator.feed_payload` (:2935). `normalize_provider_response` turned tool-call-only deltas into `_EMPTY_RESPONSE` and `continue`d (:7735-7736), so the worker's `next(normalized_response)` (:7334) blocked until the stream ended and the calls were queued (:7420). The direct route (`stream_llamacpp_chat`) called `feed_payload` at :5183-5185, `_content_from_sse_line` (:5221) read only `delta.content`, and `ProviderToolCalls` came after the stream (:5280). The watchdog docstring says tool-call deltas reset the clock, but no test checked that.

**Fix.**
- `ProviderToolCallProgress(name, argument_bytes)` is a new stream item. `_ToolCallAccumulator.poll_progress()` reports growth (a new call or longer arguments) at once, then at most once per `_TOOL_CALL_PROGRESS_INTERVAL_SECONDS` (1 s, the live counter's own publish rate, well inside any stall window).
- Generic route: the tee takes an `on_progress` callback, and the worker enqueues a `tool_progress` queue item that the consumer yields. It does not count as `delivered`, so the stream-fallback rule is unchanged. Direct route: the progress item is yielded right after `feed_payload`.
- `stream_chat` passes progress items straight through, with no trace accumulator, native-output projection, setup probe or emission observer. Only requests carrying tools build an accumulator, so other callers never see one; voice skips non-str items.
- `console_streaming_request` handles the item before the text gate (`:741`). It already reset the watchdog by arriving. It emits a `tool_call` `AgentLiveUsageEvent`, and never reaches the transcript or the thinking capture.
- The bridge folds the event into the published `AgentLiveTurnUsage` (new `tool_name` and `tool_call_bytes` fields). The argument growth also counts toward the local output estimate.
- `console_turn_activity_text` and `console_send_activity_copy` (the reply row's activity line and the "Run:" chip) read `Writing <tool>… · <elapsed> · <size>` while a call streams. The run chip matters because a model that wrote a sentence before the call has a non-empty row, so the row header shows "Streaming…". The model-supplied name renders literally, whitespace-collapsed and capped at 48 characters.
- Size: `console_provider_gateway.py` was at its 8,451-line row. The accumulator, `_decode_stream_item`, the fragment-extras set and the new item moved verbatim to `Chat/console_tool_call_stream.py` (re-exported by the gateway; existing importers unchanged), and the row was lowered to 8,339. `chat_screen.py` was not touched.
- User Guide: one paragraph in `console/agent-runs-and-tools.md`. Lesson added to `lessons-testing-evidence.md`.

**Tests.** Red first on base: the generic-route and direct-route watchdog tests raised `StreamStallError` with the old gateway; the adapter tests hit `TypeError: string argument expected, got 'ProviderToolCallProgress'` with the old consumer; the UI tests read `Generating… · 5s · ~9 local output tok` / `Streaming reply…`. Added: `Tests/Chat/test_console_provider_gateway.py::{test_streamed_tool_call_arguments_keep_the_stall_watchdog_fed, test_a_tool_call_that_goes_silent_mid_stream_still_trips_the_watchdog, test_tool_call_accumulator_reports_progress_once_per_interval}`, `Tests/Chat/test_local_reasoning_prefill.py::test_direct_llama_stream_tool_call_arguments_keep_the_watchdog_fed`, `Tests/Chat/test_console_agent_bridge.py::{test_live_usage_tool_call_progress_publishes_the_tool_and_its_growth, test_streamed_tool_call_progress_keeps_the_turn_alive_past_the_stall_window, test_a_tool_call_that_stops_streaming_still_ends_as_a_stall}`, `Tests/UI/test_console_turn_activity_line.py::test_a_streaming_tool_call_names_the_tool_and_its_growing_size`, `Tests/UI/test_console_send_activity_copy.py::test_a_streaming_tool_call_replaces_the_frozen_streaming_copy`. The final-item pins (`test_stream_accumulates_sse_tool_call_fragments`, `test_tool_call_only_stream_yields_no_fallback_copy`) stay green.

The stream-level tests allow 0.3 s gaps with ~1–2 s of arguments. The generic-route test gives its first window 1.2 s, because request setup took over 0.6 s at load 80+ and flaked the first 0.1 s draft. That window is still short of the ~2 s a progress-less stream takes to yield anything: on base the test fails with `no first token for 1.2s`, and the direct-route test with `no content for 0.3s`. The silent-stream test checks `first_token is False`, so it proves a mid-call stall.

**Verification (branch fix/task-47845-toolstall, 2026-12-19/20; machine load 35–117 throughout).**
- Covering files (gateway, local-reasoning prefill, reasoning-prefill bridge, the two UI activity files): 676 passed. The new stream tests passed 4/4 runs at load 64–91.
- Every non-Architecture test file that imports a changed module was run, 469 files, `-n 4`. 253 files ran in full. 73 files that reference the changed names or the live-usage, stream or tool-call seams also ran in full. The other 143 were collected only: 4872 tests, no errors. Every red was re-run against base source (the four changed modules checked out from df15d46b33). None is new. They fail identically on base (environmental: `RecoveryRequired: raw_source_selection_changed` from the scratch profile, `save_setting_to_cli_config` returning False, 180 s timeouts), or they passed when re-run alone on head. `test_console_goal_scheduling` (3 ids, 3-s waits) fails on both sides, 3/3 on base. `test_console_voice_preflight::…currency_at_delivery` (1-s wait) and `test_console_ordinary_tree::test_late_subagent_stop…` (subprocess timeout, 2/3 on both head and base) are load flakes.
- `Tests/Architecture` size ratchets, serial, before and after: 1 failed / 241 passed both times. The same pre-existing red, `test_screen_size_ratchet[chat_screen.py]` (24710 > 24690); that file is untouched. Architecture importers: 324 passed, 1 skipped.
- `ruff check tldw_chatbook --select F`: clean. `Tests/lint/ruff_gate.py`: RATCHET OK (1013 ≤ 1099). `check_markup_interpolation.py`: OK (the tool name renders through `Content.assemble` and the escaped status segment). `./scripts/preflight.sh`: all derived-artifact checks passed.

**Note for parallel gateway work (TASK-47843/47844):** the `console_provider_gateway.py` size row is now 8,339 (exact). Anything they add counts against that row.
**P0 integration review fixes (2026-12-20, `fix/console-local-reasoning-p0`):**

- `arguments += fragment` re-copied the whole string on every delta: 17.4 s
  of CPU for a 4 MB call in 10-byte deltas, measured by the new test before
  the fix. Fragments now collect in a list per call and are joined in
  `calls()`; the progress poll keeps a running byte count.
- A server ignoring Max tokens could stream one tool call forever, since its
  growth feeds the stall watchdog. One call's arguments are capped at
  `MAX_TOOL_CALL_ARGUMENT_BYTES` (8 MB); past it the stream ends with
  "Tool call stopped: it was too large. ..." naming the cap and the likely
  cause. Tests: linear time at 4 MB and the cap with its copy
  (`test_console_provider_gateway.py`).
**Review round 2 (2026-12-21):** the cap raised a bare `ChatProviderError`
(502), so `model_retry` re-generated the reply three times and the generic
route showed "provider unavailable. Status: 502." `ChatToolCallTooLargeError`
is a 413 in `model_retry`'s terminal types, its message is the finished
sentence on every route (`safe_provider_error_copy` keeps it), and one
stream's calls share `MAX_TOOL_CALL_STREAM_BYTES` (16 MB). Tests: the generic
route (413, not transient, exact copy, one call), the agent run (one
generation, exact copy) and the stream total.
**PR #4319 review fixes (2026-12-26):** `ProviderToolCallProgress.argument_bytes`
was the stream's total beside the last call's name; it is now that call's own
size, and `stream_bytes` (every call) reaches the bridge as
`AgentLiveUsageEvent.tool_stream_bytes`, so the live output estimate still
counts every argument byte. `ThinkingCapture.observe` treats a progress item
as activity (the direct-reply consumer raised `TypeError` on it). The
too-large copy says "far larger than any real tool call" (no tool enforces
8 MB). User Guide: only the reply line shows the elapsed time; the "Run:"
chip has no clock, so it reads `Writing fs_write… · 4.8 MB`. Tests: per-call
size and stream total (gateway accumulator, bridge fold, adapter events), the
capture ignoring progress, and the reworded copy pins.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
