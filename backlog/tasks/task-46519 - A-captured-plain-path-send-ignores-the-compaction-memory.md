---
id: TASK-46519
title: A captured plain-path send ignores the compaction memory
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 12:36'
updated_date: '2026-12-13 14:40'
labels:
  - console
  - trace
  - compaction
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45922 on dev 4473443786. With trace capture on (the default), a plain-path Console send does not use the compaction memory: `_run_direct_provider_reply` sends the request that was frozen at commit time. In the TASK-45922 reproduction, after Compact now:
- capture on sent 7 → 9 rows, with no memory row;
- capture off sent 7 → 4;
- the agent path sent 8 → 4.

So compacting does not shorten a captured plain-path chat. That is why TASK-45922's trace card cannot offer `/compact` as a way out of the trimmed-history refusal: a long captured character chat, a `/prefill` send, or a chat with the agent runtime off keeps outgrowing the model's context window even after the user compacts it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a compaction, a captured plain-path send carries the compaction memory instead of the rows it replaced, as the uncaptured and agent paths do
- [x] #2 The trace records that request without refusing it (or the refusal names a reason other than an unrecorded history change)
- [x] #3 A test drives the real controller, bridge and gateway with capture on and fails before the change
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through the real controller, bridge and gateway with capture on: a long character chat on the 32,000-token fallback window, under Ask answered "Compact and send" and under Automatic. It is red on 83cb4ad7c1: message 13 stops at the trimmed-history card after the summary was paid for.
2. Find why the agent path records a compacted request and the plain path does not. The plain path dispatches the request frozen at commit (`continuation.provider_messages`) before the memory preflight runs.
3. Project the memory onto the frozen request without re-running the commit-time builder, which would apply the character emote prompt twice. Drop the units the memory replaced and give the provider the memory the way the trace already records it: the existing rewritten tail anchored at the memory's boundary (ADR-337, 2026-10-27). Fall back to the unchanged request for any other shape. ADR-337 is not changed.
4. Keep the controller at its 29,247-line budget by cutting an equal number of lines in the same file.
5. Add a hosted (single-preamble) case and a negative control.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Fixed in fcf0952672 and 13068f99cc (branch arch/bl-trace-trim), with TASK-46520 and the TASK-45922 review.**

**Cause.** `_run_direct_provider_reply` dispatched `trace_request`, the Capture-On request frozen when the turn committed. The memory preflight (Ask's Compact and send, Automatic, Compact now) runs later, inside the stream, and its memory-projected rows were used only with capture off. So a captured plain-path chat paid for each summary and then sent the full history. Once that history outgrew the window, the safety window trimmed it, and the send stopped at the TASK-45922 card whatever the user answered.

**Fix.** `console_trace_row_sources.with_conversation_memory(trace_request, sent)` runs in `_run_direct_provider_reply`, after the prefill row is added.
- When the rows the preflight produced carry memory, it removes the units the memory replaced from the frozen request: the oldest ones (Compact now, Automatic, Ask's Compact and send) or one contiguous range (Summarize from here). Units and their provenance are sliced together. `without_oldest_units` is not used, because it stamps `WINDOWING` provenance, which would describe a compaction as a safety-window drop. The run is found by exact match: the rows kept after the leading system block must equal the frozen request's units with that one run removed, followed by its current user row.
- It joins the memory to the leading rendered-system row with a blank line, exactly as `_serialize_messages` joins system parts for a single-preamble provider. Hosted providers therefore get an identical wire. llama.cpp (`distinct_roles`) gets one system row, as the agent path already sends it.
- Why not a separate `CONVERSATION_MEMORY` row: probed first, it is a surface entry on a `distinct_roles` wire, and the planner refused it (`count_or_span`, prefix 1, 19 recorded / 2 incoming entries changed). The agent path's compacted request was measured at that point (one rendered-system row, no memory section).
- The trace then records the kept history as the rewritten tail anchored at the active memory's boundary, which ADR-337's 2026-10-27 amendment already admits. No ADR or planner rule changed.
- It returns the request unchanged with capture off, with no text memory (a visual memory's image rows), with more than one leading system row or one that is not a rendered-system artifact, or when no exact unit match exists. In those cases behaviour is as before.
- Controller: +3 lines here, paid for by -1 (one constant for the generic run line at the ephemeral pause site) and -3 (the trace-pause site's import as a module alias). It stays at 29,247.

**Measured (`Tests/Chat/test_console_trace_plain_path_memory.py`).** Real controller, bridge, gateway, request preparation and trace factory; only provider HTTP or the hosted handler is faked. A character chat with capture on sends 24 messages of about 2,400 tokens each, twice what outgrows the window uncompacted. Cases:
- llama.cpp on the 32,000-token fallback window, Ask answered "Compact and send";
- llama.cpp, Automatic;
- hosted OpenAI (single preamble), Automatic, under a 9,000-token custom budget.

In every case, after each message: the send completes, the latest trace call rebuilds exactly the rows the provider got, and there is one trace call per chat request. At the end: at least one summary call, the memory in the last request, no "Earlier messages were trimmed" note, and no reservation refusal.
- Range memory, a separate test: six messages with compaction Off, then Summarize from here on the third user message, then six more. Each later message is sent with the memory, still carries turns 0 and 1 (the units before the range), and is recorded as sent.
- Red before: on 83cb4ad7c1 both llama.cpp cases stop at message 13 with the trim card. Control C1 removes only the `with_conversation_memory` call: the three compaction cases fail, as do the two TASK-45922 journeys that compact. Control C10 matches only a prefix memory: only the range case fails.

**Not covered.** A visual memory (image rows) or a request that leads with a saved-revision system row or several system rows keeps the old behaviour (the request is unchanged), so such a chat can still reach the trim card. No case was measured.
<!-- SECTION:NOTES:END -->
