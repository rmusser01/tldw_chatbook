---
id: TASK-33274
title: 'PERF-15: Agent runtime - persistent worker, pooled client, fewer hydrations'
status: In Progress
created_date: 2026-09-28 18:03
dependencies:
- TASK-33268
labels:
- performance
- agents
- perf-audit-2026-09
priority: high
references:
- qa/perf-structural-audit-2026-09-27/report.md
- qa/perf-structural-audit-2026-09-27/appendix-issues-by-pr.md
assignee:
- '@codex'
updated_date: 2026-12-02 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Each Console agent send builds a new _ModelCallLifeline thread, a new event loop and a new httpx.AsyncClient (33.7 ms SSL plus a cold TLS handshake). Each tool call runs on a new bare thread and leaks the DB handles it opens. Trace writes open and close a fresh connection per operation. MCP tool calls run about 130 ms of admission, governance and audit I/O on the loop. Conversation open runs three full-hydration derivations of the same agent history. probe_initial_catalog is O(N^2). The StreamGate re-scans its buffer per chunk (843 ms per 100 KB reply). Source: the 2026-09-27 structural efficiency audit at dev 840ed2ca58 (qa/perf-structural-audit-2026-09-27/report.md, section 4, PERF-15; every issue with file:line is listed under PERF-15 in qa/perf-structural-audit-2026-09-27/appendix-issues-by-pr.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Agent model calls and tool calls run on a persistent worker with a reused event loop and HTTP client
- [ ] #2 Tool calls do not leak DB handles (leak test)
- [ ] #3 Agent trace writes reuse a connection
- [ ] #4 MCP tool calls do no admission/governance I/O on the event loop
- [ ] #5 Conversation open hydrates agent history once, and StreamGate work per chunk is O(chunk)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the Console wire-delta caller and reproduce ordinary and held-fence input work with deterministic counters.
2. Retain only the delimiter overlap, undecided tag and trailing whitespace while streaming. Preserve full response and authoritative final fence parsing.
3. Recheck the existing performance criteria against current source and tests. Keep unrelated worker, DB, MCP and hydration work open where evidence is incomplete.
ADR required: no
ADR path: N/A
Reason: local scan and accumulation fix under the existing fenced-call protocol. ADR-130's model-client lifetime contract remains with its owning component.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
CON-03 is complete. The live Console stream now records the raw response once and scans each new chunk plus at most eleven preceding characters. Trailing whitespace and candidate tag padding are processed incrementally. The final parser remains authoritative, including Unicode tag whitespace. Sixteen thousand four-character deltas reduced joined/searched character ranges from 512,032,000 to 239,979. 5,000 seeded chunking and Unicode sequences preserved visible-prefix and full results. 46 focused tests passed, including the actual loopback Console request, historical projections and ownership controls.

Other PERF-15 criteria remain open. #1 ConsoleAgentBridge constructs a per-send _ModelCallLifeline and _invoke_with_timeout uses a per-call daemon; completed TASK-34800/34801 govern owner teardown (ADR-130), not cross-send reuse. #2 there is no leak proof covering arbitrary ordinary tool invocations on that worker. #3 TASK-3012 proves AgentRunsDB reuses its current thread connection; TASK-31742 and test_trace_factory_releases_only_operation_owned_thread_connection verify fresh worker-owned trace handles are retired at each operation. #4 the external MCP coroutine calls LocalMCPControlService._require_allowed synchronously on its service loop; an off-thread audit append does not cover admission. #5 the StreamGate half is proven; resume_marker_messages and historical_snapshot still issue separate primary list_runs reads, as verified by test_bridge_run_consumers_never_issue_a_broad_secret_bearing_query. Leave all five combined acceptance checkboxes open.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
