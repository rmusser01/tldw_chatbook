---
id: TASK-33274
title: 'PERF-15: Agent runtime - persistent worker, pooled client, fewer hydrations'
status: Done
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
updated_date: 2026-12-04 02:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Each Console agent send builds a new _ModelCallLifeline thread, a new event loop and a new httpx.AsyncClient (33.7 ms SSL plus a cold TLS handshake). Each tool call runs on a new bare thread and leaks the DB handles it opens. Trace writes open and close a fresh connection per operation. MCP tool calls run about 130 ms of admission, governance and audit I/O on the loop. Conversation open runs three full-hydration derivations of the same agent history. probe_initial_catalog is O(N^2). The StreamGate re-scans its buffer per chunk (843 ms per 100 KB reply). Source: the 2026-09-27 structural efficiency audit at dev 840ed2ca58 (qa/perf-structural-audit-2026-09-27/report.md, section 4, PERF-15; every issue with file:line is listed under PERF-15 in qa/perf-structural-audit-2026-09-27/appendix-issues-by-pr.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Agent model calls and tool calls run on a persistent worker with a reused event loop and HTTP client
- [x] #2 Tool calls do not leak DB handles (leak test)
- [x] #3 Agent trace writes reuse a connection
- [x] #4 MCP tool calls do no admission/governance I/O on the event loop
- [x] #5 Conversation open hydrates agent history once, and StreamGate work per chunk is O(chunk)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the incremental fence parser and cold conversation loads. Verify both consumer orders with inline legacy steps and normalized rows.
2. Exercise two agent turns against a real TLS origin. Test physical worker return, stuck transport, separate loop/task and SQLite ownership, failure and shutdown.
3. Move MCP admission, governance and audit work off the event loop. Verify revocation and the original native ownership before peer dispatch.
4. Verify each acceptance criterion, publish its scoped pull request and link the combined result here.

ADR required: yes
ADR path: backlog/decisions/373-agent-runtime-worker-ownership.md and backlog/decisions/374-native-mcp-tool-admission.md
Reason: reusing physical workers and moving MCP admission across threads change runtime lifetimes. ADR-130, ADR-134 and recovery admission govern existing teardown and capacity ownership. The incremental parser and bounded history query preserve their existing interfaces.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- AC1. Two ordinary Console sends used one driver thread, event loop, HTTP client and TLS connection. The original dedicated-lifeline control used two. The bridge retains one idle model worker and one idle tool daemon. A busy transport, outstanding task, external I/O registration or timer takes the existing dedicated shutdown. Native preparation and surviving fleet children retain their own lifelines. [PR #3919](https://github.com/rmusser01/tldw_chatbook/pull/3919)
- AC2. Success, exception and eventual return after timeout retire the tool's own Notes and Media SQLite handles on their native thread. A blocked tool keeps its worker while another call proceeds. The caller's live handles remain usable. [PR #3919](https://github.com/rmusser01/tldw_chatbook/pull/3919)
- AC3. Trace reservation and first response use one native SQLite connection on the model task. The per-write control acquired different connections. A separate task on the same driver still enters admission, and adapter dispatch and settlement retain their own thread ownership. [PR #3919](https://github.com/rmusser01/tldw_chatbook/pull/3919)
- AC4. MCP admission, governance and audit I/O run off the event loop. Verified 291 integrated cases, eight worker controls and seven real accepted-lifetime cases. Controlled stdio, HTTP and revocation tests observed zero peer calls after an automatic-work pause, plugin kill switch, hook revocation or session replacement. [PR #3920](https://github.com/rmusser01/tldw_chatbook/pull/3920)
- AC5. Both conversation-open orders fully hydrate history once for the transcript. The fleet and overview share one bounded SQLite projection. Across 16,000 four-character deltas the parser's search/copy work fell from 512,032,000 to 239,979 characters. Seeded partition/Unicode/fence checks and the mounted native cancellation controls passed. [PR #3900](https://github.com/rmusser01/tldw_chatbook/pull/3900) and [PR #3918](https://github.com/rmusser01/tldw_chatbook/pull/3918)

ADR-373 documents worker and connection ownership. ADR-374 documents MCP admission ownership. Apply this complete record after the supporting parser, history and MCP changes.

The original description also mentions catalog-prefix measurement. ADR-104 and completed TASK-15261 govern provider-visible costing and the 10%-of-context early-stop rule. The default plain-chat surface starts with three tools and permits user-configured additions. For fully fitting 16, 32 and 64-tool probes, measurement received 136, 528 and 2,080 schema entries in total. A ceiling of five stopped a 64-tool probe on its sixth item. Six existing contract tests passed. The fully fitting path retains quadratic work. TASK-31212 tracks a separate small-context fallback concern. [ADR-104](../decisions/104-token-budgeted-agent-tool-disclosure.md) and [PR #2241](https://github.com/rmusser01/tldw_chatbook/pull/2241)

The #3919 smoke run exposed four size checks that were already failing on dev. First-parent comparisons attributed the three increases to #3918, #3871 and #3886. Those module limits now match the measured protected changes. Sharing the authenticated snapshot reader reduced the Personal Context module from 5,003 to 4,990 lines. All 215 size checks, 203 encrypted profile cases, 77 history, search and Notes cases, and 21 native worker checks passed on the repair.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
