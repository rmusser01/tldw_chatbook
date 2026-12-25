---
id: TASK-48019
title: Research Radar - Report analysis backlog and drain time using net throughput
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/UI/Watchlists_Modules/radar_details.py
dependencies:
- TASK-47572
assignee:
- '@codex'
updated_date: 2026-12-20 22:39
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three new jobs and one completion in an hour yielded two pending and a 120-minute drain estimate. The estimate divides by completions without subtracting arrivals. Discovery admits at most 50 jobs per batch.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48019) · Reproduced

- `tldw_chatbook/Subscriptions/radar_analysis.py` · lines 151–160,338–371
- `tldw_chatbook/UI/Watchlists_Modules/radar_details.py` · lines 196–216
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show arrivals and completions over the same labeled window. Drain is unknown when net throughput is nonpositive, history insufficient or the queue blocked.
- [x] #2 With positive net throughput the estimate uses remaining authorized work divided by net throughput. Outstanding discoveries beyond the admission batch are counted or explicitly disclosed.
- [x] #3 Controlled-clock fixtures cover growth, steady state, idle drain, a blocked budget and restart without counting retries as new papers.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Extends [ADR-433](../decisions/433-research-radar-source-ownership.md) for private revision history and the conditions for using current claims.

Measure arrivals and completions in the same hour, account for undiscovered jobs and withhold unsupported estimates. Exercise clock and budget boundaries.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
AnalysisQueue.summary counts authorized work beyond the 50-job batch and shows arrivals and completions for the last hour. It withholds the estimate without enough history, positive net throughput or an unblocked queue. Tests cover growing, steady, draining and budget-limited queues, restart, retry identity and bounded job lookup queries.

[ADR-419](../decisions/419-radar-evidence-revisions.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See Tests/Subscriptions/test_radar_revisions.py and the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48016-through-task-48020) for the targeted tests, serial rerun and existing static findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
