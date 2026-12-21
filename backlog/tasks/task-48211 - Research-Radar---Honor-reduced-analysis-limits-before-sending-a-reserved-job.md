---
id: TASK-48211
title: Research Radar - Honor reduced analysis limits before sending a reserved job
status: Done
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Changing the authorized limits on the same model after reservation allowed a 969-token estimate to dispatch against a new one-token limit.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48211)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A token or estimated cost ceiling reduced below the active reservation stops the unsent request even when the provider and model stay unchanged.
- [x] #2 A blocked request retains no unsent charge or spent attempt. An unchanged affordable request still runs exactly once and sent work remains accounted for.
- [x] #3 Controlled worker tests lower each limit separately between reservation and dispatch and cover reauthorization, stale leases and a request already in flight.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Exercise separate token and cost reductions, reapproval, stale leases and in-flight updates. Recheck the current limits and daily usage at final dispatch in the local queue. Preserve the single-worker lease and paid history.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
AnalysisQueue now validates the UTC day, current route, owner, active lease, evidence and daily usage plus one estimate in the transaction that charges the request. The new integration tests cover both limits, exact totals, approval changes, midnight and paid calls in flight. Updated the guide and Watchlists architecture.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48211-through-48213).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
