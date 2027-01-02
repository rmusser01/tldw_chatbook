---
id: TASK-48212
title: Research Radar - Release unsent attempts when final admission or consent changes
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
- tldw_chatbook/Subscriptions/radar_execution.py
assignee:
- '@codex'
updated_date: 2026-12-21 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A denied final activation check retained both the charge and a retry attempt with zero model calls. Disabling analysis before dispatch released the charge but kept a spent attempt.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48212)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Definite pre-call denial and disabling before send leave no spent attempt, token estimate or cost for that job. The queue respects the resulting consent state.
- [x] #2 A late worker cannot release another lease’s reservation. Sent or ambiguous requests remain accounted for exactly once.
- [x] #3 Recording-model tests exercise final denial for synchronous and asynchronous calls, disable and re-enable, replacement leases and exceptions after invocation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Test synchronous and asynchronous restore refusal, disable and re-enable, replacement leases and provider errors. Use existing recovery admission before recording a paid attempt, with lease-checked cleanup of unsent work and conservative accounting after invocation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_analysis reserves the queue slot without spending an attempt. radar_execution admits synchronous and asynchronous calls before billing. Only the matching unpaid lease can be released. The new integration tests cover restore denial, revocation, replacement workers, cancellation and provider exceptions. Updated the guide and Watchlists architecture.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48211-through-48213).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
