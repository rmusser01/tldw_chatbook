---
id: TASK-48212
title: Research Radar - Release unsent attempts when final admission or consent changes
status: To Do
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A denied final activation check retained both the charge and a retry attempt with zero model calls. Disabling analysis before dispatch released the charge but kept a spent attempt.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48212)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Definite pre-call denial and disabling before send leave no spent attempt, token estimate or cost for that job. The queue respects the resulting consent state.
- [ ] #2 A late worker cannot release another lease’s reservation. Sent or ambiguous requests remain accounted for exactly once.
- [ ] #3 Recording-model tests exercise final denial for synchronous and asynchronous calls, disable and re-enable, replacement leases and exceptions after invocation.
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
