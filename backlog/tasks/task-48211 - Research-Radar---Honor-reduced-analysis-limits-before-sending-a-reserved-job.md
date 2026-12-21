---
id: TASK-48211
title: Research Radar - Honor reduced analysis limits before sending a reserved job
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Changing the authorized limits on the same model after reservation allowed a 969-token estimate to dispatch against a new one-token limit.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48211)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A token or estimated cost ceiling reduced below the active reservation stops the unsent request even when the provider and model stay unchanged.
- [ ] #2 A blocked request retains no unsent charge or spent attempt. An unchanged affordable request still runs exactly once and sent work remains accounted for.
- [ ] #3 Controlled worker tests lower each limit separately between reservation and dispatch and cover reauthorization, stale leases and a request already in flight.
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
