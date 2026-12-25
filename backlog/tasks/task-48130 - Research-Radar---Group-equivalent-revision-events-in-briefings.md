---
id: TASK-48130
title: Research Radar - Group equivalent revision events in briefings
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
- tldw_chatbook/Subscriptions/radar_history.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two watches in one list produce a single discovery prompt block for a shared work but two identical revision blocks for the same abstract change. Both change selections lack the observation row used by discovery grouping.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48130)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One briefing represents the same resolved work and substantive change once, retaining all selected item IDs, source links, provider receipts and curated priority.
- [x] #2 Different changes, versions and editorial notices stay distinct. Source histories and list watermarks remain independent, including on generation failure.
- [x] #3 Exercise a shared DOI across two watches with different titles, reversed arrival, a queued item, replay, a second list and a distinct later revision.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce duplicate revision prompts across sources. Resolve change receipts against live aliases and group matching work, version and abstract in the existing briefing selection.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Grouped equivalent revision excerpts in radar_briefing.py and briefing_service.py using the live work, version and normalized abstract. Kept selection order, item links, provider receipts, separate source histories and list watermarks. radar_history.py keeps distinct versions separate. Tests cover queued priority, failed generation, replay, separate lists, differing text and notices.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
