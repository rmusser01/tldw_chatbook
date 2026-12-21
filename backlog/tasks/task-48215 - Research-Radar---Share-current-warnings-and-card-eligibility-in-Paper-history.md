---
id: TASK-48215
title: Research Radar - Share current warnings and card eligibility in Paper history
status: Done
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/UI/Watchlists_Modules/radar_details.py
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 20:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening one card-backed paper in History evaluated its notices twice. A change between the two evaluations can make the warning disagree with the displayed card.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48215)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One History opening resolves warnings and current eligibility together in one consistent snapshot with one editorial lookup for the selected item.
- [x] #2 Reopening after a correction or retraction shows the new warning and withholds current findings while retaining clearly identified historical evidence.
- [x] #3 Trace a ready card, a paper without a card and a notice arriving during the read. Verify new reads do not reuse prior owner or item state.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Trace History reads with and without a card and interleave a second SQLite writer. Read history, combined card eligibility and warnings, and earlier results in one existing snapshot. Verify fresh reads after notices and changes of item or database.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_details._read resolves history, card and warnings, earlier output and the discovery receipt in one artifact snapshot. Tests trace one notice query with and without cards. Concurrent correction and retraction are visible on reopening, without leaking earlier owner or item state. Verified keyboard History and updated the guide and Watchlists architecture.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48210-48214-and-48215).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
