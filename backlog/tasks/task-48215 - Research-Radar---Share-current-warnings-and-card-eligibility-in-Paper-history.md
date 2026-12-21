---
id: TASK-48215
title: Research Radar - Share current warnings and card eligibility in Paper history
status: To Do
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening one card-backed paper in History evaluated its notices twice. A change between the two evaluations can make the warning disagree with the displayed card.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48215)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 One History opening resolves warnings and current eligibility together in one consistent snapshot with one editorial lookup for the selected item.
- [ ] #2 Reopening after a correction or retraction shows the new warning and withholds current findings while retaining clearly identified historical evidence.
- [ ] #3 Trace a ready card, a paper without a card and a notice arriving during the read. Verify new reads do not reuse prior owner or item state.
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
