---
id: TASK-48088
title: Research Radar - Reconcile DOI resolver forms with server discovery
status: Done
created_date: 2026-12-20 23:31
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/DB/research_radar.py
- tldw_chatbook/Research_Interop/academic_providers.py
- tldw_chatbook/Subscriptions/radar_collection.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Encoded DOI resolver paths can fail local validation while tracking parameters become part of identity. The same examples resolve to a single identifier in server discovery.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48088)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Supported bare, prefixed, percent-encoded and resolver URL forms of the same DOI agree across local provider parsing and publication identity. Resolver query and fragment data cannot split a work.
- [x] #2 Tests distinguish legitimate suffix punctuation and encoded data from surrounding citation punctuation. Malformed input and ambiguous or conflicting legacy aliases cannot silently merge distinct works.
- [x] #3 Cross-provider and restart cases preserve provenance and reader state, avoid duplicate alerts and document any intentional differences from server discovery normalization.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Compare resolver and encoded examples against discovery. Share strict publication normalization, guard ambiguous aliases and verify cross-provider state after reopen.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shared Publication normalization between Research_Interop/radar.py, academic_providers.py and the DB re-export. Resolver parameters stay outside identity, escaped suffix data stays distinct and contradictory stored aliases go through existing conflict review. Verified provider receipts and reader state after reopening. Contract v1 records conservative punctuation handling.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
