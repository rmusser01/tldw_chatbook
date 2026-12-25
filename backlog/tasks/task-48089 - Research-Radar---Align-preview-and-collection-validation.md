---
id: TASK-48089
title: Research Radar - Align preview and collection validation
status: Done
created_date: 2026-12-20 23:28
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Watchlists preview accepted an OpenAlex page as complete even though the same row failed publication validation during collection. A researcher can approve a search that immediately stalls.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48089)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identical first-page input yields consistent record validity and actionable provider status in preview and collection, including broken DOI, journal DOI and unsafe or missing paper link cases.
- [x] #2 An invalid page contributes no approved match example or coverage progress. Valid sibling providers still report their own results.
- [x] #3 Tests cover real adapter normalization through the preview and saved-watch paths, including a valid DOI-less record. Preview remains free of persistence, scheduling and model calls.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Drive dated provider responses through preview and collection. Reuse publication validation before exposing examples or advancing coverage and test sibling isolation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Dated preview and collection now validate the same publication, journal DOI and reader link before accepting a page. radar_dialog.py and radar_collection.py show recovery guidance. Verified provider isolation with stubbed HTTP, real adapters and keyboard preview. Recorded the first-check fixture trap in lessons-testing-evidence.md.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
