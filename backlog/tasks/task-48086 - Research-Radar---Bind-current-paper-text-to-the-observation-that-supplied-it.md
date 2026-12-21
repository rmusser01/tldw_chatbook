---
id: TASK-48086
title: Research Radar - Bind current paper text to the observation that supplied it
status: Done
created_date: 2026-12-20 23:29
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_history.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When two providers initially agree, a later change from the corroborating provider can replace reader text while the source still identifies the original provider and version. A title-only first match also hides a richer abstract.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48086)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Equal previous text never grants another provider ownership. Every current title and abstract used by Read, analysis and Reports resolves to the correct supplying record, link and version.
- [x] #2 A title-only first record and an eligible corroborating abstract give the reader access to that abstract with accurate attribution. Prior evidence, reader decisions and reapproval for changed analysis input are preserved.
- [x] #3 Regression checks exercise both provider orders, identical starting text, changes by either provider and reopen after a late DOI merge.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Use provider receipts and reader metadata to bind the supplying record. Cover equal text, title-only upgrades, both provider orders, late DOI merges, and current inputs in cards and Reports.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_history.py binds the supplying record in existing reader metadata, while radar_collection.py preserves exact record links after a late DOI merge. radar_briefing.py, briefing_service.py and radar_review.py carry that identity into Read, comparison and passage resolution. Tests cover both provider orders, title-only enrichment, equal starting text, approval after input changes, restart and queued merged evidence.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-first-five-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
