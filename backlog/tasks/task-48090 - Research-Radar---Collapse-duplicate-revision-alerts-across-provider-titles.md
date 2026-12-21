---
id: TASK-48090
title: Research Radar - Collapse duplicate revision alerts across provider titles
status: Done
created_date: 2026-12-20 23:28
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_history.py
- tldw_chatbook/Subscriptions/radar_collection.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When arXiv and OpenAlex reported the same changed abstract with different title formatting, one work acquired two reader events. Each provider receipt still has independent value.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48090)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One source and work receiving the same substantive revision from two providers gets one revision event despite title differences, reversed arrival order or separate runs.
- [x] #2 Both retrieval receipts remain inspectable. A metadata-only change stays quiet and a distinct abstract change remains visible.
- [x] #3 Regression tests cover restart, overlapping pages, two lists sharing the source and independent source histories, including selection and replay of the revision.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce cross-provider duplicate alerts. Compare source and work revision receipts independently of title and verify history, shared lists and replay.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Subscriptions/radar_history.py resolves current work aliases and compares normalized abstracts within a source. Analysis fingerprints retain titles. Both providers keep their receipts and share the revision event. Verified reversed arrival, replay, independent watches, shared lists and briefing selection with SQLite.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
