---
id: TASK-48170
title: Research Radar - Reuse editorial checks within one evidence snapshot
status: Done
created_date: 2026-12-21 17:15
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-2
priority: low
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/radar_review.py
- tldw_chatbook/Subscriptions/radar_history.py
assignee:
- '@codex'
updated_date: 2026-12-21 18:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
SQLite tracing for a single card-backed paper recorded the identical editorial query twice in briefing annotation and twice again in Library paper resolution. Each caller and its card verifier ask for the same notices.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48170)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One unchanged snapshot in briefing annotation or Library paper resolution evaluates notices once for the selected items and supplies consistent warnings and card eligibility.
- [x] #2 Fresh checks still occur across snapshot boundaries, especially before publication, after access changes and when reopening or exporting reports. No cross-owner or persistent notice cache is introduced.
- [x] #3 Query-count tests cover a single paper and a batch. A new notice between independent reads invalidates the affected card and remains visible in the second read.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Trace one and multiple selections in briefing annotation and Library review. Share the notice results with card verification inside each read only. Check fresh warnings at the next read, publication and export.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_analysis.cards_with_notices returns warnings alongside eligible cards for radar_briefing.annotate and radar_review.papers_for in the current read snapshot. Historical resolution and publication retain fresh checks. SQLite tracing in test_radar_closure_recovery.py confirmed one query per selection for one or three papers and immediate invalidation after a correction. No persistent cache was added.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#recovery-and-analysis-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
