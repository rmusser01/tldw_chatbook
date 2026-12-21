---
id: TASK-48169
title: Research Radar - Preserve limiting clauses in Library comparison excerpts
status: Done
created_date: 2026-12-21 17:14
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/radar_review.py
- tldw_chatbook/Subscriptions/radar_cards.py
assignee:
- '@codex'
updated_date: 2026-12-21 17:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Library comparison clipped a sentence immediately after “memory improved” and omitted “only in controls, not in treated participants.” Neither the overlap nor the possible novelty display indicates this cut. The earlier pair-classifier fixes protect a separate path.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48169)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Overlap and possible novelty preserve the context of a displayed finding or clearly withhold an incomplete statement and offer a way to inspect its source.
- [x] #2 Long or truncated paper input cannot appear as a complete unqualified finding. Short complete sentences and source links remain readable within the existing local evidence boundary.
- [x] #3 Regression examples put negation or a limiting clause beyond character 300 and at the abstract limit, covering both overlap and novelty, with a short complete control.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise long qualified sentences and the abstract boundary in overlap and possible novelty. Keep complete statements intact or withhold incomplete evidence and point to the original. Verify short controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_review.py keeps complete statements in both review categories and withholds the last statement at a truncated abstract boundary. test_radar_closure.py covers delayed qualifiers, incomplete inputs and short controls. The Watchlists guide explains how to inspect the original.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#implementation-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
