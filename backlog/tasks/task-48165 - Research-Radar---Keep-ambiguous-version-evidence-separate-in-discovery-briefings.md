---
id: TASK-48165
title: Research Radar - Keep ambiguous version evidence separate in discovery briefings
status: Done
created_date: 2026-12-21 17:11
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
assignee:
- '@codex'
updated_date: 2026-12-21 17:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three watches found one DOI with arXiv versions 1 and 2 and a different unversioned OpenAlex abstract. The digest grouped the OpenAlex text with version 1, dropped the version 1 text and marked all three selections covered.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48165)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An unversioned discovery with distinct text cannot silently replace or corroborate one of multiple known versions. Each distinct excerpt remains attributable to the correct selection.
- [x] #2 Equivalent evidence still collapses where supported. A title-only selection may still use a clearly attributed supplier. Queue priority and per-list publication rules are preserved.
- [x] #3 Tests vary provider arrival and queue order for one DOI with two numbered versions and an unversioned record, checking prompt content, all stored links, replay and failed publication.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce ambiguous grouping across watches in both arrival orders. Use explicit version and text evidence to partition prompt excerpts. Preserve queue order, attributed fallback, links and watermark semantics.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_briefing.py now resolves version and text compatibility before choosing the queued leader. Distinct abstracts retain separate prompt blocks. test_radar_closure.py covers both arrival orders, equivalent text, failed publication, links and replay. Existing title-only and mixed-list controls pass.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#implementation-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
