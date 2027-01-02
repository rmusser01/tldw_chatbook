---
id: TASK-48168
title: Research Radar - Search complete authorized chunks before reporting possible
  novelty
status: Done
created_date: 2026-12-21 17:13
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
- tldw_chatbook/Subscriptions/radar_synthesis.py
assignee:
- '@codex'
updated_date: 2026-12-21 17:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A 631-character selected note ended with the paper’s exact sentence. Review searched only the first 420 characters of its chunk and reported no shared terms and possible novelty. Note synthesis considers a wider excerpt.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48168)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Terms anywhere in a readable chunk inside the approved excerpt limit can support overlap. A display limit cannot turn an exact match into a novelty candidate.
- [x] #2 Each displayed hit includes the matching wording with offsets that resolve in the selected source. Review and proposed additions agree on direct overlap for the same finding and evidence.
- [x] #3 Tests cover a match beyond character 420, repeated wording, an absent term, unavailable retrieval and revoked access. Comparison stays within the authorized selection and existing local read limits.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce a late exact match with the local workspace adapter. Score the authorized chunk before choosing a bounded display span with verifiable offsets. Check draft agreement, repeat occurrences, denial and fallback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_review.py now scores original spans from the local chunker and selects a bounded quotation around a matching term or sentence. test_radar_closure.py verifies offsets, repeat wording, a match at character 605, agreement with the note draft and denied reuse. The existing unavailable-retrieval control remains in test_radar_review.py.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#implementation-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
