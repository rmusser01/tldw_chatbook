---
id: TASK-48126
title: Research Radar - Check full study context before suggesting comparisons
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/radar_pairs.py
- tldw_chatbook/Subscriptions/radar_cards.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The comparison accepts randomized trial inside nonrandomized trial and adults inside different age groups. Exact substring matches can hide population, intervention or method differences.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48126)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Context that omits a distinguishing qualifier or starts inside a word yields uncertain or incomparable. Reviewers can inspect the relevant context for each side.
- [x] #2 Genuinely comparable studies with different sample counts can still be reviewed. Old confirmations that fail the stronger rule cannot appear as current in Reports or new note additions.
- [x] #3 Labeled cases cover randomized versus nonrandomized methods, young versus older adults, different intervention qualifiers, ambiguous occurrences and a positive control.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise cropped sample, method and intervention contexts against complete controls. Check context before comparison and invalidate stale reviews using existing pair fingerprints.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Updated radar_pairs.py to require complete, unambiguous study context and show the source abstract on uncertain evidence. A classifier revision invalidates old judgments. test_radar_reaudit.py verifies different counts remain comparable and cropped methods, populations or interventions cannot become current report or note judgments.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
