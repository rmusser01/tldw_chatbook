---
id: TASK-48020
title: Research Radar - Require population evidence before suggesting a contradiction
  or replication
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_pairs.py
- tldw_chatbook/Subscriptions/radar_cards.py
- tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py
dependencies:
- TASK-47573
- TASK-47578
assignee:
- '@codex'
updated_date: 2026-12-20 22:40
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two synthetic cards each said 40 for sample and randomized trial for method. Their questions referred to adults versus children and different interventions. Opposite recall directions produced a contradiction candidate. An equal sample size is insufficient population evidence.

[Phase 3 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48020) · Reproduced

- `tldw_chatbook/Subscriptions/radar_pairs.py` · lines 24–59
- `tldw_chatbook/Subscriptions/radar_cards.py` · lines 11–23
- `tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py` · lines 88–95
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Numeric sample sizes alone cannot establish comparable populations. Missing or incompatible population, intervention or endpoint context yields uncertain or incomparable with a reason.
- [x] #2 Aligned populations, methods, outcomes and intervention context still support candidate labels with paired quotations. Humans retain the final judgment.
- [x] #3 Labeled tests include equal-size different populations, unequal sizes from comparable populations, different interventions, negation and ambiguous direction. Reevaluate stale decisions on classification changes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Extends [ADR-433](../decisions/433-research-radar-source-ownership.md) for private revision history and the conditions for using current claims.

Require quoted comparable population and intervention context. Test labeled pairs, ambiguous findings, and decision invalidation on classification changes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_pairs.py now compares quoted population descriptions independently of sample counts, checks methods, question context and outcome direction, and explains abstentions. The classifier version and outcome participate in the review fingerprint. Labeled fixtures exercise ages, count-only samples, unequal group sizes, different interventions and endpoints, negation and stale human decisions.

[ADR-419](../decisions/419-radar-evidence-revisions.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See Tests/Subscriptions/test_radar_revisions.py and the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48016-through-task-48020) for the targeted tests, serial rerun and existing static findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
