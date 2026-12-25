---
id: TASK-47578
title: Research Radar - Review candidate contradictions and replications
status: Done
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: medium
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
dependencies:
- TASK-47577
assignee:
- '@codex'
updated_date: 2026-12-20 21:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help researchers evaluate competing findings in context.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Paired passages include methods, populations and outcomes. Different populations or insufficient evidence can return incomparable.
- [x] #2 Labeled fixtures cover contradiction, replication, unrelated and uncertain cases. Users can confirm or dismiss and revisit the pair.
- [x] #3 Briefings distinguish candidates from reviewed judgments and invalidate stale evidence after corrections.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Compare two distinct ready paper cards in one watch. Require aligned methods, populations, endpoints and directional findings. Store evidence-bound review choices in SubscriptionsDB v8, including recovery. Distinguish candidate and human decisions in briefings. Test correction invalidation, replay and keyboard review.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend ADR-433 with workspace authority, review storage and explicit note acceptance.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Under ADR-433, SubscriptionsDB v8 stores source-owned pair digests and decisions with native and backup upgrades. radar_pairs.py compares exact card passages conservatively. The review dialog supports confirmation, dismissal and reopening. briefing_service.py resolves labels at publication outside the model prompt. Labeled fixtures, restart, correction invalidation and briefing publication passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
