---
id: TASK-47576
title: Research Radar - Report trends with denominators and coverage checks
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: medium
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
dependencies:
- TASK-47565
updated_date: 2026-12-20 20:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Avoid false trend alerts from small samples or changed sources.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Equal-window fixtures display unique counts, corpus shares, absolute change and representative publications for emerging, accelerating and declining topics.
- [x] #2 Tiny baselines, zero denominators, provider changes, backfill and incomplete windows suppress misleading ratios and explain why.
- [x] #3 Topic co-occurrence exposes underlying papers and separates convergence from growth. Replays do not inflate counts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Record daily collection coverage alongside cursor commits. Compare distinct first discoveries over equal UTC windows. Test denominators, scope changes, catch-up, missing coverage and intersections with drill-down.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local evidence, privacy and storage contract under ADR-433.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 daily coverage in the collection transaction and three-period discovery reports in radar_trends.py and radar_explore.py. Distinct first discoveries drive counts and shares. Pair convergence requires rising joint share and overlap. Tested duplicate observations, equal periods, small and empty baselines, changed scope, backfill, missing checks, recovery and access to supporting papers. Pre-upgrade days stay unknown.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
