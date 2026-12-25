---
id: TASK-47575
title: Research Radar - Adapt ranking from reversible relevance feedback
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
- TASK-47574
updated_date: 2026-12-20 20:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Personalize future ordering with explicit user control.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Relevant, irrelevant and already-known decisions survive restart and can be undone or cleared per profile without changing another profile or ordinary read state.
- [x] #2 A reproducible example shows an explained rank change, reset to baseline and continued visibility of unfamiliar papers. No feedback leaves local storage.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Persist separate source-local seed and feedback rows. Apply explained reversible score adjustments. Verify reset, undo, restart, isolation and reader state in SQLite.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local evidence, privacy and storage contract under ADR-433.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 source-local judgments and seeds in SubscriptionsDB v7, radar_ranking.py and radar_explore.py. Explicit choices adjust scores while all eligible papers remain accessible. Tests cover restart, shared-term effects, undo, scoped reset, other watches and unchanged reader status. Documented controls in the Watchlists guide.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
