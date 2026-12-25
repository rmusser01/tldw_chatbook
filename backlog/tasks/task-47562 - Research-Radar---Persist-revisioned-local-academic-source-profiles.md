---
id: TASK-47562
title: Research Radar - Persist revisioned local academic source profiles
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
dependencies: []
updated_date: 2026-12-20 18:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep approved search settings reproducible across restarts in SubscriptionsDB.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Upgrade and rollback fixtures preserve existing feeds and schedules. Invalid provider and limit combinations leave no partial state.
- [x] #2 Create, edit, pause and reopen preserve settings. Stale edits fail and changed query scope resets progress without losing reader history.
- [x] #3 Removal clears private source state without deleting shared publications or independent Library copies. Secrets never enter profiles.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise v4 migration and rollback. Add typed revisioned profiles and atomic progress invalidation. Verify reopening and removal.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Provider and data ownership follow ADR-433.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added SubscriptionsDB v5 and RadarStore under ADR-433 with the same SQL for live and recovery upgrades. Inactive API rows reserve opaque identities until scheduled collection ships. Profile, clock, rollback, backup and restoration tests passed. Generic API dispatch rejects reserved sources.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
