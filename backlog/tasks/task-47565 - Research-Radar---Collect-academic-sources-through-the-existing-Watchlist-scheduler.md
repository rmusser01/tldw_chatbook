---
id: TASK-47565
title: Research Radar - Collect academic sources through the existing Watchlist scheduler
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
dependencies:
- TASK-47559
- TASK-47562
- TASK-47563
- TASK-47564
updated_date: 2026-12-20 19:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver new papers in Read through both Check Now and automatic checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A scheduled and manual overlap produces one fetch per requested page and one source item per publication event with no model calls.
- [x] #2 A failed provider retains progress while complete pages commit atomically with their items. Restart, late arrivals, truncation and stale edits are covered with real SQLite.
- [x] #3 An integration test exercises the projection and handler through Read including pause, resume and unsupported authority denial.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise manual and scheduled checks against one durable claim. Add policy-gated dated pages and atomic observation, item and cursor writes. Verify replay, edits and restarts.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Implement the provider and storage boundaries in ADR-433 with existing scheduling and briefing clocks under ADR-407.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 in radar_collection, the academic adapters, LocalWatchlistsService and app wiring. Scheduled and manual checks share the same policy and source claim. Real SQLite tests cover version-aware deduplication, replay, partial failure, restart, date filters, stale edits and rollback with scripted providers. Updated the Watchlists architecture guide.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
