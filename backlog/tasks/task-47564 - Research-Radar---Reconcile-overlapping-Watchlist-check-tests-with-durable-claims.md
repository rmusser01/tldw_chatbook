---
id: TASK-47564
title: Research Radar - Reconcile overlapping Watchlist check tests with durable claims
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
updated_date: 2026-12-20 18:22
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore reliable verification of the shared collection path in Tests/Subscriptions/test_watchlist_feed_api_in_flight_guard.py and related audit suites.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run the four audit files together under normal pytest with supported profile isolation and document any remaining baseline failures.
- [x] #2 A gated manual and scheduled overlap exercises the current claim contract and proves one fetch, one alert and one statistics update. Distinct sources progress independently.
- [x] #3 An interrupted winner releases or recovers its claim and a later check succeeds. No sleeps substitute for observing claim admission.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reproduce bootstrap and double execution failures. Gate overlap on receipt admission and verify cancellation recovery. Run all four audit suites.

ADR required: no
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Test-only verification of existing claims.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Updated academic, scheduler and feed guard test profiles under ADR-433. The real scheduler now owns the gated fetch and the manual entrant joins its receipt. Distinct-source and cancellation tests synchronize on events. All four audit files passed under normal pytest (70 tests). Replaced two obsolete skipped-run tests with cancellation and consolidated overlap coverage.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
