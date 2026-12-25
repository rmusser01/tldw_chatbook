---
id: TASK-47567
title: Research Radar - Explain coverage and recover missed academic checks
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
- TASK-47565
updated_date: 2026-12-20 19:52
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Distinguish no results from missing collection without a separate daemon.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Runs shows per-provider counts, last complete window, failure reason, next due time and stale or capped coverage without exposing payloads.
- [x] #2 Fake-clock tests cover offline restart, bounded catch-up, rate limits and recovery without duplicate alerts or skipping unprocessed windows.
- [x] #3 Quiet complete checks and partial checks have distinct reader states. Retry acts only on missing coverage.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Persist bounded coverage and retry states per provider. Expose safe summaries in Runs and Read. Exercise recovery using a fake clock.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Implement the provider and storage boundaries in ADR-433 with existing scheduling and briefing clocks under ADR-407.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 coverage in radar_collection, Read, Runs and failed-run sanitization. Per-provider cursors retain missed windows and throttle retries while other providers can cover new dates. Verified quiet, overdue, capped and failed states, late arrivals, alert replay, mounted detail and payload redaction. Updated the UI test profile and paging fixture to exercise the current reader contract.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
