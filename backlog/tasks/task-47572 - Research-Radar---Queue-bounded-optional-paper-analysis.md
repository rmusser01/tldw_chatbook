---
id: TASK-47572
title: Research Radar - Queue bounded optional paper analysis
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
updated_date: 2026-12-20 20:16
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep model outages and expense separate from discovery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Disabled analysis performs no calls. A durable job key prevents duplicate work across lists and restarts for identical authorized inputs.
- [x] #2 Tests cover retry limits, cancellation, stale leases, model changes, concurrency, token and cost caps including unavailable pricing.
- [x] #3 Runs shows pending count, oldest age, throughput, estimated drain time or unknown and a retry control. Collection succeeds during model failure.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use opt-in per-source jobs and transactional daily reservations. Add Runs controls, retry and live queue measurements. Test model changes, lease ownership, cancellation and hard limits.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local Radar provider, privacy and persistence contract for Phase 2.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented the optional source-level Radar analysis queue and Runs controls under ADR-433. One app worker leases jobs, checks the saved model and authorizes each call. UTC-day reservations block unavailable prices or exhausted budgets. Retry, cancellation and late completion are fenced independently of discovery. SQLite and UI tests cover shared lists, restart, controls, outages, concurrency, daily rollover and model changes. Documented estimate limits and result access.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
