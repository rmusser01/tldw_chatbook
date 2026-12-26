---
id: TASK-48006
title: Research Radar - Stop unattended requests after the final watch membership
  is removed
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_analysis.py
dependencies:
- TASK-47565
- TASK-47572
assignee:
- '@codex'
updated_date: 2026-12-20 21:48
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After removing the sole membership, a manual run called both scripted providers and wrote a reader item. An enabled queue dispatched one fake chat call after detachment. ADR-433 requires a live membership before requests.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48006) · Reproduced

- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 94–114,251–264,315–353
- `tldw_chatbook/Subscriptions/radar_analysis.py` · lines 151–160,192–206,293–329
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Removing one of two memberships keeps the remaining watch operational. Removing the last one prevents scheduled and manual provider calls and new analysis dispatches without destroying history.
- [x] #2 A gated removal between fetch and commit or claim and dispatch prevents orphaned writes or sends. Policy revocation and owner replacement fail closed.
- [x] #3 Real SQLite tests cover restart, reattachment and deliberate reauthorization with request and billing counters.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Exercise shared membership, restart and mid-flight revocation. Fence collection and paid jobs against the current local owner, policy and membership. Verify explicit reactivation and accounting.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Final removal now pauses collection and disables analysis in WatchlistBundleService, including bulk removal, list deletion and reattachment of older orphans. RadarStore, local_watchlists_service, radar_collection, radar_analysis and app wiring enforce live membership, owner and policy checks. Definitely unsent jobs release reservations. Existing deliveries and historical evidence stay intact. SQLite, migration and scheduler tests cover revocation, reauthorization, replay and billing. Bundle tests use the admitted bootstrap profile for subscription defaults.

[ADR-433](../decisions/433-research-radar-source-ownership.md) applies. Updated Docs/Architecture/subscriptions-watchlists.md and Docs/User_Guide/watchlists.md. Verification included Tests/Subscriptions/test_radar_audit.py, 275 passing targeted tests, Ruff lint and formatting, and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
