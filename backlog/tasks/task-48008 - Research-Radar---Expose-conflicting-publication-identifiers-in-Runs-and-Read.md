---
id: TASK-48008
title: Research Radar - Expose conflicting publication identifiers in Runs and Read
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
- tldw_chatbook/DB/research_radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
dependencies:
- TASK-47563
- TASK-47567
assignee:
- '@codex'
updated_date: 2026-12-20 21:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two providers changed DOI for stable record IDs. The database recorded two conflicts while the run completed, incomplete was false and Read said complete. There is no Radar conflict reader.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48008) · Reproduced

- `tldw_chatbook/DB/research_radar.py` · lines 164–176
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 210–215,294–311
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Conflicting IDs are quarantined with both claims, provider, source and record context. A conflicting record never silently replaces the earlier work.
- [x] #2 Runs shows an unresolved count and a review path. Read and downstream coverage distinguish conflicts from complete and quiet results.
- [x] #3 Replay and restart preserve one review entry per conflict. Unaffected records remain usable with no duplicate alerts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Reproduce conflicts and replay. Project stored and incoming claims into Runs and propagate unresolved coverage through Read, briefings and trends. Test restart and alert behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RadarStore projects original and incoming claims from existing evidence. radar_collection and radar_details expose unresolved counts and paged read-only review under Runs → Radar analysis. Read, radar_briefing and radar_trends report gaps. Real SQLite, Textual and alert tests cover restart, unaffected items and idempotent replay.

[ADR-433](../decisions/433-research-radar-source-ownership.md) applies. Updated Docs/Architecture/subscriptions-watchlists.md and Docs/User_Guide/watchlists.md. Verification included Tests/Subscriptions/test_radar_audit.py, 275 passing targeted tests, Ruff lint and formatting, and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
