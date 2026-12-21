---
id: TASK-48166
title: Research Radar - Recover a watch when one provider cursor is unreadable
status: Done
created_date: 2026-12-21 17:12
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_trends.py
assignee:
- '@codex'
updated_date: 2026-12-21 18:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Read recommends Check now for an invalid cursor. With one well-formed JSON object missing the window fields, two consecutive checks failed before either provider ran. The healthy provider also stopped collecting.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48166)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A damaged provider receipt leaves coverage visibly incomplete and allows healthy providers with outstanding dates to advance without losing valid bounds.
- [x] #2 Runs describes a safe bounded recovery or a specific repair action. Neither a retry nor a reset claims dates without proof or exposes private continuation data.
- [x] #3 Real database tests corrupt one of two provider receipts, retry across restart and verify healthy collection, honest trend and briefing coverage, idempotent recovery and continued authority checks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Corrupt one persisted provider receipt and retry across restart. Isolate unreadable progress, stage a bounded page-one replay under the existing source claim and expose the gap in Runs, Read, Reports and trends. Check healthy bounds, authority and idempotence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_collection.py isolates unreadable or contradictory receipts, preserves healthy progress and stages the confirmed lookback for authorized page-one recovery. radar_trends.py keeps the backfill flag. test_radar_closure_recovery.py verifies Runs, Read, both briefing paths, restart, denied execution and replay without duplicate intake. The Watchlists guide explains the limit on older dates.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#recovery-and-analysis-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
