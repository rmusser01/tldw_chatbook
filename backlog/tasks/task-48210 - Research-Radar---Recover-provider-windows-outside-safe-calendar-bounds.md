---
id: TASK-48210
title: Research Radar - Recover provider windows outside safe calendar bounds
status: Done
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_trends.py
assignee:
- '@codex'
updated_date: 2026-12-21 20:35
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An internally ordered arXiv receipt ending on 9999-12-31 passed validation. The next two checks failed when extending the window and the healthy provider could not commit its new dates.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48210)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Impossible future, overflow and underflow bounds show incomplete coverage without exposing continuations. Valid windows and temporary clock skew preserve their proven progress.
- [x] #2 A broken provider cannot roll back another provider’s new dates. Recovery uses a confirmed bounded window and never claims dates before evidence arrives.
- [x] #3 Real SQLite tests cover both calendar extremes, a two-provider restart and denied execution, with one idempotent recovery.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Exercise damaged bounds, a clock rollback and independent provider progress across a denied restart. Validate calendar safety in the shared receipt reader and use existing page-one recovery under the claim. Verify coverage and backfill.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_collection checks stored windows against the approved overlap, lookback, actual check time and frozen UTC date. It defers a one-day clock rollback without changing proven progress. Impossible dates use the existing claimed recovery and trend backfill. SQLite tests cover extreme bounds, denied execution after restart, sibling progress and duplicate-free replay. Updated the guide and Watchlists architecture.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48210-48214-and-48215).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
