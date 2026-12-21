---
id: TASK-48010
title: Research Radar - Require consistent page evidence before declaring coverage
  complete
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
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_trends.py
dependencies:
- TASK-47559
- TASK-47565
- TASK-47567
assignee:
- '@codex'
updated_date: 2026-12-20 21:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A result count of zero with one record was called complete. With page size one and total two, two consecutive pages containing the same record also produced complete coverage and one observation.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48010) · Reproduced

- `tldw_chatbook/Research_Interop/radar.py` · lines 137–159
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 265–294
- `tldw_chatbook/Subscriptions/radar_trends.py` · lines 22–46
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Contradictory totals, page shapes or repeated provider record pages cannot establish exhaustion or advance the last complete bound.
- [x] #2 Read, Runs and trend receipts preserve the gap until a valid replay finishes. Stable cross-provider DOI matches remain valid.
- [x] #3 Contract fixtures cover inconsistent totals, repeated pages, a valid empty window and a partial final page across restart.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Exercise page shapes, changing totals and repeated identities. Track provider-local page evidence through restart and verify valid replay restores coverage.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Research_Interop and radar_collection check page size, offset, total, status and record identity. Provider-local cursor hashes persist only for unfinished pages and stay out of receipts. Contradictions restart the frozen window without advancing its bound. Verified empty, repeated, changing and final partial pages across restart in Read, Runs and radar_days. Corrected an older fixture that reported two results on a complete one-record page.

[ADR-418](../decisions/418-research-radar-source-ownership.md) applies. Updated Docs/Architecture/subscriptions-watchlists.md and Docs/User_Guide/watchlists.md. Verification included Tests/Subscriptions/test_radar_audit.py, 275 passing targeted tests, Ruff lint and formatting, and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
