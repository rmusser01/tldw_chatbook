---
id: TASK-48015
title: Research Radar - Keep coverage warnings on empty briefing receipts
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
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
dependencies:
- TASK-47567
- TASK-47568
assignee:
- '@codex'
updated_date: 2026-12-20 22:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After both providers were rate limited, Read showed incomplete but the briefing returned empty with no body or error and zero model calls. The early return drops coverage when there are no selected rows.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48015) · Reproduced

- `tldw_chatbook/Subscriptions/radar_briefing.py` · lines 15–31
- `tldw_chatbook/Subscriptions/briefing_service.py` · lines 807–828,1037–1059
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An empty briefing distinguishes a quiet complete check from unchecked, late, failed or capped providers and points to the affected run.
- [x] #2 The warning survives reopening Reports and scheduled delivery without invoking a model or advancing over missing data.
- [x] #3 Integration tests cover mixed lists, empty curated selection, a late arrival in the next eligible digest and independent watermarks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Record local coverage on empty briefing outcomes. Reuse the existing Reports and scheduled generation paths. Verify mixed selection, late arrivals and independent watermarks without model calls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_briefing.py and briefing_service.py now keep typed provider coverage and run references on empty selections without model use or watermark advancement. artifacts_pane.py and artifacts_screen.py render the stored receipt. briefing_outcomes.py sends fixed warning text through the existing scheduler. Tests cover mixed lists, a rate-limited retry, capped scheduled collection, reopening and later arrivals. See [ADR-407](../decisions/407-watchlist-briefing-clocks-and-activation.md) and [ADR-323](../decisions/323-daily-reports-surface-and-demo-seeding.md).

[ADR-433](../decisions/433-research-radar-source-ownership.md) applies. See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48011-through-task-48015) and Tests/Subscriptions/test_radar_windows.py. Targeted tests passed, formatting passed and no new lint or security findings appeared.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
