---
id: TASK-48013
title: Research Radar - Preserve match reasons from preview through Read and Reports
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_briefing.py
dependencies:
- TASK-47566
- TASK-47568
- TASK-47569
assignee:
- '@codex'
updated_date: 2026-12-20 22:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preview lists counts and example titles. Reader metadata retains the query but lacks the historical local predicates that passed. The briefing evidence note reconstructs a query label, and Read points to Runs in text.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48013) · Design gap

- `tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py` · lines 419–448
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 189–211,436–444
- `tldw_chatbook/Subscriptions/radar_briefing.py` · lines 30–50,81–85
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preview examples disclose the external query, applied provider constraints and local inclusion or exclusion reasons.
- [x] #2 Read and Reports retain the discovery-time reasons, evidence scope, versions and original links after a watch is edited. Legacy rows label unknown criteria.
- [x] #3 A keyboard action opens the relevant coverage receipt from Read and returns to the selected item. Mixed ordinary feeds retain their existing behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Capture local predicate decisions and discovery evidence alongside reader items. Project those snapshots in publication history and Reports. Test keyboard access to coverage and return focus.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shared one predicate between radar_dialog.py and radar_collection.py. New items retain discovery criteria, evidence scope, version and links. radar_details.py reuses Read history and opens the original coverage receipt with v. radar_briefing.py adds the snapshot after model generation and labels missing legacy criteria. Tests cover changed filters, keyboard focus and mixed sources.

[ADR-418](../decisions/418-research-radar-source-ownership.md) applies. See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48011-through-task-48015) and Tests/Subscriptions/test_radar_windows.py. Targeted tests passed, formatting passed and no new lint or security findings appeared.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
