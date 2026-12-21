---
id: TASK-48012
title: Research Radar - Make overlap and provider date semantics explicit per watch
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
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Research_Interop/academic_providers.py
- tldw_chatbook/Research_Interop/radar.py
dependencies:
- TASK-47565
- TASK-47567
- TASK-47571
assignee:
- '@codex'
updated_date: 2026-12-20 22:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Overlap is fixed at one day. Adapters filter on submission or publication date. The spec calls for configurable overlap and a preference for supported update-time windows. Older corrections can be missed.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48012) · Design gap

- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 117–127,391–402
- `tldw_chatbook/Research_Interop/academic_providers.py` · lines 204–213,593–596,701–706
- `tldw_chatbook/Research_Interop/radar.py` · lines 46–63
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preview and saved settings expose a bounded overlap, its default and the date basis used by each provider. Runs separates checked time, first seen and provider dates.
- [x] #2 Each monitored adapter has a tested date capability decision. Use update windows when supported and label publication-only limitations and any unknown-completeness snapshots.
- [x] #3 Tests cover delayed indexing beyond one day, an older revision, scope changes and a cadence-only edit without resetting unrelated history.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Exercise dated requests, configurable overlap, profile edits and older revisions. Show the provider basis in preview and expose check, discovery and provider dates in receipts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added a 0–30 day overlap with a one-day default in RadarProfile and radar_dialog.py. Crossref uses member update dates and replays old publication offsets. arXiv and OpenAlex label their date limits. radar_collection.py separates check, first-seen and provider dates. radar_trends.py preserves the historical scope for unchanged defaults. Adapter and clock tests cover late revisions and edits.

[ADR-418](../decisions/418-research-radar-source-ownership.md) applies. See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48011-through-task-48015) and Tests/Subscriptions/test_radar_windows.py. Targeted tests passed, formatting passed and no new lint or security findings appeared.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
