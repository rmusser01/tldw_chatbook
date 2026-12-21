---
id: TASK-48014
title: Research Radar - Offer an independent copy when editing a shared radar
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
dependencies:
- TASK-47566
assignee:
- '@codex'
updated_date: 2026-12-20 22:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The editor warns that changes affect every linked list but offers only save, pause and cancel. The first-release design also offers independent settings.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48014) · Design gap

- `tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py` · lines 230–265,450–499
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 52–80
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A user can choose a destination list and preview an independent copy from a shared watch. The impact on memberships is explicit before confirmation.
- [x] #2 Confirmation leaves the original profile, memberships, history and clocks intact. The new watch has independent progress and no inherited paid analysis consent or private feedback.
- [x] #3 Cancel, stale preview and write failure leave both lists unchanged. A keyboard test verifies independence after a later edit.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Offer a destination-bound copy in the shared source editor. Reuse atomic source creation and check the reviewed revision and memberships. Test cancellation, staleness, rollback and keyboard edits.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added the independent copy option in radar_dialog.py. radar_collection.save_watch rechecks the original revision and linked lists inside the normal atomic create operation. Only the destination gains the new source. Keyboard and database tests cover cancellation, stale previews, rollback, private state, clocks and later edits.

[ADR-418](../decisions/418-research-radar-source-ownership.md) applies. See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48011-through-task-48015) and Tests/Subscriptions/test_radar_windows.py. Targeted tests passed, formatting passed and no new lint or security findings appeared.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
