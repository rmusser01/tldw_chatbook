---
id: TASK-48022
title: Research Radar - Retain passage and version links through Reports
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/briefing_service.py
- tldw_chatbook/Subscriptions/radar_cards.py
dependencies:
- TASK-47568
- TASK-47573
assignee:
- '@codex'
updated_date: 2026-12-20 23:12
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Ready cards put offsets into the model prompt. Deterministic report evidence retains query, item ID and broad scope, without binding an extracted claim to its original passage and input version. A selected item ID alone cannot verify a claim.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48022) · Design gap

- `tldw_chatbook/Subscriptions/radar_briefing.py` · lines 54–108
- `tldw_chatbook/Subscriptions/briefing_service.py` · lines 173–195,830–885
- `tldw_chatbook/Subscriptions/radar_cards.py` · lines 73–95
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Readers can follow a reported card passage from the saved Report to the exact version, section and span or see that verification is unavailable.
- [x] #2 Unverified model prose cannot acquire a verified label from a valid item ID. Distinguish interpretation from exact quotation and respect later access loss.
- [x] #3 Reopen tests include merged duplicates, a changed source, a fabricated quote with a valid ID and a deleted source. No private Library bodies are added to report storage.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Extends local evidence and execution safeguards under ADR-418.

Add v10 selection-bound passage links through native and recovery migrations. Verify reopening, duplicate items, fabricated prose and lost access.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The v10 Subscriptions migration stores item, input key, version and coordinates in the briefing transaction without Library bodies. radar_briefing.py resolves live quotations separately from unverified model prose. Tests/DB/test_radar.py and Tests/Subscriptions/test_radar_revisions.py cover native and recovery upgrades, merged items, fabricated claims, edits, unlinking and deletion.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) extends [ADR-418](../decisions/418-research-radar-source-ownership.md). See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-release.md) for offline evidence, server coordination and test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
